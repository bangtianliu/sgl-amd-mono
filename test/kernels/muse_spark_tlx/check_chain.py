# SPDX-License-Identifier: Apache-2.0
"""A served step across both expert kinds, at TP8 (``torchrun --nproc-per-node 8``): the
``ends`` model (``common.Model``) with every layer a kernel layer, as the runner serves
Muse Spark's layers 0 .. 61 (``SGLANG_AMD_MONO_MUSE_BF16_MONO``): layer 0 full with BF16 EP
experts, 1 sliding and 2 full with MXFP4 experts, 3 sliding with BF16 EP experts and the
final norm after it, all on one mailbox scratch.

Per case (decode widths and the DFlash2 verifies):

* each layer against the reference (``check_layer.cell``: K / V, z, hp, routing, h, a;
  with ``--sentinel`` the BF16 layers' mid / y elementwise against SGLang's expert);
* the served chain (``MuseTlxRunner.launch``: owned residual columns handed on, the last
  layer's whole rows and the final norm of their bf16 rounding), ``--steps`` steps in a
  row, against the same layers launched writing whole rows (check mode's launches), bit
  for bit: the EP and MXFP4 launches share the mailboxes and the step's tags without a
  stale word between them;
* the final norm against its FP64 reference (``bf16(h)``'s RMS norm times the gain);
* the chain captured in a CUDA graph and replayed (``--graph``), bit for bit against the
  eager chain.

Prints each rank's free device memory after the bind (the BF16 EP tiles included).
"""

import argparse
import os
import sys
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_layer as CL  # noqa: E402
from common import (  # noqa: E402  # fmt: skip
    BF,
    F64,
    LAYERS,
    MAX_PAGES,
    RMS_EPS,
    Case,
    Model,
    fill,
    finish,
    inputs,
    jit_entries,
    mag_ulps,
    place,
    setup,
)

from sgl_amd_mono.muse_spark.muse_tlx import runner as R  # noqa: E402

DEADLINE_S = 30.0
LAST = LAYERS - 1
FINAL_NORM_ULP = 1  # the final norm against FP64 (F.rms_norm's FP32 math, one BF16 rounding)


def chain(runner, case, h, a, whole):
    """One served step of layers 0 .. LAST through ``runner.launch`` from ``(h, a)``: each
    layer's (owned residual columns or whole rows, next attention input), cloned in stream
    order. ``whole``: every launch writes whole rows (check mode's launches)."""
    runner.backend.forward_metadata = case.meta()
    batch = case.batch()
    stream, attn = h.clone(), a.clone()
    out = []
    with mock.patch.object(R, "whole_rows", (lambda *args: True) if whole else R.whole_rows):
        for i in range(LAYERS):
            stream, attn = runner.launch(
                i=i, rows=case.rows, q_len=case.q_len, positions=None, forward_batch=batch,
                stream=stream, attn_input=attn, pre_norm_dtype=BF if i == LAST else None,
            )  # fmt: skip
            res = stream if runner._owned is None else runner._owned
            out.append((res.clone(), attn.clone(), runner._owned is None))
    runner.end_step()
    return out


def compare(got, want, rank, what, fails):
    """The served chain's outputs (``got``) against the whole-rows launches' (``want``), bit
    for bit: a layer handing on owned columns against those columns of the whole rows."""
    own = R.owned(rank)
    for i, ((h, a, whole), (hw, aw, _)) in enumerate(zip(got, want)):
        h_want = hw if whole or h.shape[1] == hw.shape[1] else hw[:, own]  # TLF whole rows (rows <= 8) handed on
        if not torch.equal(h, h_want):
            fails.append(f"{what} layer {i}: residual {'rows' if whole else 'owned columns'} differ from the whole-rows launch's ({(h != h_want).sum().item()} values)")  # fmt: skip
        if not torch.equal(a, aw):
            fails.append(f"{what} layer {i}: next attention input differs from the whole-rows launch's ({(a != aw).sum().item()} values)")  # fmt: skip
    if [w for _, _, w in got] != [i == LAST for i in range(LAYERS)]:
        fails.append(f"{what}: whole rows at layers {[i for i, (_, _, w) in enumerate(got) if w]}, want only {LAST}")  # fmt: skip


def final_norm_check(model, got, what, fails):
    """The last layer's next input (the model's output) against FP64: ``bf16(h)``'s RMS norm
    times the final gain, rounded to BF16."""
    h, a, _ = got[LAST]
    hb = h.to(BF).to(F64)
    ref = (hb * torch.rsqrt(hb.pow(2).mean(-1, keepdim=True) + RMS_EPS) * model.final_norm._effective_weight_cache.to(F64))  # fmt: skip
    ulp = mag_ulps(a.to(F64), ref.to(BF).to(F64), BF).max().item()
    if ulp > FINAL_NORM_ULP:
        fails.append(f"{what}: the final norm {ulp:.3g} BF16 ULPs off FP64's (bound {FINAL_NORM_ULP})")  # fmt: skip
    return ulp


def graph_check(runner, case, h, a, eager, replays, cpu, what, fails):
    """The served chain captured in one CUDA graph (inputs restored in the graph, the step's
    tag moved on, as the server's), replayed ``replays`` times: each replay's outputs are
    the eager chain's bit for bit."""
    runner.backend.forward_metadata = case.meta()
    batch = case.batch()
    h0, a0 = h.clone(), a.clone()
    stream, attn = h.clone(), a.clone()
    outs = []
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    with torch.cuda.graph(graph):
        stream.copy_(h0)
        attn.copy_(a0)
        s, x = stream, attn
        for i in range(LAYERS):
            s, x = runner.launch(
                i=i, rows=case.rows, q_len=case.q_len, positions=None, forward_batch=batch,
                stream=s, attn_input=x, pre_norm_dtype=BF if i == LAST else None,
            )  # fmt: skip
            # cloned in the graph: the owned and attention buffers ping-pong by layer parity
            res = s if runner._owned is None else runner._owned
            outs.append((res.clone(), x.clone(), runner._owned is None))
        runner.end_step()
    for n in range(replays):
        torch.cuda.synchronize()
        dist.barrier(group=cpu)
        graph.replay()
        torch.cuda.synchronize()
        got = [(o.clone(), x.clone(), w) for o, x, w in outs]
        for i, ((g, gx, _), (e, ex, _)) in enumerate(zip(got, eager)):
            if not (torch.equal(g, e) and torch.equal(gx, ex)):
                fails.append(f"{what} replay {n} layer {i}: differs from the eager chain")
    dist.barrier(group=cpu)
    del graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="1,8,16", help="decode widths (one-token requests)")
    ap.add_argument("--verify", type=int, default=1, help="1: the verifies of 8 rows a request (one and two requests) too")  # fmt: skip
    ap.add_argument("--seed", type=int, default=0, help="offset of every seed (the data)")
    ap.add_argument("--steps", type=int, default=3, help="served chains in a row a case (the last layer then the next step's first)")  # fmt: skip
    ap.add_argument("--graph", type=int, default=3, help="N: the chain as a CUDA graph, N replays (0: none)")
    ap.add_argument("--no-ref", action="store_true", help="skip the per-layer reference (the chain checks only)")
    ap.add_argument("--top-experts", action="store_true", help="bias the router to every rank's last local expert")
    ap.add_argument("--sentinel", action="store_true", help="the BF16 layers' last local experts' last weights large; mid / y elementwise")  # fmt: skip
    args = ap.parse_args()
    CL.OPTS.save, CL.OPTS.no_ref, CL.OPTS.sentinel, CL.OPTS.pre_route = None, False, False, False
    widths = [int(x) for x in args.widths.split(",") if x]
    rank, dev, cpu = setup()
    model = Model(rank, dev, top_experts=args.top_experts, sentinel=args.sentinel, ends=True)
    runner = model.runner(cpu)
    assert runner.kernel_layers == frozenset(range(LAYERS)) and runner.bf16_layers == {0, LAST}, (runner.kernel_layers, runner.bf16_layers)  # fmt: skip
    runner.set_deadline(DEADLINE_S)
    shapes = {(rows, 1) for rows in widths} | ({(8, 8), (16, 8)} if args.verify else set())
    for rows, q in sorted(shapes):
        runner.precompile(rows, q)  # the served variants (``variants``), both expert kinds
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    runner.bind(SimpleNamespace(forward_metadata=None, max_num_pages=MAX_PAGES), model.pool())
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info(dev)
    print(f"MEM rank {rank}: free {free / 2**30:.1f} of {total / 2**30:.1f} GiB after the bind (BF16 EP tiles {R.BF16_EP_BYTES * len(runner.bf16_layers) / 2**30:.1f} GiB)", flush=True)  # fmt: skip
    dist.barrier(group=cpu)
    jit = jit_entries(runner)
    cases = [Case(f"decode{rows}", CL.MIXES[rows], 1) for rows in widths]
    if args.verify:
        cases += [Case(f"verify8@{n}", [n + 8], 8) for n in CL.VERIFY]
        cases += [Case(f"verify2x8@{m},{n}", [m + 8, n + 8], 8) for m, n in CL.VERIFY2]
    fails = []
    for c, case in enumerate(cases):
        place(case, 1000 + c + 101 * args.seed, dev)
        fill(model, case, 2000 + c + 101 * args.seed)
        if not args.no_ref:
            prev = None
            for i in range(LAYERS):
                CL.OPTS.sentinel = args.sentinel and i in runner.bf16_layers
                # a launch that reads the previous launch's qnext projection: its reference inputs are that launch's
                # outputs (as check_layer's ``chained``), not a fresh draw
                chained = None
                if prev is not None and not runner._plan_of(i, case.rows, case.q_len)[0]:
                    chained = (prev[0]["h"].clone(), prev[0]["a"].clone())
                prev = CL.cell(runner, model, cpu, case, i, 3000 + 10 * c + i + 101 * args.seed, fails, alone=False,
                               chained=chained)  # fmt: skip
            CL.OPTS.sentinel = False
        h, a = inputs(case, 4000 + c + 101 * args.seed, dev)
        want = chain(runner, case, h, a, whole=True)
        torch.cuda.synchronize()
        dist.barrier(group=cpu)
        for s in range(args.steps):
            got = chain(runner, case, h, a, whole=False)
            torch.cuda.synchronize()
            dist.barrier(group=cpu)
            compare(got, want, rank, f"{case.name} step {s}", fails)
        ulp = final_norm_check(model, got, case.name, fails)
        if args.graph:
            graph_check(runner, case, h, a, got, args.graph, cpu, case.name, fails)
        if rank == 0:
            print(f"CHAIN {case.name}: {args.steps} steps of layers 0..{LAST} vs whole rows, final norm {ulp:.3g} ulp" + (f", {args.graph} graph replays" if args.graph else ""), flush=True)  # fmt: skip
    if jit is not None and jit_entries(runner) != jit:
        fails.append(f"{jit_entries(runner) - jit} compiles after the bind: a served launch's key the build did not compile")  # fmt: skip
    finish(fails, dev)


if __name__ == "__main__":
    main()
