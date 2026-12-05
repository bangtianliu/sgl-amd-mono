# SPDX-License-Identifier: Apache-2.0
"""The Muse Spark TLX launches in CUDA graphs, at TP8 (``torchrun --nproc-per-node 8``):
the served chain of a step (sliding layer 1 handing its owned residual columns to full
layer 2, which writes whole rows; ``MuseTlxRunner.launch``, then ``end_step``) captured at
each width, one graph a width as the server captures them, then replayed interleaved
across the widths: every replay's residual and next attention input are the eager step's
bit for bit, and so is the cache the step wrote.

The eager chain is also checked against the same layers launched writing whole rows
(check mode's launches): the owned-column handoff changes no bit; and, with qnext (the
runner's default: past one row layer 1 hands layer 2 its q | k | v projection), against
the same chain with qnext off: the hand-off changes no bit either.
"""

import argparse
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
from common import (  # fmt: skip
    FULL,
    MAX_PAGES,
    SLIDING,
    Case,
    Model,
    fill,
    finish,
    inputs,
    jit_entries,
    place,
    rows_of,
    setup,
)

from sgl_amd_mono.muse_spark.muse_tlx import runner as R

DEADLINE_S = 30.0
# The widths' requests: the first ``rows`` of these (one fill of the caches serves them all).
LENS = [7, 3000, 30000, 2049, 1, 2048, 12345, 31000, 2047, 4096, 65, 20000, 513, 8191, 2, 16384]  # fmt: skip
VERIFY_LENS = [3008, 40008]  # verifies of 8 rows (3000 / 40000 keys before them): of the first, of both


def first(case, n):
    """The first ``n`` requests of ``case``, as a step of their own."""
    q = case.q_len
    return Case(
        f"{'verify' if q > 1 else 'decode'}{n}", case.lens[:n], q, case.kv_indices[:n].clone(), case.swa_table[:n].clone(),
        case.out_cache_loc[: n * q].clone(), case.page,
    )  # fmt: skip


class Step:
    """A width's static step: its case, inputs and outputs (a graph reads and writes these)."""

    def __init__(self, case, seed, dev):
        self.case = case
        self.h0, self.a0 = inputs(case, seed, dev)
        self.h, self.a = self.h0.clone(), self.a0.clone()
        self.batch = case.batch()
        self.meta = case.meta()
        self.out = None
        self.graph = None

    def run(self, runner):
        """The step's chain: layers 1 and 2 (enqueued on the current stream)."""
        runner.backend.forward_metadata = self.meta
        rows, q = self.case.rows, self.case.q_len
        h, a = self.h, self.a
        for i in (SLIDING, FULL):
            h, a = runner.launch(
                i=i, rows=rows, q_len=q, positions=None, forward_batch=self.batch,
                stream=h, attn_input=a, pre_norm_dtype=None,
            )  # fmt: skip
        runner.end_step()
        self.out = (h, a)

    def reset(self):
        self.h.copy_(self.h0)
        self.a.copy_(self.a0)


def settle(cpu):
    torch.cuda.synchronize()
    dist.barrier(group=cpu)


def slots(runner, step):
    """Each layer's slots of the step's rows."""
    c = step.case
    return {i: R.write_slots(c.out_cache_loc, c.rows, runner.swa_map if runner.caches[i][2] else None).long() for i in (SLIDING, FULL)}  # fmt: skip


def snapshot(runner, step):
    """The step's outputs and the K / V rows it wrote."""
    s = slots(runner, step)
    kv = tuple(rows_of(c, s[i]).view(torch.uint8).clone() for i in (SLIDING, FULL) for c in runner.caches[i][:2])  # fmt: skip
    return tuple(t.clone() for t in step.out) + kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="1,2,4,8,16")
    ap.add_argument("--verify", type=int, default=1)
    ap.add_argument(
        "--rounds", type=int, default=3, help="replays of every graph, interleaved"
    )
    args = ap.parse_args()
    widths = [int(x) for x in args.widths.split(",") if x]
    rank, dev, cpu = setup()
    model = Model(rank, dev)
    runner = model.runner(cpu)
    runner.set_deadline(DEADLINE_S)
    shapes = [(w, 1) for w in widths] + ([(8, 8), (16, 8)] if args.verify else [])
    for rows, q in shapes:
        runner.precompile(rows, q)  # the served build (owned and whole-row variants)
    qnext = runner.qnext
    if qnext:  # the chain without qnext, to compare against
        runner.qnext = False
        for rows, q in shapes:
            runner.precompile(rows, q)
        runner.qnext = True
    settle(cpu)
    runner.bind(
        SimpleNamespace(forward_metadata=None, max_num_pages=MAX_PAGES), model.pool()
    )
    settle(cpu)
    jit = jit_entries(runner)
    fails = []

    every = place(Case("decode16", LENS, 1), 11, dev)
    phases = [("decode", every, [Step(first(every, w), 100 + w, dev) for w in widths])]
    if args.verify:
        v = Case("verify8", VERIFY_LENS, 8)
        phases.append(("verify", v, None))

    # capture every width's graph before any replays (the server's order), the decode
    # widths' on their own memory pools
    graphs = []
    for name, case, steps in phases:
        if steps is None:
            place(case, 12, dev)
            steps = [Step(first(case, n), 200 + n, dev) for n in (1, 2)]
            phases[-1] = (name, case, steps)
        for s in steps:
            s.graph = torch.cuda.CUDAGraph()
            settle(cpu)
            with torch.cuda.graph(s.graph):
                s.run(runner)
            graphs.append(s)
    settle(cpu)
    if rank == 0:
        print(
            f"captured {len(graphs)} graphs: {[s.case.name for s in graphs]}",
            flush=True,
        )

    for name, case, steps in phases:
        fill(model, case, 21)
        eager, whole, plain = {}, {}, {}
        for s in steps:
            s.reset()
            s.run(runner)
            settle(cpu)
            eager[s.case.name] = snapshot(runner, s)
            # the same step, every launch writing whole rows (check mode's)
            s.reset()
            with mock.patch.object(R, "whole_rows", lambda *a: True):
                s.run(runner)
            settle(cpu)
            whole[s.case.name] = snapshot(runner, s)
            if qnext:  # the same step with every launch projecting its own q | k | v
                s.reset()
                runner.qnext = False
                try:
                    s.run(runner)
                finally:
                    runner.qnext = True
                settle(cpu)
                plain[s.case.name] = snapshot(runner, s)
        for rnd in range(args.rounds):
            order = steps if rnd % 2 == 0 else steps[::-1]
            for s in order:
                s.reset()
                s.graph.replay()
                settle(cpu)
                got = snapshot(runner, s)
                ref = eager[s.case.name]
                bad = [n for n, x, y in zip(("h", "a", "K1", "V1", "K2", "V2"), got, ref) if not torch.equal(x, y)]  # fmt: skip
                n = torch.tensor([len(bad)], device=dev)
                dist.all_reduce(n, op=dist.ReduceOp.MAX)
                if rank == 0:
                    print(f"GRAPH {s.case.name} round {rnd}: replay vs eager {'bitwise equal' if not int(n) else 'DIFFERS'}", flush=True)  # fmt: skip
                if bad:
                    fails.append(f"{s.case.name} round {rnd}: the graph's replay differs from eager in {bad}")  # fmt: skip
        for s in steps:
            bad = [n for n, x, y in zip(("h", "a", "K1", "V1", "K2", "V2"), eager[s.case.name], whole[s.case.name]) if not torch.equal(x, y)]  # fmt: skip
            n = torch.tensor([len(bad)], device=dev)
            dist.all_reduce(n, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(f"CHAIN {s.case.name}: owned-column chain vs whole-row launches {'bitwise equal' if not int(n) else 'DIFFERS'}", flush=True)  # fmt: skip
            if bad:
                fails.append(f"{s.case.name}: the owned-column chain differs from whole-row launches in {bad}")  # fmt: skip
            if not qnext:
                continue
            bad = [n for n, x, y in zip(("h", "a", "K1", "V1", "K2", "V2"), eager[s.case.name], plain[s.case.name]) if not torch.equal(x, y)]  # fmt: skip
            n = torch.tensor([len(bad)], device=dev)
            dist.all_reduce(n, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(f"QNEXT {s.case.name}: the chain with qnext vs without {'bitwise equal' if not int(n) else 'DIFFERS'}", flush=True)  # fmt: skip
            if bad:
                fails.append(f"{s.case.name}: the qnext chain differs from the chain without it in {bad}")  # fmt: skip
    if jit is not None and jit_entries(runner) != jit:
        fails.append(f"{jit_entries(runner) - jit} compiles after the build")
    finish(fails, dev)


if __name__ == "__main__":
    main()
