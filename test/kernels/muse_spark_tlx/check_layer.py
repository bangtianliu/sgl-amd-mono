# SPDX-License-Identifier: Apache-2.0
"""The Muse Spark TLX layer launch against SGLang's ops, at TP8 (``torchrun
--nproc-per-node 8``): each width the spec declares, one-token decode requests and the
verify of 8 rows a request, one and two requests, on a sliding and a full layer, FP8 e4m3
KV in 16-key pages.

The launch is the runner's (``MuseTlxRunner.launch``, every launch writing whole rows as
in check mode) over the runner's packs and expert slices of SGLang-layout modules
(``common.Model``). Per (width, layer), every rank checks, against ``common``'s
reference:

* the K / V rows it wrote into the cache (and that no other slot changed);
* ``z``, its 16 heads' gated head-norm attention output (the launch's mailbox);
* ``hp``, its owned columns of the residual after attention (mailbox);
* the top-8 (every rank's the same; a pick may differ from SGLang's only at a near tie)
  and the route weights, the layer's FP32 residual out and BF16 next attention input,
  whole rows: the FFN half's reference runs on the launch's own residual after attention
  (every rank's columns) and the launch's picks, so these figures are the FFN's alone.

Then the multi-request property: a launch of several requests against each request
launched alone. Every K / V row is exact. A full layer shares its
attention tasks out over the rows (``MULTI``): ``z`` within ``MULTI_Z_ULP``. A full layer's verify of two
requests splits each request's keys 64 ways, not 128 as alone (``split``): ``z`` within
``MULTI_Z_ULP`` too. A sliding layer, and any other launch, runs the request loop
(chain1 / loop): its attention outputs (``z``, ``hp``) are bit-exact and its top-8 the same; its route weights are not (the router reduces a lone row and
rows in pairs in different orders), so they and what they weight are held to
``CHAIN1_MOE_ULP``.

And the FP8 rows are SGLang's quantization of the launch's own BF16 k / v, bit for bit:
the same step on BF16 caches in 64-key pages (``--bf16-rows``) writes those BF16 values.

To compare two builds of the launch (two Tritons: the driver imports no compiler module,
only the ``sgl_amd_mono`` tree on ``PYTHONPATH`` and its kernels), from the same seeds:
``--save DIR`` writes each launch's inputs and outputs (residual out, next attention
input, K / V rows as bytes, top-8 ids and weights, z, hp) to ``DIR/rank<r>/<case>_<kind>.pt``;
``--no-ref`` runs the launches without the reference; ``--time N`` times each launch as a
CUDA graph (warm median of N replays; ``--cold``: after an L2 flush), with the distinct
experts its rows route to.
"""

import argparse
import os
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
from common import (
    BF,
    F32,
    FP8,
    FULL,
    HEAD_DIM,
    HIDDEN,
    LOCAL_EXPERTS,
    LOCAL_KV_HEADS,
    MAX_PAGES,
    SLIDING,
    SLOTS,
    TOP_K,
    TP,
    WINDOW,
    Case,
    Model,
    _rms,
    ep_probe,
    RMS_EPS,
    INTER,
    ref_expert,
    ffn_input,
    fill,
    finish,
    fmt,
    fp8_row,
    inputs,
    jit_entries,
    kv_tolerance,
    mag_ulps,
    mailbox,
    place,
    ref_attention_half,
    ref_ffn,
    ref_route,
    route_weights,
    rows_of,
    scaled_ulps,
    setup,
    stats,
    swa_map,
    worst,
)

from sgl_amd_mono.muse_spark.muse_tlx import runner as R

# A wait's deadline: long enough that only a real stall trips it (every compile is done
# before the first launch).
DEADLINE_S = 30.0
# Decode mixes, keys a request including its row: short, past a window, long, the
# window's edges (2047, 2048, 2049 keys), a lone token.
MIXES = {
    1: [5000],
    2: [7, 30000],
    4: [7, 3000, 30000, 2049],
    8: [7, 3000, 30000, 2049, 1, 2048, 12345, 31000],
    16: [
        7,
        3000,
        30000,
        2049,
        1,
        2048,
        12345,
        31000,
        2047,
        4096,
        65,
        20000,
        513,
        8191,
        2,
        16384,
    ],
}
# Verify steps, keys before the 8 rows: below and past the full layer's LONG_KEYS (32768),
# where its splits take two key groups.
VERIFY = (3000, 40000)
# Verify steps of two requests (keys before each one's 8 rows): unequal across LONG_KEYS,
# equal, and one request with almost no cache.
VERIFY2 = ((3000, 40000), (8184, 8184), (40000, 17))

# ---- bounds: each with its reason and the value measured over the sweep -----------------
# The launch's FP32 rounding of its router sums (8192 terms a logit over 8 ranks' partial
# sums; ~2^-24 * sqrt(8192) of the terms' scale), past the derived per-row tie (``cell``).
TIE = 1e-5
BOUNDS = {}  # filled below, by name


def bound(name, value):
    BOUNDS[name] = value
    return value


# K / V rows against their exact values (``common.exact_kv``) rounded once to BF16, then
# to e4m3: the launch computes them in FP32 (q / k norm and RoPE by fma, v's two K halves
# summed), one rounding to BF16, so its BF16 value is the exact value's rounding but where
# FP32's error moves it across a BF16 rounding boundary; the e4m3 write may then round to
# the next code: one e4m3 ULP. (Against SGLang, which rounds at more points, the bound is
# per element, ``common.kv_tolerance``.) Measured: K 0, V 1.
KV_EXACT_ULP = bound("kv_exact_ulp", 1)


def launch(runner, cpu, i, case, h, a):
    """Layer ``i``'s launch of step ``case`` through ``MuseTlxRunner.launch`` (whole rows,
    as in check mode); its outputs, its mailbox values and the rows' K / V."""
    runner.backend.forward_metadata = case.meta()
    stream, attn = h.clone(), a.clone()
    step = int(runner.step.item())
    with mock.patch.object(R, "whole_rows", lambda *args: True):
        stream, a_out = runner.launch(
            i=i, rows=case.rows, q_len=case.q_len, positions=None, forward_batch=case.batch(),
            stream=stream, attn_input=attn, pre_norm_dtype=None,
        )  # fmt: skip
    torch.cuda.synchronize()
    k, v, swa = runner.caches[i]
    slots = R.write_slots(case.out_cache_loc, case.rows, runner.swa_map if swa else None).long()  # fmt: skip
    out = dict(
        h=stream.clone(), a=a_out.clone(), slots=slots,
        k=rows_of(k, slots).clone(), v=rows_of(v, slots).clone(),
        **mailbox(runner, i, runner.layers[i].full, case.rows, case.q_len, step),
        **(ep_probe(runner, i, runner.layers[i].full, case.rows, case.q_len, step) if OPTS.sentinel else {}),
    )  # fmt: skip
    runner.end_step()
    torch.cuda.synchronize()
    # the next launch reuses the peer regions of this parity: every rank is past this one
    dist.barrier(group=cpu)
    return out


def check_routing(got_ids, ref_ids, biased, tie, fails, what):
    """The launch's picks (a set a row) are SGLang's, but where they differ by experts
    within ``tie`` (a row) of the weakest pick; the launch's picks for the reference's MoE.
    Every rank's are the same."""
    ids = got_ids.long()
    every = [torch.empty_like(ids) for _ in range(dist.get_world_size())]
    dist.all_gather(every, ids)
    if any(not torch.equal(e, ids) for e in every):
        fails.append(f"{what}: the ranks' top-8 differ")
    flips = 0
    for t in range(ids.shape[0]):
        got, ref = set(ids[t].tolist()), set(ref_ids[t].tolist())
        if len(got) != TOP_K or not all(0 <= e < 256 for e in got):
            fails.append(f"{what} row {t}: picks {sorted(got)}")
            continue
        if got == ref:
            continue
        flips += 1
        bound_ = biased[t, list(ref)].min().item()
        worst_ = biased[t, list(got - ref)].min().item()
        if worst_ < bound_ - tie[t].item():
            fails.append(f"{what} row {t}: picks {sorted(got)} vs SGLang's {sorted(ref)} (score {worst_:.5f} < {bound_:.5f} - {tie[t].item():.2g})")  # fmt: skip
    return flips


SENTINEL_ULP = 8  # an expert's mid / y against SGLang's, ULPs of the group's largest (FP32 sum orders)


def sentinel_check(model, i, x, got, fails, what):
    """The BF16 EP launch's own ``mid`` (this rank's experts) and ``rr`` (its pooled columns of
    every pick) against SGLang's expert, elementwise; the sentinels (``expert_bf16``: the last
    local expert's last w13 values and last w2 value, the tiles' highest offsets) by name."""
    w, rank, dev = model.weights[i], model.rank, model.dev
    pooled = (x.to(BF).to(torch.float64) @ w.pool.to(torch.float64).T).to(BF)
    xn = _rms(pooled, RMS_EPS, w.pre_exp).to(BF)
    ids = got["ids"].long()
    refs = {}
    mid_ulp = y_ulp = 0.0
    lines = []
    for t in range(ids.shape[0]):
        for s in range(TOP_K):
            e = int(ids[t, s])
            if e not in refs:  # every row's, once an expert
                refs[e] = ref_expert(w, i, xn, e, dev)
            mid, y = (v[t : t + 1] for v in refs[e])
            if e // LOCAL_EXPERTS == rank:
                g = got["mid"][t, s]
                u = scaled_ulps(g, mid[0], BF, INTER).max().item()
                mid_ulp = max(mid_ulp, u)
                if e % LOCAL_EXPERTS == LOCAL_EXPERTS - 1:
                    lines.append(f"mid[{t},{e}][4095] {g[-1].item():.6g} ref {mid[0, -1].item():.6g}")
                    if mag_ulps(g[-1:], mid[0, -1:], BF).item() > 2:
                        fails.append(f"{what} sentinel: mid[{t}, expert {e}][4095] {g[-1].item():.6g}, SGLang's {mid[0, -1].item():.6g}")  # fmt: skip
            gy = got["rr"][t, e // LOCAL_EXPERTS, s]
            ry = y[0, rank * R.OWNED // 2 : (rank + 1) * R.OWNED // 2]
            y_ulp = max(y_ulp, scaled_ulps(gy, ry, BF, ry.numel()).max().item())
            if rank == TP - 1 and e % LOCAL_EXPERTS == LOCAL_EXPERTS - 1:
                lines.append(f"y[{t},{e}][4095] {gy[-1].item():.6g} ref {ry[-1].item():.6g}")
                if mag_ulps(gy[-1:], ry[-1:], BF).item() > 2:
                    fails.append(f"{what} sentinel: y[{t}, expert {e}][4095] {gy[-1].item():.6g}, SGLang's {ry[-1].item():.6g}")  # fmt: skip
    for n, u in (("mid", mid_ulp), ("y", y_ulp)):
        if u > SENTINEL_ULP:
            fails.append(f"{what} sentinel: {n} {u:.3g} ULPs off SGLang's (bound {SENTINEL_ULP})")
    print(f"SENTINEL {what} rank {rank}: mid max {mid_ulp:.3g} ulp, y max {y_ulp:.3g} ulp; " + "; ".join(lines[:4]), flush=True)  # fmt: skip


def pre_route(w, case, h, a, cache, what):
    """The launch's routing as the reference sees it before the launch: per rank, its local expert ids (the rows
    that picked each) and their count. Collective."""
    ids = ref_route(w, ffn_input(w, ref_attention_half(w, case, a, h, cache)["hp"]).to(BF))[0].cpu()
    if dist.get_rank() == 0:
        print(f"PREROUTE {what} ids {ids.tolist()}", flush=True)
        for r in range(TP):
            local = {}
            for row, e in (ids // LOCAL_EXPERTS == r).nonzero().tolist():
                local.setdefault(int(ids[row, e]) % LOCAL_EXPERTS, []).append(row)
            print(f"PREROUTE {what} rank {r}: {len(local)} local experts " + " ".join(f"{le}:{len(rs)}" for le, rs in sorted(local.items())), flush=True)  # fmt: skip


def cell(runner, model, cpu, case, i, seed, fails, alone, chained=None):
    """One (step, layer): the launch against the reference; with ``alone``, each request
    of a decode step against itself launched alone. Returns the rows' values (for the
    BF16-cache comparison)."""
    dev = model.dev
    w = model.weights[i]
    kind = "full" if w.full else "sliding"
    what = f"{case.name} {kind}"
    # chained: the previous launch's outputs (residual, next attention input), when this launch reads the projection it
    # handed on (qnext): the reference then projects the values the kernel projected, not a fresh draw
    h, a = chained if chained is not None else inputs(case, seed, dev)
    before = [c.view(torch.uint8).clone() for c in model.caches[i]]
    if OPTS.pre_route:
        pre_route(w, case, h, a, model.caches[i], what)
    got = launch(runner, cpu, i, case, h, a)
    # no slot but the rows' changed
    keep = torch.ones(SLOTS, dtype=torch.bool, device=dev)
    keep[got["slots"]] = False
    for c, b, n in zip(model.caches[i], before, "KV"):
        if not torch.equal(c.view(torch.uint8)[keep], b[keep]):
            fails.append(
                f"{what}: the launch wrote {n} cache slots other than its rows'"
            )
    del before
    if OPTS.save:
        save(OPTS.save, model.rank, f"{case.name}_{kind}", case, h, a, got)
    if OPTS.no_ref:
        return got, (h, a)
    ref = ref_attention_half(w, case, a, h, model.caches[i])
    # The FFN half from the launch's own residual after attention (every rank's owned
    # columns, rank order): its error is then the FFN's alone. The router on SGLang's BF16
    # input row, and on the unrounded row the launch routes on: a pick may differ from
    # SGLang's only where the two orders differ, within twice the row's largest score
    # difference between them (plus FP32's rounding of the launch's sums, ``TIE``).
    parts = [torch.empty_like(got["hp"]) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, got["hp"].contiguous())
    new = torch.cat(parts, dim=1)
    x = ffn_input(w, new)
    ids_ref, sc, biased = ref_route(w, x.to(BF))
    _, sc_k, biased_k = ref_route(w, x)
    tie = 2 * (biased - biased_k).abs().amax(-1) + TIE
    flips = check_routing(got["ids"], ids_ref, biased, tie, fails, what)
    picks = got["ids"].long()
    want_w = route_weights(sc, picks)
    want_wk = route_weights(sc_k, picks)
    h_ref, a_ref = ref_ffn(w, i, x.to(BF), new, picks, want_w, dev)
    if OPTS.sentinel:
        sentinel_check(model, i, x, got, fails, what)
    own = R.owned(model.rank)
    s = {
        "K": stats(got["k"].float(), ref["k8"].float(), FP8),  # (no FP8 masks: as FP32)
        "V": stats(got["v"].float(), ref["v8"].float(), FP8),
        "z": stats(got["z"], ref["z"], BF),
        "hp": stats(got["hp"], ref["hp"][:, own]),
        "route_w": stats(got["weights"], want_w),
        "route_wk": stats(
            got["weights"], want_wk
        ),  # against the launch's declared math
        "h": stats(got["h"], h_ref),
        "a": stats(got["a"], a_ref, BF),
    }
    # K / V: against SGLang within ``kv_tolerance`` (SGLang's own rounding of the exact
    # value, plus the two writes'), and against the exact value's single rounding to BF16
    # then e4m3 (the launch's FP32 math: one e4m3 ULP where FP32 rounds a BF16 tie the
    # other way)
    kv = {}
    for n in ("k", "v"):
        g = got[n].double()
        tol = kv_tolerance(ref[f"{n}_exact"], ref[n], g, ref[f"{n}8"])
        kv[n] = dict(
            tol=((g - ref[f"{n}8"].double()).abs() / tol).max().item(),
            exact_ulp=mag_ulps(g, fp8_row(ref[f"{n}_exact"]).double(), FP8)
            .max()
            .item(),
            exact_share=(g == fp8_row(ref[f"{n}_exact"]).double())
            .double()
            .mean()
            .item(),
        )
    s["K"].update(vs_tol=kv["k"]["tol"], vs_exact_ulp=kv["k"]["exact_ulp"], vs_exact_eq=kv["k"]["exact_share"])  # fmt: skip
    s["V"].update(vs_tol=kv["v"]["tol"], vs_exact_ulp=kv["v"]["exact_ulp"], vs_exact_eq=kv["v"]["exact_share"])  # fmt: skip
    s = {k: worst(v, dev) for k, v in s.items()}
    for k in ("K", "V"):  # worst() takes the max: the exact shares' least
        share = torch.tensor(
            [-kv[k.lower()]["exact_share"]], dtype=torch.float64, device=dev
        )
        dist.all_reduce(share, op=dist.ReduceOp.MAX)
        s[k]["vs_exact_eq"] = -share.item()
    nflip = torch.tensor([flips], device=dev)
    dist.all_reduce(nflip, op=dist.ReduceOp.MAX)
    for name, v in s.items():
        if v["nonfinite"]:
            fails.append(f"{what} {name}: {v['nonfinite']} non-finite values")
    for n in ("K", "V"):
        if s[n]["vs_tol"] > 1:
            fails.append(
                f"{what}: {n} rows {s[n]['vs_tol']:.3g}x their tolerance off SGLang's"
            )
        if s[n]["vs_exact_ulp"] > KV_EXACT_ULP:
            fails.append(f"{what}: {n} rows {s[n]['vs_exact_ulp']:.3g} e4m3 ULPs off the exact value's (bound {KV_EXACT_ULP})")  # fmt: skip
    for name, (key, b) in BOUNDS_BY_OUTPUT.items():
        val = s[name][key]
        if (val < b) if key == "cos" else (val > b):
            fails.append(f"{what} {name}: {key} {val:.6g} (bound {b})")
    if dist.get_rank() == 0:
        print(
            f"CELL {case.name} {kind} rows {case.rows}: top-8 flips {int(nflip)}",
            flush=True,
        )
        # the experts the launch ran: distinct, and per rank its highest local expert id (EP: a rank's 32)
        e = sorted(set(got["ids"].flatten().tolist()))
        top = [max([x % LOCAL_EXPERTS for x in e if x // LOCAL_EXPERTS == r], default=-1) for r in range(TP)]
        print(f"  experts  {len(e)} distinct; highest local id per rank {top}", flush=True)
        for name, v in s.items():
            print(f"  {name:8s} {fmt(v)}", flush=True)
    if alone and case.requests > 1:
        multi(runner, model, cpu, case, i, h, a, got, fails, what)
    return got, (h, a)


def multi(runner, model, cpu, case, i, h, a, got, fails, what):
    """Each request of ``case`` launched alone against its row of the launch of them all."""
    dev = model.dev
    q = case.q_len
    multi_req = model.weights[i].full and q == 1  # served_multi_req: a full layer of one-token rows
    # layer.attn_splits: a full layer's launch of more than 8 rows (two verifies) takes FULL_SPLITS_2REQ (64)
    # splits a request, a request alone FULL_SPLITS (128), so its attention is not the alone launch's bit for bit
    split_2req = model.weights[i].full and not multi_req and case.rows > 8
    names = ("k", "v", "z", "hp", "ids", "weights", "h", "a")
    # ULPs of each output at its scale: a head of z, a row of the residual and of the next
    # attention input (``scaled_ulps``; an FP32 sum's error is relative to it), each
    # weight's own
    dtypes = {"z": (BF, HEAD_DIM), "hp": (F32, R.OWNED), "weights": (F32, 1), "h": (F32, HIDDEN), "a": (BF, HIDDEN)}  # fmt: skip
    rows_off = dict.fromkeys(names, 0)
    worst_ulp = dict.fromkeys(dtypes, 0.0)
    for r in range(case.requests):
        one = launch(runner, cpu, i, case.alone(r), h[r * q : (r + 1) * q], a[r * q : (r + 1) * q])  # fmt: skip
        for name in names:
            x, y = got[name][r * q : (r + 1) * q], one[name]
            if x.dtype == FP8:
                x, y = x.view(torch.uint8), y.view(torch.uint8)
            if not torch.equal(x, y):
                rows_off[name] += 1
                if name in dtypes:
                    worst_ulp[name] = max(worst_ulp[name], scaled_ulps(x, y, *dtypes[name]).max().item())  # fmt: skip
    t = torch.tensor([rows_off[n] for n in names] + [worst_ulp[n] for n in dtypes], dtype=torch.float64, device=dev)  # fmt: skip
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    rows_off = dict(zip(names, (int(x) for x in t[: len(names)].tolist())))
    worst_ulp = dict(zip(dtypes, t[len(names) :].tolist()))
    mode = "multi" if multi_req else "split" if split_2req else "chain1" if q == 1 else "loop"
    if dist.get_rank() == 0:
        print(f"  alone ({mode}): rows differing " + " ".join(f"{n} {rows_off[n]}" + (f" ({worst_ulp[n]:.3g} ulp)" if rows_off[n] and n in dtypes else "") for n in names), flush=True)  # fmt: skip
    if rows_off["k"] or rows_off["v"]:
        fails.append(f"{what} ({mode}): K / V rows differ from each request alone ({rows_off['k']} / {rows_off['v']} rows)")  # fmt: skip
    if multi_req or split_2req:
        if worst_ulp["z"] > MULTI_Z_ULP:
            fails.append(f"{what} ({mode}): z {worst_ulp['z']:.3g} BF16 ULPs from each request alone (bound {MULTI_Z_ULP})")  # fmt: skip
        return
    # chain1 / loop: the request loop's attention is each request's alone, bit for bit
    off = {n: rows_off[n] for n in ("z", "hp")}
    if any(off.values()):
        fails.append(f"{what} ({mode}): attention outputs differ from each request alone {off}")  # fmt: skip
    for n, b in CHAIN1_MOE_ULP.items():
        if worst_ulp[n] > b:
            fails.append(f"{what} ({mode}): {n} {worst_ulp[n]:.3g} ULPs from each request alone (bound {b})")  # fmt: skip
    if rows_off["ids"]:
        fails.append(f"{what} ({mode}): {rows_off['ids']} rows' top-8 differ from each request alone")  # fmt: skip


def bf16_rows(runner, model, cpu, case, i, h, a, got, fails):
    """The step on BF16 caches in 64-key pages (the other cache the kernels read): the
    BF16 k / v rows it writes are the launch's own values, so the FP8 rows of the served
    launch must be SGLang's write of them (``fp8_row``) bit for bit."""
    dev = model.dev
    w = runner.layers[i]
    bcase = place(Case(case.name, case.lens, case.q_len, page=64), 77, dev)
    full_to_swa = torch.zeros(SLOTS, dtype=torch.int64, device=dev)
    swa_map(bcase, full_to_swa)
    caches = [torch.zeros(SLOTS, LOCAL_KV_HEADS, HEAD_DIM, dtype=BF, device=dev) for _ in range(2)]  # fmt: skip
    rows, q = case.rows, case.q_len
    table = bcase.kv_indices if w.full else bcase.swa_table
    ops = w.kernel_args(
        h=h[:, R.owned(model.rank)].contiguous(), a=a.clone(),
        seq_len=R.row_lengths(bcase.seq_lens, rows, q, case.verify),
        slot=R.write_slots(bcase.out_cache_loc, rows, None if w.full else full_to_swa),
        page_table=table, table_stride=table.stride(0) if case.requests > 1 else R.TABLE_STRIDE,
        k_cache=caches[0], v_cache=caches[1],
        h_out=torch.empty(rows, HIDDEN, dtype=F32, device=dev), a_out=torch.empty(rows, HIDDEN, dtype=BF, device=dev),
    )  # fmt: skip
    kv = runner.kv
    runner.kv = (BF, 64, WINDOW)
    try:
        for compile_only in (True, False):  # every rank compiles before any launches
            runner._call(i, full=w.full, rows=rows, chain=q, whole=True, ops=ops, compile_only=compile_only)  # fmt: skip
            torch.cuda.synchronize()
            dist.barrier(group=cpu)
    finally:
        runner.kv = kv
    slots = R.write_slots(bcase.out_cache_loc, rows, None if w.full else full_to_swa).long()  # fmt: skip
    runner.end_step()
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    kind = "full" if w.full else "sliding"
    for name, c in zip(("k", "v"), caches):
        b16 = c[slots]
        want = fp8_row(b16).view(torch.uint8)
        have = got[name].view(torch.uint8)
        bad = int((want != have).sum())
        t = torch.tensor([bad, b16.numel()], device=dev)
        dist.all_reduce(t)
        if dist.get_rank() == 0:
            print(f"  {case.name} {kind}: FP8 {name} rows vs SGLang's write of the launch's BF16 rows: {int(t[0])} of {int(t[1])} bytes differ", flush=True)  # fmt: skip
        if bad:
            fails.append(f"{case.name} {kind}: {bad} FP8 {name} bytes are not SGLang's write of the launch's BF16 values")  # fmt: skip


# z of a full layer's multi-request launch vs each request alone, in BF16 ULPs at the
# head's largest |z| (``scaled_ulps``): the rows share 128 attn tasks by their keys (a
# request alone has 128 of its own), so a row's split points, its merge and its P (two
# BF16 terms in MULTI, one alone: 2^-9 relative a term) differ; an FP32 sum of the same
# terms in another order, rounded once to BF16 before and once after the head norm
# (measured <= 2). Its top-8 may then differ at a near tie (1-2 rows seen at 8 and 16),
# which the reference check bounds. A full layer's verify of two requests (``split``) splits
# a request's keys 64 ways, 128 alone: the same kind of reordering (measured 2).
MULTI_Z_ULP = bound("multi_z_ulp", 8)
# chain1's MoE half against each request alone. The router takes one row (``_router_row``)
# or rows in pairs (``_router_rows``, every launch of more than one row), each its own
# FP32 reduction order, so a row's logits and route weights differ by FP32 ULPs from the
# row launched alone (measured <=3 random logits; --top-experts near-ties: fb 4, u198 5;
# bound 8). The experts' weighted sum then rounds to
# BF16 and may round the other way: at most a BF16 ULP of the row's scale in the next
# attention input (measured 0.25), and in the FP32 residual, a BF16 ULP's worth (2^16
# FP32 ULPs) at the row's scale (measured 1.7e4). (ULPs at the row's scale,
# ``scaled_ulps``.)
CHAIN1_MOE_ULP = {"weights": bound("chain1_weights_ulp", 8), "h": bound("chain1_h_ulp", 2**16), "a": bound("chain1_a_ulp", 1)}  # fmt: skip
# The launch's outputs against the reference, by output: (figure, bound). Each is SGLang's
# rounding against the launch's, measured over the sweep (widths 1-16, verify 8, both
# layer kinds, every rank, four seed sets: the least cosine / largest figure) with margin:
BOUNDS_BY_OUTPUT = {
    # z, the gated head-norm attention output: SGLang rounds q / k after the norm and
    # RoPE to BF16 (2^-9 relative each: a score error of ~2^-9 of |q||k|, its P's
    # relative error), the launch rounds q once from FP32 (MULTI: P as two BF16 terms);
    # data dependent, measured >= 0.99936 over four seed sets (sliding layers lowest):
    # the bound leaves 3x on 1 - cos. (A key read that should not be: +448 poison; an
    # edge key dropped: its V of +-32, ``common.EDGE_V``; either is far past it.)
    "z": ("cos", bound("z_cos", 0.998)),
    # hp, the residual after attention (FP32): z's difference through o_proj's FP32 sum
    # and SGLang's BF16 all-reduce (the launch sums the ranks' partials in FP32);
    # measured >= 0.999982 (3x)
    "hp": ("cos", bound("hp_cos", 0.99995)),
    # The FFN half runs on the launch's own hp, so its figures are the FFN's alone.
    # The route weights of the launch's picks against SGLang's (the router on the BF16
    # row): measured <= 7.0e-4 of the largest weight
    "route_w": ("rel", bound("route_w_rel", 2e-3)),
    # ... and against the launch's declared math (the router on the unrounded row): its
    # FP32 sums and the fast reciprocal of the normalization (2.5 ULP), measured <= 2.3e-7
    # (2 FP32 ULPs of the largest weight); the bound is 8
    "route_wk": ("rel", bound("route_wk_rel", 1e-6)),
    # the layer's residual out and next attention input: the launch's FP32 pre-expert norm
    # may round a BF16 input element the other way near a tie, and the experts' MXFP4
    # input quantization (e2m1 values up to 1/3 apart) may then round it to the next
    # value, moving the expert output by its share: measured >= 0.999998 on most cells,
    # 0.99972 on the worst (one such row); the bound leaves 3.5x on 1 - cos
    "h": ("cos", bound("h_cos", 0.999)),
    "a": ("cos", bound("a_cos", 0.999)),
}


def tap_check(runner, cpu, case, i, h, a, got, fails, what):
    """``--tap``: layer ``i``'s launch of ``case`` as the runner serves a DFlash2 capture layer
    (owned columns out, the bf16 aux row stored by the launch: ``tap``) against the same
    launch writing whole rows (``got``): the aux slot is ``bf16(h)`` of the whole rows, the
    other slots untouched, the owned columns and the next attention input the same, all bit
    for bit."""
    runner.backend.forward_metadata = case.meta()
    stream, attn = h.clone(), a.clone()
    aux = torch.full((case.rows, 3 * R.HIDDEN), float("nan"), dtype=BF, device=h.device)
    with mock.patch.object(R, "whole_rows", lambda *args: False):
        stream_out, a_out = runner.launch(
            i=i, rows=case.rows, q_len=case.q_len, positions=None, forward_batch=case.batch(),
            stream=stream, attn_input=attn, pre_norm_dtype=None, aux=aux, aux_slot=1,
        )  # fmt: skip
    torch.cuda.synchronize()
    owned_out = runner._owned.clone()
    runner.end_step()
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    H = R.HIDDEN
    bad = [
        n
        for n, ok in (
            ("aux slot != bf16(h)", torch.equal(aux[:, H : 2 * H], got["h"].to(BF))),
            ("other aux slots written", bool(aux[:, :H].isnan().all() and aux[:, 2 * H :].isnan().all())),
            ("owned h != whole h's columns", torch.equal(owned_out, got["h"][:, R.owned(dist.get_rank())])),
            ("next attention input differs", torch.equal(a_out, got["a"])),
            ("caller's stream written", torch.equal(stream_out, h)),
        )
        if not ok
    ]
    n = torch.tensor([len(bad)], device=h.device)
    dist.all_reduce(n, op=dist.ReduceOp.MAX)
    for b in bad:
        fails.append(f"{what} tap: {b} (rank {dist.get_rank()})")
    if dist.get_rank() == 0:
        print(f"TAP {case.name} {'full' if runner.layers[i].full else 'sliding'} rows {case.rows}: {'ok' if int(n) == 0 else 'FAIL'}", flush=True)  # fmt: skip


def save(root, rank, name, case, h, a, got):
    """A launch's inputs and outputs, one file a rank (``ROOT/rank<r>/<name>.pt``): to
    compare two builds (compilers) of the launch byte for byte or by ULP."""
    out = os.path.join(root, f"rank{rank}")
    os.makedirs(out, exist_ok=True)
    blob = dict(
        lens=list(case.lens), q_len=case.q_len, h_in=h, a_in=a,
        h_out=got["h"], a_out=got["a"],  # the layer's FP32 residual, the next attention input
        k_rows=got["k"].view(torch.uint8), v_rows=got["v"].view(torch.uint8), slots=got["slots"],
        ids=got["ids"], route_weights=got["weights"], z=got["z"], hp=got["hp"],
    )  # fmt: skip
    torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in blob.items()}, os.path.join(out, f"{name}.pt"))  # fmt: skip


def time_cell(runner, model, cpu, case, i, h, a, got, replays, cold):
    """Layer ``i``'s launch of ``case`` (whole rows) and its step's tag captured in a CUDA
    graph, the inputs restored first in the graph (the same routing every replay): the
    warm median over ``replays`` back-to-back replays (one event pair each), and with
    ``cold`` the median over replays each after an L2 / MALL flush (a 512 MiB write) and
    a CPU barrier (its release skew is in the figure). The ranks' largest medians."""
    dev = model.dev
    runner.backend.forward_metadata = case.meta()
    batch = case.batch()
    h0, a0 = h.clone(), a.clone()
    stream, attn = h.clone(), a.clone()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    with (
        mock.patch.object(R, "whole_rows", lambda *args: True),
        torch.cuda.graph(graph),
    ):
        stream.copy_(h0)
        attn.copy_(a0)
        runner.launch(
            i=i, rows=case.rows, q_len=case.q_len, positions=None, forward_batch=batch,
            stream=stream, attn_input=attn, pre_norm_dtype=None,
        )  # fmt: skip
        runner.end_step()
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(replays)]  # fmt: skip
    for s, e in ev:
        s.record()
        graph.replay()
        e.record()
    torch.cuda.synchronize()
    warm = sorted(s.elapsed_time(e) for s, e in ev)[replays // 2] * 1e3
    cold_us = 0.0
    if cold:
        flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
        times = []
        for _ in range(replays):
            flush.fill_(1)
            torch.cuda.synchronize()
            dist.barrier(group=cpu)
            s, e = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            s.record()
            graph.replay()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1e3)
        cold_us = sorted(times)[replays // 2]
        del flush
    dist.barrier(group=cpu)
    del graph
    t = torch.tensor([warm, cold_us], dtype=torch.float64, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    experts = got["ids"].unique().numel()
    if dist.get_rank() == 0:
        kind = "full" if model.weights[i].full else "sliding"
        print(f"TIME {case.name} {kind} rows {case.rows}: warm median {t[0].item():.1f} us ({replays} replays)" + (f", cold median {t[1].item():.1f} us" if cold else "") + f", {experts} distinct experts", flush=True)  # fmt: skip


OPTS = argparse.Namespace(save=None, no_ref=False, sentinel=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="1,2,4,8,16", help="decode widths (one-token requests)")  # fmt: skip
    ap.add_argument("--verify", type=int, default=1, help="1: the verifies of 8 rows a request (one and two requests) too")  # fmt: skip
    ap.add_argument("--bf16-rows", type=int, default=16, help="decode width of the BF16-cache comparison (0: none)")  # fmt: skip
    ap.add_argument("--seed", type=int, default=0, help="offset of every seed (the data)")  # fmt: skip
    ap.add_argument("--save", default=None, help="DIR: save every launch's inputs and outputs, DIR/rank<r>/<case>_<kind>.pt")  # fmt: skip
    ap.add_argument("--no-ref", action="store_true", help="run (and save / time) the launches only: no reference, no checks but the cache's untouched slots")  # fmt: skip
    ap.add_argument("--time", type=int, default=0, help="N: time each launch as a CUDA graph, the median of N replays")  # fmt: skip
    ap.add_argument("--bf16-experts", action="store_true", help="the kernel layers' experts BF16 (as layers 0 and 61): the launch's expert-parallel path")  # fmt: skip
    ap.add_argument("--top-experts", action="store_true", help="bias the router to every rank's last local expert (ids 31, 63, .., 255): every row picks those 8")  # fmt: skip
    ap.add_argument("--sentinel", action="store_true", help="with --bf16-experts: the last local experts' last weights large, and every expert's mid / y checked elementwise")  # fmt: skip
    ap.add_argument("--pre-route", action="store_true", help="before each launch: the reference's routing (pre-launch cache, so near ties may differ), per rank its local expert ids and their rows")  # fmt: skip
    ap.add_argument("--cold", action="store_true", help="with --time: also the median of N replays each after an L2 flush")  # fmt: skip
    ap.add_argument("--tap", type=int, default=0, help="1: also each cell as a DFlash2 capture launch (owned columns + the kernel's aux tap) against its whole-rows launch, bit for bit")  # fmt: skip
    args = ap.parse_args()
    OPTS.save, OPTS.no_ref, OPTS.sentinel = args.save, args.no_ref, args.sentinel
    OPTS.pre_route = args.pre_route
    assert not args.sentinel or args.bf16_experts, "--sentinel checks the BF16 EP experts"
    widths = [int(x) for x in args.widths.split(",") if x]
    rank, dev, cpu = setup()
    model = Model(rank, dev, bf16_experts=args.bf16_experts, top_experts=args.top_experts, sentinel=args.sentinel)
    runner = model.runner(cpu)
    runner.set_deadline(DEADLINE_S)
    shapes = (
        {(rows, 1) for rows in widths} | {(1, 1)} | ({(8, 8), (16, 8)} if args.verify else set())
    )
    for rows, q in sorted(shapes):
        # each kernel layer's key, with its qnext role (..., own, nxt) as ``MuseTlxRunner.variants`` keys it
        keys = set()
        for i in sorted(runner.kernel_layers):
            pn = runner._plan_of(i, rows, q)
            role = () if pn == (True, False) else pn
            keys.add((runner._is_full(i), rows, q, True, False) + role)
            if args.tap:
                keys.add((runner._is_full(i), rows, q, False, True) + role)
        for key in sorted(keys):
            runner._compile(key)
            runner._compiled.add(key)
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    runner.bind(
        SimpleNamespace(forward_metadata=None, max_num_pages=MAX_PAGES), model.pool()
    )
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    jit = jit_entries(runner)
    cases = [Case(f"decode{rows}", MIXES[rows], 1) for rows in widths]
    if args.verify:
        cases += [Case(f"verify8@{n}", [n + 8], 8) for n in VERIFY]
        cases += [Case(f"verify2x8@{m},{n}", [m + 8, n + 8], 8) for m, n in VERIFY2]
    fails = []
    kept = {}
    for c, case in enumerate(cases):
        place(case, 1000 + c + 101 * args.seed, dev)
        fill(model, case, 2000 + c + 101 * args.seed)
        for i in (SLIDING, FULL):
            chained = None
            if i == FULL and not runner._plan_of(FULL, case.rows, case.q_len)[0]:
                g, _ = kept[(case.name, SLIDING)]
                chained = (g["h"].clone(), g["a"].clone())
                if rank == 0:
                    print(f"CHAINED {case.name}: the full launch reads the sliding launch's qnext projection; its inputs are that launch's outputs", flush=True)  # fmt: skip
            # alone checks after both layers: a launch that hands the next layer its projection (qnext) is followed by
            # that layer's launch, as served; a request alone (8 rows: no qnext) between them would break the hand-off
            kept[(case.name, i)] = cell(runner, model, cpu, case, i, 3000 + 10 * c + i + 101 * args.seed, fails, alone=False, chained=chained)  # fmt: skip
            if args.tap:
                got, (h, a) = kept[(case.name, i)]
                kind = "full" if model.weights[i].full else "sliding"
                tap_check(runner, cpu, case, i, h, a, got, fails, f"{case.name} {kind}")
            if args.time:
                got, (h, a) = kept[(case.name, i)]
                time_cell(runner, model, cpu, case, i, h, a, got, args.time, args.cold)
        if case.requests > 1 and not args.no_ref:
            for i in (SLIDING, FULL):
                got, (h, a) = kept[(case.name, i)]
                multi(runner, model, cpu, case, i, h, a, got, fails, f"{case.name} {'full' if model.weights[i].full else 'sliding'}")  # fmt: skip
    if jit is not None and jit_entries(runner) != jit:
        fails.append(f"{jit_entries(runner) - jit} compiles after the bind: a served launch's key the build did not compile")  # fmt: skip
    if args.bf16_rows and not args.no_ref:
        name = f"decode{args.bf16_rows}"
        case = next(c for c in cases if c.name == name)
        for i in (SLIDING, FULL):
            got, (h, a) = kept[(name, i)]
            bf16_rows(runner, model, cpu, case, i, h, a, got, fails)
    if rank == 0:
        print("BOUNDS", BOUNDS, BOUNDS_BY_OUTPUT, flush=True)
    finish(fails, dev)


if __name__ == "__main__":
    main()
