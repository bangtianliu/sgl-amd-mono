"""The fused q | k | v | output-gate projection of one Muse Spark rank.

The rank's BF16 weight is ``[2304, 8192]``: 144 blocks of 16 rows. A task takes one block and one half of K
(128 KiB): one CU cannot stream 256 KiB as fast as the memory can, so the q | k | v blocks spread over 160 CTAs.

* qkvg, 160 tasks: the q | k | v blocks (rows 0 .. 1279).
* gate, 128 tasks: the output-gate blocks (rows 1280 .. 2303).
* qnext, 160 tasks: the fused next-layer QKV projection (the runner's ``qnext``, default off; ``layer.layer_plan``):
  the next layer's qkvg tasks at the end of this launch. Their input is this launch's output rows, which the out
  tasks publish as plain words (``moe_tail``); their partial sums go to global memory, where the next launch's head
  and attention tasks read them with plain loads instead of polling ``qkvg``. That launch has no qkvg stage: its
  attention starts at once.
* mw, 128 tasks (verify launches of 8 or 16 rows on the FP8 serving cache): the next layer's q | k | v rows warmed
  into the MALL in this launch's tail, on the unpool CTAs between their ex2 and unpool tasks (:func:`mw_stage`).

A task issues its weight loads first, then reads its K half of the attention input rows that the previous launch
wrote, and publishes its 16 FP32 partial sums per row. A consumer adds the two halves and rounds the sum to BF16
(:func:`rows`), as the regular path rounds its FP32 sums.
"""

from __future__ import annotations

import os

import triton
import triton.experimental.gluon.language as gl  # layout specs only (glayout)
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import bf16, mailbox, mx, schedule
from .._tlx import UTLX_BUFFER_ACCESSES, barrier, glayout, lanes, next_pow2, shared
from ..glayouts import blocked, pin
from ..plan import Stage, placement
from .dims import GATE_ROW, HIDDEN, QKVG

KSPLIT = tl.constexpr(2)
# [QST] TLX_QST=1: at rows <= 8 a qnext task consumes its K half out task by out task (poll that task's flags, load its
# columns, run the chain steps they feed), so only the last out task's share follows out; same steps, same order
# (exact). TLX_QST=2: also 16 out tasks a row with qnext at rows <= 8 (layer.layer_plan).
QST = int(os.environ.get("TLX_QST", "0"))
QST_K = tl.constexpr(QST)
# [CWQ] TLX_CWQ=1: qnext's anxf flags polled on the scalar path (mailbox.poll_rows_flags_scalar). The vector poll's
# vmcnt(0) waited for the qnext weights issued before it, so the anx loads only issued once the weights had landed.
CWQ = tl.constexpr(os.environ.get("TLX_CWQ", "0") == "1")
QKV_BLOCKS = tl.constexpr(GATE_ROW // 16)  # 80
GATE_BLOCKS = tl.constexpr((QKVG - GATE_ROW) // 16)  # 64

# FP32 partial sums [K half][row]: of q | k | v, and of the gate.
REGIONS = (
    ("qkvg", int(KSPLIT) * int(GATE_ROW)),
    ("gate", int(KSPLIT) * (int(QKVG) - int(GATE_ROW))),
)

# A projection row in global memory (qnext's output, the next launch's input).
PROJ_WORDS = tl.constexpr(int(KSPLIT) * int(GATE_ROW))


def stages(bases: dict[str, int], own: bool) -> tuple[Stage, ...]:
    """QKVG (when the launch computes its own projection: ``own``) and gate, placed by ``bases``: a task a 16-row
    block and K half."""
    qkv, gate = placement(bases, ("qkvg", "gate"))
    return ((Stage("qkvg", int(KSPLIT * QKV_BLOCKS), qkv, writes=("qkvg", )), ) if own else
            ()) + (Stage("gate", int(KSPLIT * GATE_BLOCKS), gate, writes=("gate", )), )


# MWT: the next layer's q | k | v rows warmed into the MALL in this launch's tail, so its front reads them from the
# MALL instead of HBM, and only the tail's few MB stream between the warm and that read. Rows 0 .. 1279 are blocks
# 0 .. 79, one contiguous 21 MB (a block's 16 rows x K sit together). A task reads one dword of every 128-byte line
# of its share and drops the values (no numerics change). The tasks run on the unpool CTAs after their ex2 task
# (``layer.layer_plan``): their unpool task first waits for comb2's rows, longer than the touches take.
MW_TASKS = 128
MW_LINES = tl.constexpr(int(GATE_ROW) * int(HIDDEN) * 2 // 128 // MW_TASKS)  # 1280
assert int(MW_LINES) * MW_TASKS * 128 == int(GATE_ROW) * int(HIDDEN) * 2
# [XMW] (rows <= 8): the warm's shards matched to the XCD that reads them. The next launch's qkvg task
# j (CTA qkvg base + j, XCD (base + j) % 8) reads 128 KiB chunk j of these rows (block j // 2, K half j % 2). As
# placed above, an mw task warms 160 KiB that another XCD reads in 7 cases of 8, so only the MALL keeps it. With
# TLX_XMW=1 (rows <= 8) the 16 mw tasks on XCD x (task t, CTA % 8 == x, r = t // 8) warm the 20 chunks read on XCD x,
# 1280 lines each as before, so the lines can sit in that XCD's L2 too. Same lines, same count, loads only: exact.
_XMW = os.environ.get("TLX_XMW", "0") == "1"
XMW_CHUNK_LINES = tl.constexpr(128 * 1024 // 128)  # 1024 lines of a qkvg task's 128 KiB
assert int(GATE_ROW) * int(HIDDEN) * 2 == 160 * int(XMW_CHUNK_LINES) * 128 and MW_TASKS % 8 == 0
assert (MW_TASKS // 8) * int(MW_LINES) == 20 * int(XMW_CHUNK_LINES)


@triton.constexpr_function
def xmw(rows):
    """XMW in a launch of ``rows`` rows (:data:`_XMW`, at most 8 rows)."""
    return _XMW and int(rows) <= 8


def mw_stages(base: int) -> tuple[Stage, ...]:
    """MW, :data:`MW_TASKS` tasks from ``base``."""
    return (Stage("mw", MW_TASKS, base), )


@triton.jit
def mw_stage(task, w, sink, never, XM: tl.constexpr = False, QB: tl.constexpr = 0):
    """MW task ``task`` (:func:`mw_stages`): read one dword of each of the :data:`MW_LINES` 128-byte lines of its
    share of the next layer's q | k | v rows (``w``: its fused weight, BF16 ``[2304, 8192]`` in 16-row blocks).
    ``sink``: an int64 buffer the values would go to, ``never``: a runtime false (the masked store keeps the loads,
    and the CTA waits for them before it moves on). ``XM`` (XMW): the shard of this CTA's XCD's chunks; ``QB``: the
    qkvg stage's base CTA."""
    wd = w.to(tl.pointer_type(tl.int32), bitcast=True)
    NW: tl.constexpr = tlx.num_warps()
    L: tl.constexpr = blocked([4], [64], [NW], [0])
    BLOCK: tl.constexpr = NW * 64 * 4
    i = pin(tl.arange(0, BLOCK), L)
    acc = pin(tl.zeros([BLOCK], tl.int32), L)
    for k in tl.static_range(0, MW_LINES, BLOCK):
        line = k + i
        if XM:
            # [XMW] chunk j is read on XCD (QB + j) % 8, so XCD x reads chunks j = xq + 8 c, xq = (x - QB) % 8, c < 20;
            # line ll of those 20 MB/8 is line ll % 1024 of chunk xq + 8 (ll // 1024).
            xq = (tl.program_id(0) + 8 - QB % 8) % 8
            ll = task // 8 * MW_LINES + line
            at = ((xq + 8 * (ll // XMW_CHUNK_LINES)) * XMW_CHUNK_LINES + ll % XMW_CHUNK_LINES).to(tl.int64) * 32
        else:
            at = (task * MW_LINES + line).to(tl.int64) * 32
        acc = pin(acc ^ pin(tl.load(wd + at, mask=line < MW_LINES, other=0), L), L)
    tl.store(sink + i, acc.to(tl.int64), mask=(i < 16) & never)


def next_stages(bases: dict[str, int]) -> tuple[Stage, ...]:
    """The next layer's qkvg tasks (qnext), placed by ``bases``."""
    (qnext, ) = placement(bases, ("qnext", ))
    return (Stage("qnext", int(KSPLIT * QKV_BLOCKS), qnext, reads=("anx", "anxf")), )


@triton.jit
def _block_stage(mb, task, w, a, a_stride, FIRST: tl.constexpr, N: tl.constexpr, region: tl.constexpr):
    """Task ``task`` of a stage of ``N`` rows from block ``FIRST``: block ``FIRST + task // 2``, K half
    ``task % 2``."""
    R: tl.constexpr = schedule.rows(mb.plan)
    blk = task // KSPLIT
    half = task % KSPLIT
    KITS: tl.constexpr = HIDDEN // 32 // KSPLIT
    tiles = bf16.load_weight_tiles(
        w,
        nb0=FIRST + blk,
        K=HIDDEN,
        kit0=half * KITS,
        KITS=KITS,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    x_smem = bf16.load_global_rows(a, a_stride, half * (HIDDEN // KSPLIT), HIDDEN // KSPLIT, R)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
    return out, half * N + blk * 16


@triton.constexpr_function
def _rows_put_layout(nw, RP):
    """``BlockedLayout([1, 1], [4, 16], [nw, 1], [1, 0])`` of ``[RP, 16]``: each value in few lanes (the GEMV result layout repeats each value across many lanes, and every copy would be a store)."""
    return glayout(gl.BlockedLayout([1, 1], [4, 16], [nw, 1], [1, 0]), [RP, 16])


@triton.jit
def _put_rows(mb, region: tl.constexpr, out, at):
    """Put the 16 partial sums of every row of ``out`` (FP32 ``[RP, 16]``) at ``at`` of each row's copy of
    ``region``, in one put."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = out.shape[0]
    cl: tl.constexpr = _rows_put_layout(tlx.num_warps(), RP)
    # + 0.0 maps -0.0 to +0.0, as a sum that starts from zero does.
    v = tlx.require_layout(out + 0.0, cl)
    r = tl.arange(0, RP)[:, None]
    i = tl.arange(0, 16)[None, :]
    # The padding rows repeat the last row; the mask skips their stores. (i >= 0) is always true: it broadcasts the
    # row mask to the tile's shape.
    mb.put_pinned(region, tlx.require_layout(mb.row_offset(r) + at + i, cl), v.to(tl.int32, bitcast=True), cl,
                  mask=tlx.require_layout((r < R) & (i >= 0), cl))


@triton.jit
def qkvg_stage(mb, task, w, a, a_stride):
    """QKVG task ``task``: half ``task % 2`` of K of q | k | v rows ``16 (task // 2) ..`` of every token row.

    Args:
        w: The rank's fused weight, BF16 ``[2304, 8192]`` (``weights.bf16_tiles``).
        a: The attention input, BF16 ``[rows, 8192]`` with row stride ``a_stride`` (the previous launch's output).
    """
    out, at = _block_stage(mb, task, w, a, a_stride, 0, GATE_ROW, "qkvg")
    _put_rows(mb, "qkvg", out, at)


@triton.jit
def qkvg_stage_entry(scratch, step, layer, bases, w, a, a_stride, PLAN: tl.constexpr, RANK: tl.constexpr,
                     WORLD: tl.constexpr, task, BOU: tl.constexpr = False):
    """:func:`qkvg_stage` as a CTA's first task (WE): its x and weight loads go out first; the peers' bases and the
    launch tag load after x lands (scalar loads: their wait would otherwise hold back the stream at entry). Returns
    the peers' deltas and the tag (``mailbox.load_peers``, ``mailbox.launch_tag``) for the CTA's later tasks."""
    R: tl.constexpr = schedule.rows(PLAN)
    blk = task // KSPLIT
    half = task % KSPLIT
    KITS: tl.constexpr = HIDDEN // 32 // KSPLIT
    tiles = bf16.load_weight_tiles(
        w,
        nb0=blk,
        K=HIDDEN,
        kit0=half * KITS,
        KITS=KITS,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    x_smem = bf16.load_global_rows(a, a_stride, half * (HIDDEN // KSPLIT), HIDDEN // KSPLIT, R)
    # After x's barrier: ahead of it, the scheduler hoists these scalar loads above the stream's first loads, and the
    # descriptors' lgkmcnt(0) then waits for them.
    deltas = mailbox.load_peers(bases, RANK, layer & 1, WORLD, BOU).deltas
    tag = mailbox.launch_tag(step, layer)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
    mb = mailbox.Mailbox(scratch, tag, PLAN, mailbox.Peers(deltas, RANK, layer & 1, WORLD if BOU else 0))
    _put_rows(mb, "qkvg", out, half * GATE_ROW + blk * 16)
    return deltas, tag


@triton.jit
def qkvg_gate_entry(scratch, step, layer, bases, w, a, a_stride, PLAN: tl.constexpr, RANK: tl.constexpr,
                    WORLD: tl.constexpr, task, g_task, g_active, BOU: tl.constexpr = False):
    """[XL] :func:`qkvg_stage_entry`, then (``g_active``) the CTA's gate task ``g_task`` on the x rows already in LDS
    instead of loading them again. The caller guarantees ``g_task == task`` (both stages from one base), so the K half
    is the same. Returns the peers' deltas and the tag."""
    R: tl.constexpr = schedule.rows(PLAN)
    blk = task // KSPLIT
    half = task % KSPLIT
    KITS: tl.constexpr = HIDDEN // 32 // KSPLIT
    tiles = bf16.load_weight_tiles(
        w,
        nb0=blk,
        K=HIDDEN,
        kit0=half * KITS,
        KITS=KITS,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    x_smem = bf16.load_global_rows(a, a_stride, half * (HIDDEN // KSPLIT), HIDDEN // KSPLIT, R)
    deltas = mailbox.load_peers(bases, RANK, layer & 1, WORLD, BOU).deltas
    tag = mailbox.launch_tag(step, layer)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
    mb = mailbox.Mailbox(scratch, tag, PLAN, mailbox.Peers(deltas, RANK, layer & 1, WORLD if BOU else 0))
    _put_rows(mb, "qkvg", out, half * GATE_ROW + blk * 16)
    if g_active:
        g_blk = g_task // KSPLIT
        g_tiles = bf16.load_weight_tiles(
            w,
            nb0=QKV_BLOCKS + g_blk,
            K=HIDDEN,
            kit0=half * KITS,
            KITS=KITS,
            SPLIT=8,
            NW=1,
            GROUP=1,
            GROUP_STRIDE=0,
        )
        g_out = bf16.gemv(x_smem, g_tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
        _put_rows(mb, "gate", g_out, half * (QKVG - GATE_ROW) + g_blk * 16)
    return deltas, tag


@triton.jit
def gate_stage(mb, task, w, a, a_stride):
    """Gate task ``task``: half ``task % 2`` of K of gate rows ``16 (task // 2) ..`` (rows ``1280 + 16 (task // 2)
    ..`` of ``w``), as :func:`qkvg_stage`."""
    out, at = _block_stage(mb, task, w, a, a_stride, QKV_BLOCKS, QKVG - GATE_ROW, "gate")
    _put_rows(mb, "gate", out, at)


@triton.jit
def qnext_stage(mb, task, w, proj, OUT_PER_ROW: tl.constexpr):
    """Qnext task ``task``: :func:`qkvg_stage` of the next layer, from this launch's output rows.

    It issues its weight loads (:func:`qnext_tiles`), polls the flags of the out tasks of its K half in every row,
    reads their words (``anx``), and stores its 16 FP32 partial sums per row at ``proj`` + row * ``PROJ_WORDS``, as
    the qkvg region holds them (:func:`qnext_finish`).

    Args:
        w: The next layer's fused weight, BF16 ``[2304, 8192]``.
        proj: int32 ``[rows, PROJ_WORDS]``: the next launch's projection.
        OUT_PER_ROW: Out tasks a row; each publishes ``8192 / OUT_PER_ROW`` values of its row and raises flag
            ``task`` of ``anxf``.
    """
    tiles = qnext_tiles(w, task)
    if QST_K > 0 and schedule.rows(mb.plan) <= 8:
        qnext_finish_stream(mb, task, tiles, proj, OUT_PER_ROW)
    else:
        qnext_finish(mb, task, tiles, proj, OUT_PER_ROW)


@triton.jit
def qnext_tiles(w, task):
    """Issue qnext task ``task``'s weight loads (128 KiB; nothing waits on them here)."""
    KITS: tl.constexpr = HIDDEN // 32 // KSPLIT
    return bf16.load_weight_tiles(
        w,
        nb0=task // KSPLIT,
        K=HIDDEN,
        kit0=(task % KSPLIT) * KITS,
        KITS=KITS,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )


@triton.jit
def qnext_finish(mb, task, tiles, proj, OUT_PER_ROW: tl.constexpr):
    """:func:`qnext_stage` after its weight loads (:func:`qnext_tiles`)."""
    R: tl.constexpr = schedule.rows(mb.plan)
    blk = task // KSPLIT
    half = task % KSPLIT
    # The out tasks of this K half, in every row: one flag each, a flag a thread.
    F: tl.constexpr = OUT_PER_ROW // KSPLIT
    # One flag a thread, pinned to one blocked layout (as bf16.load_local_word_rows; uTLX).
    LANES: tl.constexpr = blocked([1], [64], [tlx.num_warps()], [0])
    n = pin(tl.arange(0, 64 * tlx.num_warps()), LANES)
    if CWQ:
        mb.poll_rows_flags_scalar("anxf", half * F, F, R)
    else:
        mb.poll_many_pinned(("anxf", ), (mb.row_offset(tl.minimum(n // F, R - 1)) + half * F + n % F, ), LANES)
    barrier()
    x_smem = bf16.load_local_word_rows(mb, "anx", half * (HIDDEN // KSPLIT), HIDDEN // KSPLIT, R)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
    # As _put_rows: pinned to the put layout (uTLX), and + 0.0 as the qkvg region's values.
    RP: tl.constexpr = out.shape[0]
    cl: tl.constexpr = _rows_put_layout(tlx.num_warps(), RP)
    v = tlx.require_layout(out + 0.0, cl)
    r = tl.arange(0, RP)[:, None]
    i = tl.arange(0, 16)[None, :]
    at = tlx.require_layout(r * PROJ_WORDS + half * GATE_ROW + blk * 16 + i, cl)
    tl.store(proj + at, v.to(tl.int32, bitcast=True), mask=tlx.require_layout((r < R) & (i >= 0), cl))


@triton.jit
def qnext_finish_stream(mb, task, tiles, proj, OUT_PER_ROW: tl.constexpr):
    """[QST] :func:`qnext_finish`, out task by out task: for each out task ``c`` of this K half (in order), poll its
    flag in every row, load its columns of every row into their slice of the LDS rows, and issue the chain steps
    they feed (out task ``c`` holds kits ``KPC c ..``: chain steps ``SPC c ..``). The accumulator, the steps' order,
    the tiles and the A values are :func:`qnext_finish`'s (``bf16.gemv``), so the partial sums are the same."""
    R: tl.constexpr = schedule.rows(mb.plan)
    blk = task // KSPLIT
    half = task % KSPLIT
    F: tl.constexpr = OUT_PER_ROW // KSPLIT  # out tasks of a K half in a row: the chunks
    KS: tl.constexpr = HIDDEN // KSPLIT
    CV: tl.constexpr = KS // F  # values a chunk
    KI: tl.constexpr = KS // 32
    KP: tl.constexpr = next_pow2(KI)
    RP: tl.constexpr = next_pow2(R)
    KPC: tl.constexpr = CV // 32  # kits a chunk
    SPLIT: tl.constexpr = tiles[0].shape[0]
    NW: tl.constexpr = tiles[0].shape[2] // 16
    SPC: tl.constexpr = KPC // SPLIT  # chain steps a chunk
    tl.static_assert(KP == KI and KPC % SPLIT == 0 and len(tiles) == F * SPC and RP <= 8)
    nw: tl.constexpr = tlx.num_warps()
    LANES: tl.constexpr = blocked([1], [64], [nw], [0])
    n = pin(tl.arange(0, 64 * nw), LANES)
    # bf16.load_local_word_rows' buffer and view
    words = shared([RP, KP, 16], tl.int32, mx._padded_rows([RP, KP, 16], KP * 16, 8))
    x_smem = tlx.local_reinterpret(words, tl.bfloat16, [RP, KP, 32], layout=mx._padded_rows([RP, KP, 32], KP * 32, 16))
    ml: tl.constexpr = bf16.mfma_layout(SPLIT, NW)
    acc = tlx.require_layout(tl.zeros([SPLIT, 16, 16 * NW], tl.float32), ml)
    NC: tl.constexpr = RP * KPC * 16  # words a chunk
    L: tl.constexpr = bf16._blocked_1d(NC, nw)
    LB: tl.constexpr = blocked([1], [64], [nw], [0])
    for c in tl.static_range(F):
        mb.poll_many_pinned(("anxf", ), (mb.row_offset(tl.minimum(n, R - 1)) + half * F + c, ), LANES)
        barrier()
        p = tlx.require_layout(tl.arange(0, NC), L)
        row = tlx.require_layout(tl.minimum(p // (KPC * 16), R - 1), L)
        at = tlx.require_layout(2 * mb.row_offset(row) + (half * KS + c * CV) // 2 + p % (KPC * 16), L)
        if UTLX_BUFFER_ACCESSES:
            got = tlx.require_layout(mb.load_words("anx", at), L)
        else:
            got = tlx.require_layout(mb.load_words("anx", pin(at, LB), LB), L)
        tlx.local_store(tlx.local_slice(words, [0, c * KPC, 0], [RP, KPC, 16]), tl.reshape(got, [RP, KPC, 16]))
        barrier()
        for s in tl.static_range(SPC):
            a = bf16._a_tile(x_smem, (c * SPC + s) * SPLIT, 0, RP, SPLIT, NW)
            acc = tlx.require_layout(tl.dot(a, tiles[c * SPC + s], acc), ml)
        if c < F - 1:
            # A side-effect asm that reads (and ties) acc: the chunk's MFMAs stay ahead of the next chunk's poll
            # (also a side-effect asm). Without it the scheduler sinks all 16 steps past the last poll.
            acc = tlx.require_layout(
                tl.inline_asm_elementwise("; qst chunk fence", "=v,0", [acc], dtype=tl.float32, is_pure=False,
                                          pack=1), ml)
    out = mx.gemv_result(acc, RP)  # FP32 [RP, 16]
    # As qnext_finish.
    cl: tl.constexpr = _rows_put_layout(tlx.num_warps(), RP)
    v = tlx.require_layout(out + 0.0, cl)
    r = tl.arange(0, RP)[:, None]
    i = tl.arange(0, 16)[None, :]
    at_p = tlx.require_layout(r * PROJ_WORDS + half * GATE_ROW + blk * 16 + i, cl)
    tl.store(proj + at_p, v.to(tl.int32, bitcast=True), mask=tlx.require_layout((r < R) & (i >= 0), cl))


@triton.jit
def rows(got, AXIS: tl.constexpr):
    """The BF16-rounded projection values (FP32) from the polled partial sums ``got``, whose ``AXIS`` holds (half 0,
    half 1)."""
    halves = got.to(tl.float32, bitcast=True)
    return tl.sum(halves, axis=AXIS).to(tl.bfloat16).to(tl.float32)
