"""The BF16 experts of one rank of layers 0 and 61 (MoE EP8: 32 whole experts a rank): slt, xb, ug, dn.

Layers 0 and 61 keep BF16 experts, each whole on one rank (EP8: expert ``e`` on rank ``e // 32``), where layers 1 ..
60 split every MXFP4 expert over the 8 ranks (``moe_experts``). The stages before (route, topk, pool) and after
(comb, unpool, out) are the same; comb takes each (row, pick)'s pooled row from the one rank that ran its expert
(``moe_tail.comb_stages``, ``EP``) instead of summing 8 ranks' K-slice partials.

* slt, 1 task: ``moe_experts.slot_table_stage`` (the union of the launch's picked experts and the ``[pick, row]``
  table). A rank runs the union's local experts (:func:`_local_experts`), in expert order.
* xb, ``moe_experts.xq_tasks``: the pooled rows' pre-expert RMS norm (as xq), rounded to BF16 into the local ``xb``
  (no MXFP4 quantization: the experts read BF16).
* ug, ``UG_TASKS``: task ``t`` runs gate|up block ``t`` (intermediate values ``16 t ..``) of every local expert over
  the whole K, every row of the launch (a row that did not pick the expert is computed and dropped: the stage is
  weight-bound), SiLU(gate) * up of the BF16-rounded products, BF16, to the local ``mid`` of each (row, pick) that
  picked the expert, then a ``midf`` flag a (expert, task).
* dn, ``DN_TASKS``: the local experts share the 256 tasks (:func:`_dn_share`); a task runs output blocks of one
  expert (``16`` pooled columns a block) over the whole K from ``mid``, BF16, put into the owner rank's ``rr`` (the
  rank owning those pooled columns), at this rank's source slot.

Both weight stages stream K in chunks (``UG_CHUNK`` / ``DN_CHUNK`` k-iterations): a chunk's loads go out before the
previous chunk's MFMAs, across expert (ug) and block (dn) boundaries, so the weight loads never drain and at most two
chunks (64 VGPRs a wave; at 16 rows half chunks, 32 VGPRs: :func:`chunk`) are held; the MFMA chain is ``bf16.gemv``'s, in the same order (bit for bit).

Weights: ``w13`` ``[32 * 8192, 4096]`` and ``w2`` ``[32 * 4096, 4096]`` BF16, the rank's 32 experts stacked
(gate rows, then up rows, of an expert), in ``weights.bf16_tiles`` order.
"""

from __future__ import annotations

import os

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import bf16, mx, schedule
from .._scheduling import wave_uniform_i32
from .._tlx import barrier, next_pow2, shared
from ..glayouts import blocked, convert, pin
from .dims import WORLD
from .moe_experts import (K_SLICE, KSPLIT, L_CG, L_CG_G, L_CG_GJ, L_CG_J, L_CG_Q, L_LANES, OWNED_OUT, POOLED,
                          PRE_EPS, TOP_K, XQ_GROUPS, ar, ex1_poll_slt, union_of, xq_rows, xq_tasks, _row_picks)
from .moe_pool import bf16_words, pairs_layout, split_pairs

LOCAL_EXPERTS = tl.constexpr(32)
EP_INTER = tl.constexpr(4096)  # an expert's intermediate width (whole, EP8)
UG_TASKS = tl.constexpr(256)  # EP_INTER // 16
DN_TASKS = tl.constexpr(256)
DN_BLOCKS = tl.constexpr(256)  # POOLED // 16
MID_WORDS = tl.constexpr(TOP_K * EP_INTER // 2)  # a row's mid: a (pick, intermediate pair) a word

PEERS = ()
FIXED = ()


def regions(rows):
    """The mailbox regions of the EP expert stages, per row. The flags of ``xbf`` and ``midf`` sit in row 0's copy."""
    from .moe_experts import regions as tp_regions
    slt = tuple(r for r in tp_regions(rows) if r[0] in ("slt", "sltf", "rr"))
    return slt + (
        ("xb", int(POOLED) // 4),  # BF16 pairs, a word each: POOLED // 2 words
        ("xbf", int(KSPLIT) * int(XQ_GROUPS)),
        ("mid", int(MID_WORDS) // 2),
        ("midf", int(LOCAL_EXPERTS) * int(UG_TASKS)),
    )


def stages(bases, rows):
    """slt, xb, ug and dn, placed by ``bases``."""
    from ..plan import Stage, placement
    slt, xb, ug, dn = placement(bases, ("slt", "xb", "ug", "dn"))
    return (
        Stage("slt", 1, slt, reads=("route", ), writes=("slt", "sltf")),
        Stage("xb", xq_tasks(rows), xb, reads=("cg", ), writes=("xb", "xbf")),
        Stage("ug", int(UG_TASKS), ug, reads=("slt", "sltf", "xb", "xbf", "route"), writes=("mid", "midf")),
        Stage("dn", int(DN_TASKS), dn, reads=("route", "slt", "sltf", "mid", "midf"), writes=("rr", )),
    )


# ---------------------------------------------------------------------------------------------------- xb
@triton.jit
def xb_stage(mb, task, pre_gain):
    """xb task ``task``: K quarter ``task % KSPLIT`` of row group ``task // KSPLIT``: the RMS norm over the whole
    pooled row (as ``moe_experts.xq_stage``), times the pre-expert gain, BF16 pairs into ``xb``, then its flag."""
    R: tl.constexpr = schedule.rows(mb.plan)
    G_: tl.constexpr = xq_rows(R)
    ks = task % KSPLIT
    grp = task // KSPLIT
    gr = ar(G_, L_CG_G)[:, None, None]
    q = ar(KSPLIT, L_CG_Q)[None, :, None]
    j = ar(K_SLICE // 2, L_CG_J)
    pair = q * (K_SLICE // 2) + j[None, None, :]
    got = pin(mb.poll_pinned("cg", mb.row_offset(grp * G_ + gr) + pair, L_CG), L_CG)
    c = ks * K_SLICE + 2 * j
    gain_lo = pin(tlx.buffer_load(pre_gain, pin(c, L_CG_J)), L_CG_J)
    gain_hi = pin(tlx.buffer_load(pre_gain, pin(c + 1, L_CG_J)), L_CG_J)
    lo = pin((got << 16).to(tl.float32, bitcast=True), L_CG)
    hi = pin((got & -65536).to(tl.float32, bitcast=True), L_CG)
    sq = pin(lo * lo + hi * hi, L_CG)
    inv = tl.rsqrt(tl.sum(pin(tl.sum(sq, axis=1), L_CG_GJ), axis=1) / POOLED + PRE_EPS)[:, None]
    mine = pin(tl.broadcast_to(q == ks, got.shape), L_CG)
    inv = pin(tl.broadcast_to(inv, [G_, K_SLICE // 2]), L_CG_GJ)
    glo = pin(tl.broadcast_to(gain_lo[None, :], [G_, K_SLICE // 2]), L_CG_GJ)
    ghi = pin(tl.broadcast_to(gain_hi[None, :], [G_, K_SLICE // 2]), L_CG_GJ)
    lo = pin(pin(pin(tl.sum(pin(tl.where(mine, lo, 0.0), L_CG), axis=1), L_CG_GJ) * inv, L_CG_GJ) * glo, L_CG_GJ)
    hi = pin(pin(pin(tl.sum(pin(tl.where(mine, hi, 0.0), L_CG), axis=1), L_CG_GJ) * inv, L_CG_GJ) * ghi, L_CG_GJ)
    word = pin(mx.pack_bf16_pairs(tl.join(lo, hi).to(tl.bfloat16)), L_CG_GJ)
    r = grp * G_ + ar(G_, _rows_of(L_CG_GJ))[:, None]
    jj = ar(K_SLICE // 2, _cols_of(L_CG_GJ))[None, :]
    mb.store_words("xb", pin(2 * mb.row_offset(r) + ks * (K_SLICE // 2) + jj, L_CG_GJ), word,
                   mask=pin((r < R) & (jj >= 0), L_CG_GJ))
    mb.raise_flag("xbf", ks * XQ_GROUPS + grp)


@triton.constexpr_function
def _rows_of(L):
    from ..glayouts import G
    import triton.experimental.gluon.language as gl
    return G(gl.SliceLayout(1, L.g))


@triton.constexpr_function
def _cols_of(L):
    from ..glayouts import G
    import triton.experimental.gluon.language as gl
    return G(gl.SliceLayout(0, L.g))


# ---------------------------------------------------------------------------------------------------- local experts
@triton.jit
def _local_mask(union, RANK: tl.constexpr):
    """The launch's local experts as a bit mask (bit ``e - 32 RANK``) and their count."""
    ids, owner, _, _, _ = union
    local = (owner > 0) & (ids // LOCAL_EXPERTS == RANK)
    bits = tl.sum(tl.where(local, 1 << (ids % LOCAL_EXPERTS), 0), axis=0)
    n = tl.sum(local.to(tl.int32), axis=0)
    return bits, n


@triton.jit
def _local_expert(bits, j):
    """The ``j``-th set bit of ``bits`` (the ``j``-th local expert, in expert order), -1 past the last."""
    e = j * 0 - 1
    seen = j * 0
    for b in tl.static_range(32):
        hit = ((bits >> b) & 1) != 0
        e = tl.where(hit & (seen == j), b, e)
        seen += hit.to(tl.int32)
    return e


@triton.jit
def _slot_rows(union, expert, R: tl.constexpr, RP: tl.constexpr):
    """``(pick [RP], routed [RP])``: each row's pick of ``expert`` (its index among the row's ``TOP_K`` picks), and
    whether the row picked it (unrouted rows read pick 0, masked)."""
    picks = _row_picks(union, expert, R)
    i = tl.arange(0, RP)
    pick = tl.full([RP], -1, tl.int32)
    for r in tl.static_range(R):
        pick = tl.where(i == r, picks[r], pick)
    routed = pick >= 0
    return tl.where(routed, pick, 0), routed


# ---------------------------------------------------------------------------------------------------- ug
# [SCAN] ug walks its local experts with s_ff1 on a wave-uniform remainder mask instead of two 32-step scans an
# expert (``_local_expert(bits, j)`` and ``(bits, j + 1)``). Same experts, same order: control and indices only.
SCAN = tl.constexpr(os.environ.get("TLX_SCAN", "0") == "1")


@triton.jit
def _ff1(bits):
    """[SCAN] Index of the lowest set bit of the wave-uniform ``bits``, -1 if none (``s_ff1_i32_b32``)."""
    return tl.inline_asm_elementwise("s_ff1_i32_b32 $0, $1", "=s,s", [bits], dtype=tl.int32, is_pure=True, pack=1)


UG_CHUNK = tl.constexpr(32)  # k-iterations a ug chunk (8 tiles of SPLIT 4: 32 VGPRs a wave); 4 chunks an expert
DN_CHUNK = tl.constexpr(64)  # k-iterations a dn chunk (8 tiles of SPLIT 8: 32 VGPRs a wave); 2 chunks a block


@triton.constexpr_function
def chunk(full, rows):
    """A stage's chunk (k-iterations) at ``rows`` rows: ``full`` up to 8 rows, half at 16 (16 rows' A tiles and
    accumulator leave no room for two full chunks under 256 VGPRs: stock Triton spills)."""
    return full if rows <= 8 else full // 2


@triton.jit
def _ug_tiles(w13, le, task, KIT0: tl.constexpr, CH: tl.constexpr):
    """Chunk ``KIT0 ..`` (``CH`` k-iterations) of gate|up block ``task`` of local expert ``le``: N wave 0 reads
    gate rows ``16 task ..``, wave 1 the same up rows (``EP_INTER`` rows later), 4 K-split waves.

    The 32 experts' tiles are 2 GiB, and a buffer load's resource covers 2 GiB - 2 bytes (its byte offset an i32):
    the expert's own base (a 64-bit scalar address) keeps the offsets within one expert's 64 MiB."""
    return bf16.load_weight_tiles(
        w13 + le.to(tl.int64) * (2 * EP_INTER * POOLED),
        nb0=task,
        K=POOLED,
        kit0=KIT0,
        KITS=CH,
        SPLIT=4,
        NW=2,
        GROUP=1,
        GROUP_STRIDE=EP_INTER // 16,
    )


@triton.jit
def _gemv_acc(x_smem, tiles, KIT0: tl.constexpr, acc, ROWS: tl.constexpr):
    """``bf16.gemv``'s MFMA chain over one chunk's tiles (k-iterations ``KIT0 ..``), into ``acc`` (FP32
    ``[SPLIT, 16, 16 NW]`` in the MFMA layout). Chunks chained in K order are ``bf16.gemv`` over the whole K, bit
    for bit (the same MFMAs on the same accumulator, in the same order)."""
    SPLIT: tl.constexpr = tiles[0].shape[0]
    NW: tl.constexpr = tiles[0].shape[2] // 16
    RP: tl.constexpr = x_smem.type.shape[0] if ROWS > 1 else 1
    ml: tl.constexpr = bf16.mfma_layout(SPLIT, NW)
    for i in tl.static_range(len(tiles)):
        a = bf16._a_tile(x_smem, KIT0 + i * SPLIT, 0, RP, SPLIT, NW)
        acc = tlx.require_layout(tl.dot(a, tiles[i], acc), ml)
    return acc


@triton.jit
def ug_stage(mb, task, w13, RANK: tl.constexpr):
    """ug task ``task``: intermediate values ``16 task ..`` of every local expert, every row."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = next_pow2(R)
    CH: tl.constexpr = chunk(UG_CHUNK, R)
    union = union_of(ex1_poll_slt(mb))
    bits, n = _local_mask(union, RANK)
    le0 = _local_expert(bits, 0)
    tiles = _ug_tiles(w13, tl.maximum(le0, 0), task, 0, CH)  # in flight under the xb wait
    # Every xb task's flag, then the rows (local words).
    f = pin(tl.arange(0, 64), L_LANES)
    NG: tl.constexpr = next_pow2(R) // xq_rows(R)  # xb row groups
    f = tl.minimum(f, KSPLIT * NG - 1)
    mb.poll_many_pinned(("xbf", ), (pin((f // NG) * XQ_GROUPS + f % NG, L_LANES), ), L_LANES)
    barrier()
    x_smem = _load_xb_rows(mb, R)
    NK: tl.constexpr = POOLED // 32 // CH
    if SCAN:
        rem = wave_uniform_i32(bits.to(tl.int32))
    else:
        rem = bits.to(tl.int32)
    for j in range(n):
        if SCAN:
            le = _ff1(rem)
            rem = rem & (rem - 1)
            nxt = tl.maximum(_ff1(rem), 0)  # past the last: expert 0's chunk, read and unused
        else:
            le = _local_expert(bits, j)
            nxt = tl.maximum(_local_expert(bits, j + 1), 0)  # past the last: expert 0's chunk, read and unused
        acc = tlx.require_layout(tl.zeros([4, 16, 32], tl.float32), bf16.mfma_layout(4, 2))
        # K chunks streamed: the next chunk's loads (the next expert's first after the last) go out before this
        # chunk's MFMAs, so the loads never drain between chunks or experts; 2 chunks (64 VGPRs) a wave at most
        for k in tl.static_range(NK):
            if k + 1 < NK:
                nt = _ug_tiles(w13, le, task, (k + 1) * CH, CH)
            else:
                nt = _ug_tiles(w13, nxt, task, 0, CH)
            acc = _gemv_acc(x_smem, tiles, k * CH, acc, R)
            tiles = nt
        out = mx.gemv_result(acc, RP)  # FP32 [RP, 32]: gate 0 .. 15, up 16 .. 31
        pick, routed = _slot_rows(union, RANK * LOCAL_EXPERTS + le, R, RP)
        _ug_epilogue(mb, out, task, pick, routed, le, R)


@triton.jit
def _load_xb_rows(mb, R: tl.constexpr):
    """``bf16.load_local_word_rows(mb, "xb", 0, POOLED, R)`` with the pad words (``at >= POOLED // 2``) 0 under the
    load's mask, not a select after it: on stock u the loaded words' layout is not the index's (arith.select layout
    error at rows 4). Kept here so the shared helper (qkvg's FP8 path) is unchanged."""
    KS: tl.constexpr = POOLED
    tl.static_assert(KS % 32 == 0)
    KP: tl.constexpr = next_pow2(KS // 32)
    RP: tl.constexpr = next_pow2(R)
    p = tlx.require_layout(tl.arange(0, RP * KP * 16), bf16._blocked_1d(RP * KP * 16, tlx.num_warps()))
    row = tl.minimum(p // (KP * 16), R - 1)
    at = p % (KP * 16)
    got = mb.load_words_masked("xb", 2 * mb.row_offset(row) + tl.minimum(at, KS // 2 - 1), at < KS // 2)
    words = shared([RP, KP, 16], tl.int32, mx._padded_rows([RP, KP, 16], KP * 16, 8))
    tlx.local_store(words, tl.reshape(got, [RP, KP, 16]))
    barrier()
    return tlx.local_reinterpret(words, tl.bfloat16, [RP, KP, 32], layout=mx._padded_rows([RP, KP, 32], KP * 32, 16))


@triton.jit
def _ug_epilogue(mb, out, task, pick, routed, le, R: tl.constexpr):
    """SiLU(gate) * up of the BF16-rounded products, BF16 pairs to ``mid`` of each routed (row, pick), then the
    expert's flag of this task."""
    RP: tl.constexpr = out.shape[0]
    nw: tl.constexpr = tlx.num_warps()
    o3 = tl.reshape(out, [RP, 2, 16])
    # the halves' index at o3's full shape: stock u's ``tl.where`` does not broadcast a [1, 2, 1] condition
    # against o3's linear layout (arith.select shape error)
    half = tl.broadcast_to(tl.arange(0, 2)[None, :, None], [RP, 2, 16])
    gate = tl.sum(tl.where(half == 0, o3, 0.0), axis=1)
    up = tl.sum(tl.where(half == 1, o3, 0.0), axis=1)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    h = gate / (1.0 + tl.exp(-gate)) * up  # FP32 [RP, 16]
    word, row, p = bf16_words(h, 16)
    WL: tl.constexpr = split_pairs(pairs_layout(nw), RP, 16)
    pk = pin(tl.reshape(tl.broadcast_to(pick[:, None], [RP, 8]), [RP, 8]), WL)
    ok = pin(tl.reshape(tl.broadcast_to(routed[:, None], [RP, 8]), [RP, 8]), WL)
    at = 2 * mb.row_offset(row) + pk * (EP_INTER // 2) + task * 8 + p
    mb.store_words("mid", at, word, mask=ok & (row < R))
    mb.raise_flag("midf", le * UG_TASKS + task)


# ---------------------------------------------------------------------------------------------------- dn
@triton.jit
def _dn_share(task, n):
    """The local expert ``j`` of dn task ``task`` (of ``n`` local experts, ``n`` >= 1), its first output block and the
    block stride: expert ``j`` takes tasks ``ceil(256 j / n) ..``."""
    j = (task * n) // DN_TASKS
    c0 = (j * DN_TASKS + n - 1) // n
    c1 = ((j + 1) * DN_TASKS + n - 1) // n
    return j, task - c0, c1 - c0


@triton.jit
def _dn_tiles(w2, le, block, KIT0: tl.constexpr, CH: tl.constexpr):
    """Chunk ``KIT0 ..`` (``CH`` k-iterations) of down block ``block`` of local expert ``le``, from the
    block's own base (the expert's, as ``_ug_tiles``, plus the block's): the buffer offsets are then the same
    constants in every block. With the block in the offsets, stock u's axis analysis loses their contiguity in the
    block loop (``block`` the loop's induction variable) and loads the tiles 2 bytes at a time."""
    return bf16.load_weight_tiles(
        w2 + le.to(tl.int64) * (POOLED * EP_INTER) + block.to(tl.int64) * (EP_INTER // 32 * 512),
        nb0=0,
        K=EP_INTER,
        kit0=KIT0,
        KITS=CH,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )


@triton.jit
def _mid_rows(mb, pick, R: tl.constexpr):
    """Each row's ``mid`` of its pick of the expert (``pick [RP]``), whole, into LDS for :func:`bf16.gemv`. In groups
    of up to 8 rows, each group's loads in LANES (on uTLX one asm of the thread's loads and one wait; without, a
    wait after each load) and into LDS before the next group's: 16 rows in one group spill on stock u."""
    RP: tl.constexpr = next_pow2(R)
    KP: tl.constexpr = EP_INTER // 32
    G: tl.constexpr = 8 if RP > 8 else RP
    nw: tl.constexpr = tlx.num_warps()
    LANES: tl.constexpr = blocked([1], [64], [nw], [0])
    words = bf16._word_rows_smem(RP, KP)
    for g in tl.static_range(RP // G):
        p = pin(tl.arange(0, G * KP * 16), LANES)
        row = g * G + p // (KP * 16)
        at = p % (KP * 16)
        pk = tl.zeros_like(p)
        for r in tl.static_range(G):
            pk = tl.where(row == g * G + r, tl.sum(tl.where(tl.arange(0, RP) == g * G + r, pick, 0), axis=0), pk)
        got = mb.load_words("mid", pin(2 * mb.row_offset(tl.minimum(row, R - 1)) + pk * (EP_INTER // 2) + at, LANES),
                            LANES)
        bf16._store_word_rows(words, got, g, G, RP, KP)
    barrier()
    return bf16._bf16_rows_view(words, RP, KP)


@triton.jit
def dn_stage(mb, task, w2, RANK: tl.constexpr):
    """dn task ``task``: output blocks of one local expert (:func:`_dn_share`), each 16 pooled columns of every row
    that picked it, BF16, into the owner rank's ``rr``."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = next_pow2(R)
    union = union_of(ex1_poll_slt(mb))
    bits, n = _local_mask(union, RANK)
    if n > 0:
        j, sub, step = _dn_share(task, n)
        le = _local_expert(bits, j)
        CH: tl.constexpr = chunk(DN_CHUNK, R)
        tiles = _dn_tiles(w2, le, sub, 0, CH)  # in flight under the midf wait
        pick, routed = _slot_rows(union, RANK * LOCAL_EXPERTS + le, R, RP)
        f = pin(tl.arange(0, UG_TASKS), L_LANES)
        mb.poll_many_pinned(("midf", ), (le * UG_TASKS + f, ), L_LANES)
        barrier()
        x_smem = _mid_rows(mb, pick, R)
        NK: tl.constexpr = EP_INTER // 32 // CH
        for b in range(sub, DN_BLOCKS, step):
            nb = tl.minimum(b + step, DN_BLOCKS - 1)  # past the last: a block read and unused
            acc = tlx.require_layout(tl.zeros([8, 16, 16], tl.float32), bf16.mfma_layout(8, 1))
            for k in tl.static_range(NK):  # streamed as ug's
                if k + 1 < NK:
                    nt = _dn_tiles(w2, le, b, (k + 1) * CH, CH)
                else:
                    nt = _dn_tiles(w2, le, nb, 0, CH)
                acc = _gemv_acc(x_smem, tiles, k * CH, acc, R)
                tiles = nt
            out = mx.gemv_result(acc, RP)  # FP32 [RP, 16]
            _dn_put(mb, out, b, pick, routed, R, RANK)


@triton.jit
def _dn_put(mb, out, block, pick, routed, R: tl.constexpr, RANK: tl.constexpr):
    """Block ``block``'s BF16 pairs of each routed (row, pick), into rank ``block // 32``'s ``rr`` at this rank's
    source slot (``moe_tail.comb_stages`` reads them from the one rank that ran the pick's expert)."""
    RP: tl.constexpr = out.shape[0]
    nw: tl.constexpr = tlx.num_warps()
    word, row, p = bf16_words(out, 16)
    WL: tl.constexpr = split_pairs(pairs_layout(nw), RP, 16)
    pk = pin(tl.reshape(tl.broadcast_to(pick[:, None], [RP, 8]), [RP, 8]), WL)
    ok = pin(tl.reshape(tl.broadcast_to(routed[:, None], [RP, 8]), [RP, 8]), WL)
    owner = block // (OWNED_OUT // 16)
    at = mb.row_offset(row) + ((RANK * TOP_K + pk) * OWNED_OUT + (block % (OWNED_OUT // 16)) * 16) // 2 + p
    mb.put_peer_pinned("rr", owner, at, word, WL, mask=ok & (row < R), EACH=True)  # rows r, r + 8 a thread at 16


# ---------------------------------------------------------------------------------------------------- [BCS]
# Kept after every EP definition so that, with TLX_BCS unset, the EP stages' source lines (and so their ISA) are unchanged.
from .dims import BCS  # noqa: E402
from .moe_experts import _slot_expert  # noqa: E402

# [BCS] mid and midf cross the ranks (every rank's ug pushes its inter slice of every union expert to every rank)
BCS_ON = tl.constexpr(BCS)
PEERS = ("mid", "midf") if BCS else ()
BCS_INTER = tl.constexpr(512)  # [BCS] a rank's inter rows (gate and up each) and owned output columns of an expert
BCS_BLOCKS = tl.constexpr(32)  # [BCS] BCS_INTER // 16: a rank's ug blocks and dn blocks of an expert


@triton.jit
def ug_any(mb, task, w13, RANK: tl.constexpr):
    """ug task ``task``: :func:`bcs_ug_stage` with TLX_BCS=1, else :func:`ug_stage`."""
    if BCS_ON:
        bcs_ug_stage(mb, task, w13, RANK)
    else:
        ug_stage(mb, task, w13, RANK)


@triton.jit
def dn_any(mb, task, w2, RANK: tl.constexpr):
    """dn task ``task``: :func:`bcs_dn_stage` with TLX_BCS=1, else :func:`dn_stage`."""
    if BCS_ON:
        bcs_dn_stage(mb, task, w2, RANK)
    else:
        dn_stage(mb, task, w2, RANK)
# Column split (TLX_BCS=1). Weights (``runner.bcs_expert_tiles``): ``w13`` ``[256 * 1024, 4096]``, expert ``e``'s gate
# rows ``512 r ..`` then up rows ``512 r ..`` (r this rank); ``w2`` ``[256 * 512, 4096]``, expert ``e``'s output rows
# ``512 r ..``; both in ``weights.bf16_tiles`` order (a 16-row-aligned row slice of the EP tiles, bit for bit).
# * ug: task ``t`` runs block ``b = t % 32`` (inter values ``512 r + 16 b ..``) of union slots ``t // 32, + 8, ..``;
#   its BF16 mid words go to every rank's ``mid`` (at the whole-inter offset), then flag
#   ``midf[slot u: row u // 8, (u % 8) * 256 + 32 r + b]`` on every rank.
# * dn: the union experts share the 256 tasks (:func:`_dn_share` over the union count); a task waits for its slot's 256
#   flags (8 ranks x 32 blocks), loads the whole mid rows, and runs its blocks of the rank's 32 output blocks over the
#   whole K, put into this rank's ``rr`` at the expert's EP source slot (``e // 32``): comb reads what it read in EP.
# Slots index the flags: every rank builds the same union from the same route words.


@triton.jit
def _bcs_ug_tiles(w13, e, b, KIT0: tl.constexpr, CH: tl.constexpr):
    """:func:`_ug_tiles` on the column-split w13: expert ``e``'s 1024 rows (gate 512, then up 512), block ``b``."""
    return bf16.load_weight_tiles(
        w13 + e.to(tl.int64) * (2 * BCS_INTER * POOLED),
        nb0=b,
        K=POOLED,
        kit0=KIT0,
        KITS=CH,
        SPLIT=4,
        NW=2,
        GROUP=1,
        GROUP_STRIDE=BCS_BLOCKS,
    )


@triton.jit
def _bcs_midf(mb, u):
    """Pair offset (row 0 relative) of union slot ``u``'s 256 midf flags."""
    return mb.row_offset(u // TOP_K) + (u % TOP_K) * UG_TASKS


@triton.jit
def bcs_ug_stage(mb, task, w13, RANK: tl.constexpr):
    """[BCS] ug task ``task``: inter values ``512 RANK + 16 (task % 32) ..`` of union slots ``task // 32, + 8, ..``."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = next_pow2(R)
    CH: tl.constexpr = chunk(UG_CHUNK, R)
    union = union_of(ex1_poll_slt(mb))
    _, _, _, count, _ = union
    b = task % BCS_BLOCKS
    u0 = task // BCS_BLOCKS
    tiles = _bcs_ug_tiles(w13, tl.maximum(_slot_expert(union, u0), 0), b, 0, CH)  # in flight under the xb wait
    f = pin(tl.arange(0, 64), L_LANES)
    NG: tl.constexpr = next_pow2(R) // xq_rows(R)  # xb row groups
    f = tl.minimum(f, KSPLIT * NG - 1)
    mb.poll_many_pinned(("xbf", ), (pin((f // NG) * XQ_GROUPS + f % NG, L_LANES), ), L_LANES)
    barrier()
    x_smem = _load_xb_rows(mb, R)
    NK: tl.constexpr = POOLED // 32 // CH
    for u in range(u0, count, TOP_K):
        e = _slot_expert(union, u)
        nxt = tl.maximum(_slot_expert(union, u + TOP_K), 0)  # past the last: expert 0's chunk, read and unused
        acc = tlx.require_layout(tl.zeros([4, 16, 32], tl.float32), bf16.mfma_layout(4, 2))
        for k in tl.static_range(NK):  # streamed as ug_stage's
            if k + 1 < NK:
                nt = _bcs_ug_tiles(w13, e, b, (k + 1) * CH, CH)
            else:
                nt = _bcs_ug_tiles(w13, nxt, b, 0, CH)
            acc = _gemv_acc(x_smem, tiles, k * CH, acc, R)
            tiles = nt
        out = mx.gemv_result(acc, RP)  # FP32 [RP, 32]: gate 0 .. 15, up 16 .. 31
        pick, routed = _slot_rows(union, e, R, RP)
        _bcs_ug_epilogue(mb, out, b, pick, routed, u, R, RANK)


@triton.jit
def _bcs_ug_epilogue(mb, out, b, pick, routed, u, R: tl.constexpr, RANK: tl.constexpr):
    """:func:`_ug_epilogue`'s words (inter block ``32 RANK + b``) into every rank's ``mid``, then slot ``u``'s flag of
    this block on every rank."""
    RP: tl.constexpr = out.shape[0]
    nw: tl.constexpr = tlx.num_warps()
    o3 = tl.reshape(out, [RP, 2, 16])
    half = tl.broadcast_to(tl.arange(0, 2)[None, :, None], [RP, 2, 16])
    gate = tl.sum(tl.where(half == 0, o3, 0.0), axis=1)
    up = tl.sum(tl.where(half == 1, o3, 0.0), axis=1)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    h = gate / (1.0 + tl.exp(-gate)) * up  # FP32 [RP, 16]
    word, row, p = bf16_words(h, 16)
    WL: tl.constexpr = split_pairs(pairs_layout(nw), RP, 16)
    pk = pin(tl.reshape(tl.broadcast_to(pick[:, None], [RP, 8]), [RP, 8]), WL)
    ok = pin(tl.reshape(tl.broadcast_to(routed[:, None], [RP, 8]), [RP, 8]), WL)
    at = 2 * mb.row_offset(row) + pk * (EP_INTER // 2) + (RANK * BCS_BLOCKS + b) * 8 + p
    words = word.to(tl.int32, bitcast=True)
    for q in tl.static_range(WORLD):
        base = mb.peers.translate(mb._words("mid"), q)
        tlx.buffer_store(words, base, at, mask=ok & (row < R), cache=".wt")
    mb.raise_flag_peers("midf", _bcs_midf(mb, u) + RANK * BCS_BLOCKS + b)


@triton.jit
def _bcs_dn_tiles(w2, e, block, KIT0: tl.constexpr, CH: tl.constexpr):
    """:func:`_dn_tiles` on the column-split w2: expert ``e``'s 512 output rows, block ``block`` (of 32)."""
    return bf16.load_weight_tiles(
        w2 + e.to(tl.int64) * (BCS_INTER * EP_INTER) + block.to(tl.int64) * (EP_INTER // 32 * 512),
        nb0=0,
        K=EP_INTER,
        kit0=KIT0,
        KITS=CH,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )


@triton.jit
def bcs_dn_stage(mb, task, w2, RANK: tl.constexpr):
    """[BCS] dn task ``task``: output blocks of one union expert (:func:`_dn_share` over the union), of the rank's 32
    (pooled columns ``512 RANK ..``), over the whole K, into this rank's ``rr``."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = next_pow2(R)
    union = union_of(ex1_poll_slt(mb))
    _, _, _, n, _ = union
    if n > 0:
        j, sub, step = _dn_share(task, n)
        if sub < BCS_BLOCKS:
            e = _slot_expert(union, j)
            CH: tl.constexpr = chunk(DN_CHUNK, R)
            tiles = _bcs_dn_tiles(w2, e, sub, 0, CH)  # in flight under the midf wait
            pick, routed = _slot_rows(union, e, R, RP)
            f = pin(tl.arange(0, UG_TASKS), L_LANES)
            mb.poll_many_pinned(("midf", ), (_bcs_midf(mb, j) + f, ), L_LANES)
            barrier()
            x_smem = _mid_rows(mb, pick, R)
            NK: tl.constexpr = EP_INTER // 32 // CH
            for b in range(sub, BCS_BLOCKS, step):
                nb = tl.minimum(b + step, BCS_BLOCKS - 1)  # past the last: a block read and unused
                acc = tlx.require_layout(tl.zeros([8, 16, 16], tl.float32), bf16.mfma_layout(8, 1))
                for k in tl.static_range(NK):
                    if k + 1 < NK:
                        nt = _bcs_dn_tiles(w2, e, b, (k + 1) * CH, CH)
                    else:
                        nt = _bcs_dn_tiles(w2, e, nb, 0, CH)
                    acc = _gemv_acc(x_smem, tiles, k * CH, acc, R)
                    tiles = nt
                out = mx.gemv_result(acc, RP)  # FP32 [RP, 16]
                _bcs_dn_put(mb, out, b, pick, routed, e // LOCAL_EXPERTS, R, RANK)


@triton.jit
def _bcs_dn_put(mb, out, b, pick, routed, src, R: tl.constexpr, RANK: tl.constexpr):
    """:func:`_dn_put` of local block ``b`` into this rank's own ``rr`` at source slot ``src`` (the expert's EP rank)."""
    RP: tl.constexpr = out.shape[0]
    nw: tl.constexpr = tlx.num_warps()
    word, row, p = bf16_words(out, 16)
    WL: tl.constexpr = split_pairs(pairs_layout(nw), RP, 16)
    pk = pin(tl.reshape(tl.broadcast_to(pick[:, None], [RP, 8]), [RP, 8]), WL)
    ok = pin(tl.reshape(tl.broadcast_to(routed[:, None], [RP, 8]), [RP, 8]), WL)
    at = mb.row_offset(row) + ((src * TOP_K + pk) * OWNED_OUT + b * 16) // 2 + p
    mb.put_peer_pinned("rr", RANK, at, word, WL, mask=ok & (row < R), EACH=True)
