"""Muse Spark model dimensions of one rank of eight (TP8)."""

import os

import triton
import triton.language as tl

WORLD = tl.constexpr(8)
HIDDEN = tl.constexpr(8192)
HEAD_DIM = tl.constexpr(64)
Q_HEADS = tl.constexpr(16)  # 128 / 8
KV_HEADS = tl.constexpr(2)  # 16 / 8
Q = tl.constexpr(1024)  # Q_HEADS * HEAD_DIM: the q, output gate and attention widths
KV = tl.constexpr(128)  # KV_HEADS * HEAD_DIM
# The fused projection's rows, in QKVOGateParallelLinear's order: q | k | v | gate.
K_ROW = tl.constexpr(1024)
V_ROW = tl.constexpr(1152)
GATE_ROW = tl.constexpr(1280)
QKVG = tl.constexpr(2304)


# [RO3] Row-owned combine (TLX_RO3): at 8 or 16 rows on the MXFP4 experts, rank ``row // (rows / 8)``
# combines all 4096 pooled columns of its rows (ex2 puts a row's partials to its owner; comb's sums-of-squares
# exchange is local). Off: the column-owned combine.
_RO3 = int(os.environ.get("TLX_RO3", "0"))
RO3 = tl.constexpr(_RO3)
# [RO3b] With the row-owned combine: comb polls the route weights next to its gain loads, before the rz poll (they
# were published before the MoE stages), not after the ss3 put. The same words: bit-exact.
_RO3B = int(os.environ.get("TLX_RO3B", "0"))
RO3B = tl.constexpr(_RO3B)


@triton.constexpr_function
def ro3b(rows):
    """[RO3b] The route-weight hoist at ``rows`` rows: TLX_RO3B=1 at every row-owned row count, TLX_RO3B=16 at 16 only
    (on an MI350X bench the hoist costs ~0.5 us/layer at 8 rows; 16 rows keep it)."""
    return _RO3B == 1 or _RO3B == int(rows)


# [RW16] (c=2): the RO3b hoist on the column-owner comb path past 8 rows: the route-weight poll right after the
# gain loads, before the rz poll (same words, so exact). Rows <= 8 and the EP path unchanged.
RW16 = tl.constexpr(int(os.environ.get("TLX_RW16", "0")))
# [RO3D] (c=2): with the row-owned combine at 16 rows, ex2 puts its word pairs straight from the MFMA
# accumulator's layout (L_EP2: a wave holds all 16 rows), each lane to its row's owner (per-lane peers), instead of
# re-laying them out through LDS (L_RO3: 2 barriers a put site, serial in the U >= 64 tail batch). The same words to
# the same addresses: exact. 8 rows unchanged.
_RO3D = int(os.environ.get("TLX_RO3D", "0"))


# [CZ2] (c=2): comb2 -> unpool combined rows as 4-byte zero-sentinel words (``cz``) instead of 8-byte tagged
# pairs (``cmb``), on the MXFP4 experts. The rank that owns a cz copy re-arms it itself in the launch that writes it,
# before any peer can: its xq tasks store the zeros before they raise xqf (every ex1 task polls every xqf flag, ex2
# needs ex1's h1, and a comb task puts cz only after it polled its rows' rz from every rank's ex2). TLX_CZ2=1: past 8
# rows; TLX_CZ2=2: past one row. Off: cmb as before.
_CZ2 = int(os.environ.get("TLX_CZ2", "0"))
CZ2_ON = _CZ2 != 0
CZ_ROW_WORDS = tl.constexpr(2048)  # a combined row's BF16 pairs (moe_pool.POOLED / 2), one word a pair


@triton.constexpr_function
def cz2(rows, ep=False):
    """[CZ2] comb2 -> unpool rows as zero-sentinel words (``cz``) at ``rows`` token rows (MXFP4 experts only)."""
    return (not ep) and ((_CZ2 == 1 and int(rows) > 8) or (_CZ2 == 2 and int(rows) > 1))


@triton.constexpr_function
def ro3d(rows):
    """[RO3D] ex2's direct row-owner put at ``rows`` rows (only with :func:`ro3` at 16 rows)."""
    return _RO3D == 1 and ro3(rows) and int(rows) == 16


@triton.constexpr_function
def ro3(rows):
    """[RO3] The row-owned combine at ``rows`` token rows (MXFP4 experts)."""
    # TLX_RO3=1: at 8 and 16 rows; TLX_RO3=8 or 16: at that row count only (the other keeps the column owner).
    return int(rows) in (8, 16) and (_RO3 == 1 or _RO3 == int(rows))


# [BCS] (layers 0 / 61): the BF16 experts column-split over the ranks instead of expert-parallel. Rank r holds
# inter rows 512 r .. (gate and up) and pooled output columns 512 r .. of every expert (``runner.bcs_expert_tiles``);
# ug runs the launch's union experts on the rank's 32 inter blocks and pushes the mid slices to every rank, dn runs
# the union experts' 32 owned output blocks over the whole K. Same gemv calls on the same tile bytes: exact.
BCS = int(os.environ.get("TLX_BCS", "0")) != 0
