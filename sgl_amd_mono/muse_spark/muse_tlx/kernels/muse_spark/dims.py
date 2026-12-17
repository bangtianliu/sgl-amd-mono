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


@triton.constexpr_function
def ro3(rows):
    """[RO3] The row-owned combine at ``rows`` token rows (MXFP4 experts)."""
    # TLX_RO3=1: at 8 and 16 rows; TLX_RO3=8 or 16: at that row count only (the other keeps the column owner).
    return int(rows) in (8, 16) and (_RO3 == 1 or _RO3 == int(rows))
