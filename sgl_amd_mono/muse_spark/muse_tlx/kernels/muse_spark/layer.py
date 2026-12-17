"""One Muse Spark decode layer (layers 0 .. 61) of one TP8 rank as one persistent launch.

The kernel runs the stages in plan order (``layer_plan``: the task split and placement), with the ``layer & 1``
peer-region parity, one region layout for sliding and full layers, and the code warm stage first. The launcher
compiles first (``warmup``) and passes the compiled binary's code range to the code warm stage.

With ``BF16_EXPERTS`` (layers 0 and 61) the experts are BF16: expert-parallel, or split by columns with TLX_BCS=1
(``moe_ep``). A launch can also run the fused next-layer QKV projection (``qnext``: ``proj_out``, ``next_qkvg``),
and a launch can read one (``proj_in``); the runner turns both on with SGLANG_AMD_MONO_MUSE_TLX_QNEXT=1 (default 0).
"""

from __future__ import annotations


import os

import torch
import triton
import triton.language as tl

from .. import code_warm, mailbox, schedule
from .._scheduling import sched_compile_options
from ..plan import Plan, Stage
from . import attention, attn_tail, moe_ep, moe_experts, moe_pool, moe_route, moe_tail, qkvg
from .dims import HIDDEN, WORLD

SLIDING_SPLITS = 16
FULL_SPLITS = 128
# A full layer's splits in a launch of two verify requests (16 rows): one attention round over the grid.
FULL_SPLITS_2REQ = 64
WINDOW = attention.WINDOW

# Each stage's first CTA: BASES for one row, CHAINED_BASES for more, NEXT_BASES for a launch that also runs qnext.
BASES = {
    "qkvg": 0,
    "gate": 0,
    "head": 158,
    "attn": 162,
    "merge": 240,
    "oproj": 0,
    "tail": 128,
    "router": 136,
    "topk": 152,
    "pool": 192,
    "slt": 152,
    "rearm": 16,
    "xq": 240,
    "ex1": 0,
    "exr": 192,
    "ex2": 0,
    "comb": 64,
    "unpool": 128,
    # one row: out's 16 tasks on comb's CTAs (64 ..), which are idle from comb2 on, not on unpool's (128 ..)
    "out": 64,
    # BF16 EP experts (layers 0 and 61, moe_ep): xb on xq's CTAs, ug and dn over the whole grid.
    "xb": 240,
    "ug": 0,
    "dn": 0,
}
# Past one row the head tasks (the launch's k and v to the KV cache) take the gate CTAs 0 ..: there they run after the
# gate and before oproj, off the attention CTAs, whose merge task would otherwise wait behind them.
# Up to 8 rows the comb tasks take CTAs 0 .. 63, so the 128 unpool tasks on CTAs 64 .. 191 follow ex2 tasks only
# (behind a comb task, an unpool poll would also wait for comb's cmb puts). Out's tasks (128 at 8 rows) take CTAs
# 192 .. 255, then comb's 0 .., never an unpool CTA: there an out task would first wait (vmcnt) for the unpool
# task's 8 system-scope puts.
# XQW: at 5 .. 8 rows xq's 32 tasks take CTAs 192 .. 223 (XQ_ROWS5_8), not 240 .. 15. From 240 they wrapped onto CTAs
# 0 .. 15, which also run the lone ex1 tile, ex2 lanes 0-1 and comb, and whose late ex2 end set comb's rz poll (stamps
# at 1x8, U = 38: CTAs 0-15 ex1 / ex2 end +1.1 / +1.0 over 16-63). CTAs 192 .. 223 are ex1-light below 46 distinct
# experts at 8 rows, and their router task (160 ..) ends before the pool, which xq waits on. Rows 2 .. 4 (16 tasks, no
# wrap) and qnext launches keep 240.
CHAINED_BASES = {**BASES, "head": 0, "tail": 64, "router": 160, "pool": 224, "merge": 128, "exr": 0, "comb": 0, "unpool": 64,
                 "rearm": 128, "out": 192}
XQ_ROWS5_8 = 192
NEXT_BASES = {**CHAINED_BASES, "qnext": 192, "out": 96, "exr": 128}
# WIDE: past 8 rows the attention tail takes CTAs 64 .. 191 (8 tasks a row),
# so the router and topk move to CTAs 192 .., the pool's two row groups to 208 .., xq to 160 .. and comb to 192 ...
WIDE = {"router": 192, "topk": 192, "pool": 208, "xq": 160, "xb": 160, "comb": 192}


# QN-B (as Gluon's WIDE_NEXT_EXR): past 8 rows a launch that ends with qnext spreads exr over every CTA in
# 4 parts. From CTA 128 in 2 parts (the 8-row qnext placement) exr shares CTAs 128 .. 255 with ex2's lanes 4 .. 7,
# whose ex2 then starts only after their own exr task. Out's tasks share CTAs with qnext's there: those CTAs issue
# their qnext weights before the out task (the kernel body).
QN_WIDE = os.environ.get("TLX_QN_WIDE", "1") == "1"
QN_WIDE_K = tl.constexpr(QN_WIDE)  # the kernel reads this copy (Triton globals must be constexpr)
# [MWG] TLX_MWG=1: MWT only when the launch's union holds more than MWG_MIN experts. Up to 64 every CTA's ex2 ends
# together and the warm lands on the rz / ss3 / comb1 hand-offs (U = 64: -0.33 hot, -1.61 after a 32 MB write with MWT
# off); past 64 the second ex2 batch on CTAs 0 .. 63 hides it and its next-front gain stays (U = 67: +1.1 hot with it).
# Warm loads only, so exact either way. The count is wave-uniform (every CTA builds the same union).
MWG_K = tl.constexpr(os.environ.get("TLX_MWG", "0") == "1")
MWG_MIN = tl.constexpr(64)
# [MWR] TLX_MWR=1: MWG plus a relocation. Up to MWG_MIN experts the warm moves off the unpool CTAs (where it
# pushed unpool / out by up to its own ~2.6 us) to the other 128 CTAs (2x8: 192 .. 255 and 0 .. 63), after their unpool
# and before out: they idle there (U = 64: comb1 end ~86 / 89 us, out ~94.5). Past MWG_MIN it stays where it is (hidden
# behind the second ex2 batch on CTAs 0 .. 63, which are then the late ones). Warm loads only, so exact either way.
MWR_K = tl.constexpr(os.environ.get("TLX_MWR", "0") == "1")
# [MWX] TLX_MWX=1 (with TLX_MWR=1): past 8 rows, MWR's placement at every union size. Now
# the second ex2 batch also runs on the unpool CTAs past MWG_MIN (sliding: LRB's receivers 64..95 and
# 160..191, and L5 ends last; full: every lane, and 64..95 ends last), so MWR's "hidden behind the second ex2 batch on
# CTAs 0 .. 63" no longer holds. At U = 76 the warm makes the latest unpool CTA ready only as the latest comb ends, and
# the out gate comes 2.1-2.5 us later after the latest comb than at U = 64 (stamps). Warm loads only, so exact.
_MWX = os.environ.get("TLX_MWX", "0") == "1"


@triton.constexpr_function
def mwx(rows, bf16_experts):
    """MWX in a launch of ``rows`` rows: MWR's relocation at every union size (past 8 rows, MXFP4 experts, MWR on)."""
    return _MWX and bool(MWR_K.value) and int(rows) > 8 and not bool(bf16_experts)
# [MW0] TLX_MW0=1: the step's first launch (layer 0, BF16 experts) also warms the next layer's q | k | v
# rows into the MALL, on the unpool CTAs after its dn task. Without it layer 1 is the one MXFP4 layer whose front reads
# its weights cold (after the draft and layer 0's BF16 experts). The BF16 path builds no union, so the warm is not
# gated by MWG / MWR there. Warm loads only, so exact either way.
MW0 = os.environ.get("TLX_MW0", "0") == "1"
# [XL] TLX_XL=1: a CTA that runs a qkvg task and then a gate task (CTAs 0 .. 127: both stages from base
# 0, so the two tasks have the same index and K half) loaded the same x rows into LDS twice (64 KiB at 8 rows, 128 KiB
# at 16). With XL the gate task follows the qkvg entry task at once and reuses its x in LDS
# (qkvg.qkvg_gate_entry). Same values, weights and GEMV: exact.
XL_K = tl.constexpr(os.environ.get("TLX_XL", "0") == "1")
WIDE_NEXT_EXR = (0, 4)
# KVW: past 8 rows a launch that reads a handed-on projection (qnext, not own) runs its head tasks at entry, on
# CTAs whose first task is not attention (a sliding layer: the idle CTAs 128 ..; a full layer: 64 .., ahead of their
# gate task), and they publish the launch's k and v as the cache holds them (attention.head_out); each request's last
# attn split polls them instead of loading and preparing its own copy (attention.kvw_words).
KVW = os.environ.get("TLX_KVW", "1") == "1"
# [CMV] TLX_CMV=1: at 3 .. 8 rows comb1 / comb2 sit on CTAs 0 .. 63, which are the lone ex2 lanes (the last
# to end ex2 on the SLR path); comb's first vector wait (its gain load) then drains those CTAs' own rz peer puts (vmcnt
# counts stores) before it polls rz. CMV moves comb to CTAs 192 .. (ex2 lanes 6 .. 7, ~1 us earlier; WIDE's comb base
# past 8 rows). The same tasks on other CTAs: exact.
CMV = os.environ.get("TLX_CMV", "0") == "1"
CMV_BASE = int(os.environ.get("TLX_CMV_BASE", "192"))  # CMV2: 128 (lanes 4 .. 5; lane 4 has ~0.8 us slack in full layers with LS2)
KVW_HEAD_BASE = {False: 128, True: 64}  # by full
# [OUTN] TLX_OUTN=1: past 8 rows with qnext, out's 128 tasks on comb's CTAs (192 .. 255, 0 .. 63), not 96 .. 223:
# there 96 of them follow an unpool task, and out's first poll (vmcnt) waits for that task's 8 system-scope ffz puts.
# The cost: out now precedes qnext on 128 of qnext's 160 CTAs.
OUTN = os.environ.get("TLX_OUTN", "0") == "1"
# [KTAB] TLX_KTAB=1: past 8 rows ten pointers read only in the tail (moe_ops 16 .. 23: pen_gain, w_post,
# post_gain, alpha2, beta2, in_gain, h_next, a_out; proj_out, w_next) took 20 SGPR spill slots on every _mid: LLVM
# loads the kernargs mid-kernel and holds them to the tail. With KTAB the host passes them once more in an int64 [10]
# table (``ktab``, owned by ``_KTAB_CACHE``: one tensor a distinct pointer tuple, built before graph capture, never
# freed or rewritten, so a captured graph replays the same table), and each use site loads its pointer there (one
# non-pure s_load_dwordx2 through the scalar cache). Same pointers: exact.
KTAB = os.environ.get("TLX_KTAB", "0") == "1"
# [BOU] (mailbox.bou_deltas): past 8 rows on sliding layers, the peers' bases loaded at each use, not held.
BOU_K = tl.constexpr(os.environ.get("TLX_BOU", "0") == "1")
KTAB_N = 10
_KTAB_CACHE: dict = {}


def ktab_on(rows: int, plain: bool) -> bool:
    """[KTAB] past 8 rows, not on a plain launch (own projection, no qnext; there, in the ISA, the freed slots went to
    the peers' deltas, read in the poll loops)."""
    return KTAB and rows > 8 and not plain


def ktab_table(moe_ops, proj_out, w_next):
    """[KTAB] The launch's int64 [10] pointer table (moe_ops 16 .. 23, proj_out, w_next), cached by the pointers."""
    ts = tuple(moe_ops[16:24]) + (proj_out, w_next)
    key = (ts[0].device, ) + tuple(t.data_ptr() for t in ts)
    tab = _KTAB_CACHE.get(key)
    if tab is None:
        if ts[0].is_cuda:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("KTAB: the pointer table must be built before graph capture")
            if any(p % 16 for p in key[1:]):
                raise ValueError("KTAB: pointers must be 16-byte aligned (the kernel asserts multiple_of 16)")
        tab = torch.tensor(key[1:], dtype=torch.int64, device=ts[0].device)
        _KTAB_CACHE[key] = tab
    return tab


@triton.constexpr_function
def _ktab_asm(i):
    return f"s_load_dwordx2 $0, $1, {8 * int(i)}\ns_waitcnt lgkmcnt(0)"


@triton.jit
def _kp(ktab, I: tl.constexpr, like):
    """[KTAB] pointer ``I`` of the table, typed as ``like`` (the kernel argument it stands for)."""
    v = tl.inline_asm_elementwise(_ktab_asm(I), "=s,s", [ktab.to(tl.int64)], dtype=tl.int64, is_pure=False, pack=1)
    return tl.multiple_of(v.to(like.dtype, bitcast=True), 16)


def _bases(rows: int, next_qkvg: bool, *names: str) -> dict[str, int]:
    table = NEXT_BASES if next_qkvg else BASES if rows == 1 else CHAINED_BASES
    if 5 <= rows <= 8 and not next_qkvg:
        table = {**table, "xq": XQ_ROWS5_8}
    if CMV and 3 <= rows <= 8:
        table = {**table, "comb": CMV_BASE}
    if rows > 8:
        table = {**table, **WIDE}
        if next_qkvg and OUTN:
            table = {**table, "out": 192}
        if next_qkvg and QN_WIDE:
            table = {**table, "exr": WIDE_NEXT_EXR[0]}
    return {name: table[name] for name in names}


# red's re-arm (moe_route.rearm_stage) runs on CTAs that are idle from merge (or oproj) to the experts, up to 8 rows:
# on topk's CTAs it would delay the slot table, which shares topk's first CTA and waits for the re-arm's stores.
# Past 8 rows the WIDE topk leaves the slot table's CTA, and topk re-arms (no idle CTAs).
def _route_bases(rows: int, next_qkvg: bool) -> dict[str, int]:
    return _bases(rows, next_qkvg, "router", "topk", *(("rearm", ) if rows <= 8 else ()))


MAX_ROWS = 16  # past 8 rows: the slot table of 128 picks, ex2 in two batches, the WIDE placement
assert int(attention.PART_ROWS) == MAX_ROWS and int(attention.PART_SPLITS) >= FULL_SPLITS
assert MAX_ROWS <= int(attn_tail.RED_ROWS), "attn_tail's red holds every row of a launch"


def served_multi_req(full: bool, rows: int, chain: int) -> bool:
    """The per-kind mode of a launch of one-token requests (``chain`` 1, ``rows`` > 1): a full
    layer shares its attn tasks out over the rows by their keys (``multi_req``: 128 tasks a KV head in all, where
    the request loop runs 128 a request, 8 rounds at 8 rows); a sliding layer keeps the request loop (16 tasks a
    request fit the grid: attention, K / V and expert ids bit-exact per request with the single-request launch; route
    weights within 3 FP32 ULP, the router reducing 1 row and more rows in different orders)."""
    return full and chain == 1 and rows > 1


def attn_splits(full: bool, rows: int, multi_req: bool) -> int:
    """The kernel's ``SPLITS``: attn tasks a KV head and request, or with ``multi_req`` a KV head in all
    (``attention.multi_splits``: 128 on a full layer, ``16 rows`` up to 128 on a sliding one). A full layer's
    launch of two verify requests (past 8 rows) takes ``FULL_SPLITS_2REQ``, so its attn tasks fit one round."""
    if multi_req:
        return attention.multi_splits(rows, 0 if full else WINDOW)
    if not full:
        return SLIDING_SPLITS
    return FULL_SPLITS_2REQ if rows > 8 else FULL_SPLITS


KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
CODE_TASKS = 64
# The code warm stage runs on CTAs 192 .. 255, which at that time only wait for qkvg's rows (sliding: merge and two
# attn tasks; full: attn), so it does not delay qkvg and the gate on CTAs 0 .. 63.
CODE_BASE = 192
# [L2] LS8 (TLX_LS8=p/q): a sliding 1x8 launch that projects its own q | k | v runs the code warm as 56 tasks on
# CTAs 200 .. 255 (7 a XCD), off attn CTAs 192 .. 193 (193 holds KV head 1's last split).
LS8_L2 = os.environ.get("TLX_LS8", "0") in ("p", "q", "r", "o")
# [L4] TLX_LS8=q: in that launch the launch's tokens are their own part (attention.own8_stage), 2 tasks on CTAs 160 ..
# 161 (idle at entry), and merge weighs SPLITS + 1 parts in 32 slots (reorder class: check_layer cos).
LS8_L4 = os.environ.get("TLX_LS8", "0") in ("q", "r", "o")
# [OWN17] TLX_LS8=o: L4 on every chain-8 sliding launch of 8 or 16 rows, own or handed-on projection, so a request's
# attention is the same alone (8 rows) and batched (16 rows). Own8's tasks (2 a request) take CTAs idle at entry: at 8
# rows 160 .. 161; at 16 rows 226 .. 229 (past attn's 64 tasks on 162 .. 225; own: behind the code warm, whose CTAs
# wait for qkvg's rows anyway; qnext: nothing before them; merge's 128 .. 255 follow).
OWN17 = os.environ.get("TLX_LS8", "0") == "o"
OWN8_BASE = {8: 160, 16: 226}
# QN-C: in a launch that reads a handed-on projection (no qkvg stage) the attention tasks start at entry,
# and code on CTAs 192 .. would run ahead of the sliding attention tasks on CTAs 192 .. 193. There the code stage runs
# on CTAs 0 .. 63 (as Gluon's), ahead of their gate task, which merge waits for only after attention.
QN_CODE0 = os.environ.get("TLX_QN_CODE0", "1") == "1"
# [CWG] (c=2 attention phase): past 8 rows in a launch that reads a handed-on projection, the code
# warm on CTAs 0 .. 63 ran ahead of their gate task (MI355X, U = 64: gate end 8.85 us on CTAs 0 .. 63 against 7.21
# on CTAs 64 .. 127), and the sliding merge waits for the gate (attention tasks end at 6.7). TLX_CWG=1: the code warm
# runs after the CTA's gate task (same CTAs, same tasks). TLX_CWG=2: a sliding launch (KVW) runs it as 32 tasks on the
# head CTAs 128 .. 159 after their head task (idle until merge); a full launch as before (its merge waits for the last
# attention split, 10.6 us, not the gate, 8.8). Warm loads only: exact.
CWG = int(os.environ.get("TLX_CWG", "0"))
CWG_K = tl.constexpr(CWG)
CWG_HEAD_BASE = 128
CWG_HEAD_BASE_K = tl.constexpr(CWG_HEAD_BASE)
CWG_HEAD_TASKS = 32
# The full layer's gate runs on CTAs 160 .. 31 (wrapping), off most of the CTAs that run qkvg: an attention task
# waits for its CTA's earlier qkvg and gate tasks. Not with qnext: without qkvg the attention inputs are ready at
# once, and every CTA holds an attention task.
GATE_BASE_FULL = 160

# AOG (attention.aog_stage): a full verify layer's attention on the last CTAs, AOG_SPLITS splits a task. Every CTA
# still streams weights from entry (the stream is HBM-bound): qkvg on 0 .. 159 as before. With 64 attention CTAs
# (192 .. 255) the gate is three stages, one task on each attention CTA (its q wait; the task's KV copies go out
# first) and two on each of CTAs 160 .. 191; with 128 (128 .. 255) the gate is one task on each of CTAs 0 .. 127, off
# the attention CTAs. Only the front's bases differ: the tail's are untouched.
AOG_GATE2_BASE = 160
# OP: past 8 rows, merge's tasks of each half of the rows (8 rows x MERGE_TASKS) on CTAs 128 .. 255.
MERGE_HALF = 128
# [MG2] (stamps: merge ends 4.5 us (sliding) / 6.1 us (full) after its last input at U = 64, as two
# sequential halves on CTAs 128 .. 255). TLX_MG2=1: in a launch that reads a handed-on projection, merge2 (rows 8 .. 15)
# on CTAs 0 .. 127, after their gate task, in parallel with merge on 128 .. 255. The cost OP avoided: oproj's w_o
# stream on CTAs 0 .. 127 starts after their merge2 task. The same tasks on other CTAs: exact.
MG2 = os.environ.get("TLX_MG2", "0") == "1"
# [MGP] TLX_MGP=1: past 8 rows merge runs as one stage "mergep" of 8 tasks a row (a pair of q
# heads of one KV head a task, attention.merge_pair_stage) on CTAs 128 .., one round, instead of merge / merge2 (OP) or
# one wrapping stage. Verify launches only (chain 8: the served c=2 2x8; in the ISA, chain-1 16-row full launches,
# 128 splits a KV head, spill 10-20 VGPRs with both heads' parts in one spin). With own8 (sliding 2x8) the pair task
# takes the own8 part slot as merge_stage does (32 slots, SPLITS + 1 parts).
# Same math per head: exact. Rows <= 8: untouched.
# [MGP-F] TLX_MGP=2: full layers only. Sliding 2x8 keeps merge + merge2 + own8 (its oproj is w_o-bound).
MGP = os.environ.get("TLX_MGP", "0")


# QN-A: AOG on the launches that read or hand on a projection too (qnext). Without it a qnext consumer's
# full layer runs plain attention on every CTA, CTAs 0 .. 127 behind their 128 KiB gate task: merge ends 3.1 us later
# than an own-qkvg AOG launch (1x8, stamps).
QN_AOG = os.environ.get("TLX_QN_AOG", "1") == "1"

# [OW8] TLX_OW8=1: past 8 rows without qnext, out runs 8 tasks a row (1024 columns each: 128 tasks from 192, the
# comb CTAs 192 .. 255, 0 .. 63) instead of 16, so no out task follows an unpool task (there out's first
# ffz poll waits, vmcnt, for that CTA's own ffz put acks). Not on the F2' launch (its final-norm sum spans the row's
# out tasks). Same columns, same sums words: bit-exact. TLX_OW8=s: sliding layers only (ISA: on the full rows-16
# chain-8 launch OW8 moves the SGPR allocation, 4 more spills, s43 -> s47, reloaded in ex2's RO3D puts).
OW8 = os.environ.get("TLX_OW8", "0") in ("1", "s")
OW8_FULL = os.environ.get("TLX_OW8", "0") == "1"


def aog(full: bool, rows: int, chain: int, own_qkvg: bool, next_qkvg: bool, multi_req: bool, kv_page: int = 16) -> int:
    """Splits an attn task (``attention.AOG_SPLITS``) for an AOG launch (a full layer of verify requests of 8 tokens
    computing its own projection, on SGLang's FP8 serving cache: ``kv_page`` 16), else 1. (A BF16 cache's ring
    slots are twice the bytes, past the LDS.)"""
    if full and chain == 8 and (QN_AOG or (own_qkvg and not next_qkvg)) and not multi_req and kv_page == 16:
        return int(attention.AOG_SPLITS)
    return 1


def _expert_stages(rows: int) -> tuple[str, ...]:
    """The expert stages: exr between ex1 and ex2 where ex1 splits K (``moe_experts.ksplit``)."""
    return ("slt", "xq", "ex1", "exr", "ex2") if moe_experts.ksplit(rows) else ("slt", "xq", "ex1", "ex2")


def _exr_parts(rows: int, next_qkvg: bool) -> int:
    """The exr tasks' parts, where ex1 splits K (``moe_experts.ksplit``): one at one row, two with qnext, else
    ``EXR_PARTS``."""
    if rows == 1:
        return 1
    if next_qkvg:
        return WIDE_NEXT_EXR[1] if (rows > 8 and QN_WIDE) else 2
    return int(moe_experts.EXR_PARTS)


def layer_plan(full: bool, rows: int, chain: int, own_qkvg: bool, next_qkvg: bool, bf16_experts: bool,
               multi_req: bool = False, kv_page: int = 16, warm_next: bool = False, _tail: bool = True,
               last: bool = False) -> Plan:
    """The plan of one layer's launch: ``rows`` rows of requests of ``chain`` tokens. ``own_qkvg``: the launch
    computes its own projection (else it reads one, ``proj_in``); ``next_qkvg``: it also runs the next layer's
    (qnext). ``multi_req`` (``chain`` 1): the rows are one-token requests whose attn tasks are shared out over the
    rows by their keys (``attention.stages(..., multi_req=True)``, :func:`attn_splits`). ``warm_next``: the launch
    has a next kernel layer, whose q | k | v rows it warms into the MALL (MWT). ``last``: the F2' launch (its out
    keeps 16 tasks a row, see OW8)."""
    if not 1 <= rows <= MAX_ROWS or rows % chain:
        raise ValueError(f"a launch serves 1 to {MAX_ROWS} rows of requests of {chain}, got {rows}")
    if next_qkvg and rows == 1:
        raise ValueError("qnext needs more than one row")
    splits = attn_splits(full, rows, multi_req)
    # One region layout for both kinds of layer: attention's regions sized for the full layer's splits.
    kvw = KVW and next_qkvg and not own_qkvg and rows > 8
    regions = (qkvg.REGIONS + attention.regions(FULL_SPLITS) + (attention.kvw_regions() if kvw else ()) +
               attn_tail.regions(rows) + moe_route.regions() +
               moe_pool.regions() + (moe_ep.regions(rows) if bf16_experts else moe_experts.regions(rows)) +
               moe_tail.regions())
    nq = next_qkvg
    ag = aog(full, rows, chain, own_qkvg, next_qkvg, multi_req, kv_page)
    qg = _bases(rows, nq, "qkvg", "gate")
    if full and not nq:
        qg["gate"] = GATE_BASE_FULL
    abases = _bases(rows, nq, "head", "attn", "merge")
    if kvw:
        abases["head"] = KVW_HEAD_BASE[full]
    if ag > 1:
        attn_ctas = rows // chain * int(attention.KV_HEADS) * splits // ag
        abases["attn"] = 256 - attn_ctas
        gate_tasks = qkvg.stages(qg, own_qkvg)[-1].tasks
        if attn_ctas == 64:
            g2 = (gate_tasks - attn_ctas) // 2
            assert g2 * 2 + attn_ctas == gate_tasks, (attn_ctas, gate_tasks)
            gate = (Stage("gate", attn_ctas, 256 - attn_ctas, writes=("gate", )),
                    Stage("gate2", g2, AOG_GATE2_BASE, writes=("gate", )),
                    Stage("gate3", g2, AOG_GATE2_BASE, writes=("gate", )))
        else:
            assert attn_ctas == 128 and gate_tasks == 128, (attn_ctas, gate_tasks)
            gate = (Stage("gate", gate_tasks, 0, writes=("gate", )), )
        front = qkvg.stages(qg, own_qkvg)[:-1] + gate
    else:
        front = qkvg.stages(qg, own_qkvg)
    # MWT (8 or 16 rows of verify requests on the FP8 serving cache, MXFP4 experts, with a next kernel layer): on the
    # unpool CTAs (64 .. 191), after their ex2 task and before their unpool task, which waits for comb2's rows (at
    # least the comb1 hop, 6-7 us after the last ex2): their 160 KiB of touches fit that wait.
    mwt = rows in (8, 16) and chain == 8 and own_qkvg and not nq and kv_page == 16 and (MW0 or not bf16_experts) and warm_next
    mw = qkvg.mw_stages(_bases(rows, nq, "unpool")["unpool"]) if mwt else ()
    attn = attention.stages(abases, splits, rows, chain, own_qkvg, multi_req, ag, kvw)
    if rows > 8 and attn[-1].tasks == 2 * MERGE_HALF:
        # OP: at 16 rows merge's 256 tasks would wrap onto CTAs 0 .. 127, so every CTA would hold a merge task and
        # oproj (CTAs 0 .. 127) could only start its 128 KB w_o stream after that CTA's merge. Instead merge runs as
        # two stages of 128 on CTAs 128 .. 255 (rows 0-7, then rows 8-15), and CTAs 0 .. 127 reach oproj from their
        # gate / head tasks: w_o streams while they wait for z, as at 8 rows.
        # (9-15 rows keep one merge stage: fewer than 128 tasks wrap onto CTAs 0 .. 127.)
        m = attn[-1]
        assert m.name == "merge" and m.base == MERGE_HALF, m
        attn = attn[:-1] + (Stage("merge", MERGE_HALF, m.base, reads=m.reads, writes=m.writes),
                            Stage("merge2", MERGE_HALF, 0 if (MG2 and not own_qkvg) else m.base, reads=m.reads,
                                  writes=m.writes))
    l2 = LS8_L2 and not full and rows == 8 and chain == 8 and own_qkvg and not nq and not multi_req
    o17 = OWN17 and not full and rows in OWN8_BASE and chain == 8 and not multi_req and ag == 1
    if (l2 and LS8_L4) or o17:
        # Right after attn (before merge, or merge and merge2 at 16 rows).
        ai = [s.name for s in attn].index("attn") + 1
        a_reads = [s for s in attn if s.name == "attn"][0].reads
        attn = attn[:ai] + (Stage("own8", rows // chain * int(attention.KV_HEADS), OWN8_BASE[rows], reads=a_reads,
                                  writes=("part", "lse")), ) + attn[ai:]
    if MGP in ("1", "2") and rows > 8 and chain == 8 and (full or MGP == "1"):
        mi = [x.name for x in attn].index("merge")
        m = attn[mi]
        assert m.base == MERGE_HALF and all(x.name in ("merge", "merge2") for x in attn[mi:]), attn
        attn = attn[:mi] + (Stage("mergep", int(attention.MGP_PER_ROW) * rows, MERGE_HALF, reads=m.reads,
                                  writes=m.writes), )
    code = (Stage("code", 56, 200) if l2 else
            Stage("code", CODE_TASKS, 0 if (QN_CODE0 and not own_qkvg) else CODE_BASE))
    if CWG == 2 and kvw and not full and abases["head"] == CWG_HEAD_BASE:
        code = Stage("code", CWG_HEAD_TASKS, CWG_HEAD_BASE)  # [CWG] on the head CTAs, after their head task
    stages = ((code, ) + front + attn + moe_route.pre_stages(rows) +
              attn_tail.stages(_bases(rows, nq, "oproj", "tail"), rows) +
              moe_route.stages(_route_bases(rows, nq), rows) +
              moe_pool.stages(_bases(rows, nq, "pool"), rows) + moe_pool.warm_stages(_bases(rows, nq, "pool"), rows) +
              (moe_ep.stages(_bases(rows, nq, "slt", "xb", "ug", "dn"), rows) if bf16_experts else
               moe_experts.stages(_bases(rows, nq, *_expert_stages(rows)), rows, _exr_parts(rows, next_qkvg),
                                  bf16_experts)) + mw +
              moe_tail.stages(_bases(rows, nq, "comb", "unpool", "out"), rows,
                              8 if (next_qkvg and not (qkvg.QST == 2 and rows <= 8))
                              or (OW8 and rows > 8 and not nq and not last and (OW8_FULL or not full))
                              else 16, next_qkvg,
                              bf16_experts) +
              (qkvg.next_stages(_bases(rows, nq, "qnext")) if next_qkvg else ()))
    peers = (attention.PEERS + attn_tail.peers(rows) + moe_route.PEERS + moe_pool.PEERS + moe_experts.PEERS +
             moe_tail.PEERS + (moe_ep.PEERS if bf16_experts else ()))
    return Plan(grid=256, stages=stages, regions=regions, rows=rows, chain=chain, world=int(WORLD), peers=peers,
                fixed=attention.FIXED + attn_tail.FIXED + moe_experts.FIXED + moe_tail.FIXED +
                (() if _tail else moe_tail.TAIL),  # the bound's build: the tail as fixed (over by its pairs)
                tail=moe_tail.TAIL if _tail else (), tail_at=_tail_at() if moe_tail.TAIL and _tail else 0)


_TAIL_AT = []


def _tail_at() -> int:
    """[CZ2] Pair offset of the tail regions (``Plan.tail``): past the end of every plan :func:`layer_plan` builds
    without them (the regions depend on the rows, the experts and the qnext / KVW choice only), aligned."""
    if not _TAIL_AT:
        end = 0
        for rows in range(1, MAX_ROWS + 1):
            for bf16 in (False, True):
                for own, nxt in ((True, False), (True, True), (False, True), (False, False)):
                    for full in (False, True):
                        try:
                            p = layer_plan(full, rows, 1, own, nxt, bf16, _tail=False)
                        except ValueError:
                            continue
                        end = max(end, p.fixed_pairs + p.rows * p.row_pairs)
        align = 4096  # pairs: 32 KiB, past any region alignment
        _TAIL_AT.append(-(-end // align) * align)
    return _TAIL_AT[0]


@triton.jit(do_not_specialize=["layer", "code_offset", "code_quads"])
def tlx_muse_spark_layer_gfx950(scratch, step, layer, bases, attn_ops, moe_ops, tap, tap_col, tap_row, code_offset,
                                code_quads, proj_in, proj_out, w_next, PLAN: tl.constexpr, RANK: tl.constexpr,
                                SPLITS: tl.constexpr, WIN: tl.constexpr, ROPE: tl.constexpr, TAP: tl.constexpr,
                                WHOLE_ROWS: tl.constexpr, BF16_EXPERTS: tl.constexpr,
                                KV_PAGE: tl.constexpr = attention.PAGE, MULTI: tl.constexpr = False,
                                AG: tl.constexpr = 1, ktab=None):
    """One decode step of one layer on rank ``RANK``: every stage of ``PLAN`` in plan order."""
    (w_qkvg, a_in, seq_len, slot, page_table, table_stride, k_cache, v_cache, cos_sin, w_o, h_in, alpha1, beta1,
     pre_gain) = attn_ops
    # [TLF] whole residual rows and all 8192 columns of alpha1, beta1, pre_gain (pack.py); the owned-column readers
    # (router, tail1) take views at the rank's columns, tail2's formation the whole ones.
    h_w = h_in
    alpha1_w = alpha1
    beta1_w = beta1
    gain_w = pre_gain
    if attn_tail.tlf_on(schedule.rows(PLAN)):
        h_in = h_in + RANK * attn_tail.OWNED
        alpha1 = alpha1 + RANK * attn_tail.OWNED
        beta1 = beta1 + RANK * attn_tail.OWNED
        pre_gain = pre_gain + RANK * attn_tail.OWNED
    # AOG: the attn task's first KV steps go out at entry, ahead of the CTA's gate task and the q poll, where the ring
    # fits beside the qkvg and gate stages' LDS (up to 8 rows: their x rows take 64 KB); past 8 rows (128 KB) they go
    # out after the gate task.
    AOG_EARLY: tl.constexpr = AG > 1 and schedule.rows(PLAN) <= 8
    # [BOU] not on a plain launch (own projection, no qnext): there it moved spills into the peer polls (ISA)
    BOU_L: tl.constexpr = BOU_K and schedule.rows(PLAN) > 8 and WIN > 0 and not (
        schedule.has_stage(PLAN, "qkvg") and not schedule.has_stage(PLAN, "qnext"))
    KT: tl.constexpr = ktab is not None
    # WE: on a qkvg CTA the task runs first, and its weight loads go out before the peers' bases and the launch tag
    # are loaded (scalar loads: their wait, lgkmcnt(0), would hold back the stream; qkvg.qkvg_stage_entry). Every
    # other CTA loads them at entry, as before. Both arms yield them, so each is loaded once, before any store (the
    # loads stay scalar). No qkvg CTA holds a code task; a qkvg CTA that holds an AOG-early attn task (1x8 full: CTAs
    # 128 .. 159) keeps the old order (its KV steps first, then qkvg after the setup, below).
    OWN: tl.constexpr = schedule.has_stage(PLAN, "qkvg")
    if OWN:
        task, active = schedule.stage_task(PLAN, "qkvg")
        if AOG_EARLY:
            a_task, a_active = schedule.stage_task(PLAN, "attn")
            we = active and not a_active
        else:
            we = active
        # [XL] only where the gate is one stage from the qkvg stage's base (same task index, same K half)
        XL: tl.constexpr = XL_K and schedule.has_stage(PLAN, "gate") and not schedule.has_stage(PLAN, "gate2") and (
            schedule._stage_base(PLAN, "gate") == schedule._stage_base(PLAN, "qkvg"))
        if XL:
            xl_done = tl.program_id(0) < 0
        if we:
            if XL:
                g_task, g_active = schedule.stage_task(PLAN, "gate")
                if BOU_L:
                    deltas, tag = qkvg.qkvg_gate_entry(scratch, step, layer, bases, w_qkvg, a_in, HIDDEN, PLAN, RANK,
                                                       WORLD, task, g_task, g_active, True)
                else:
                    deltas, tag = qkvg.qkvg_gate_entry(scratch, step, layer, bases, w_qkvg, a_in, HIDDEN, PLAN, RANK, WORLD,
                                                       task, g_task, g_active)
                xl_done = g_active
            else:
                if BOU_L:
                    deltas, tag = qkvg.qkvg_stage_entry(scratch, step, layer, bases, w_qkvg, a_in, HIDDEN, PLAN, RANK,
                                                        WORLD, task, True)
                else:
                    deltas, tag = qkvg.qkvg_stage_entry(scratch, step, layer, bases, w_qkvg, a_in, HIDDEN, PLAN, RANK,
                                                        WORLD, task)
        else:
            if BOU_L:
                deltas = bases
            else:
                deltas = mailbox.load_peers(bases, RANK, layer & 1, WORLD).deltas
            tag = mailbox.launch_tag(step, layer)
        if BOU_L:
            peers = mailbox.Peers(deltas, RANK, layer & 1, WORLD)
        else:
            peers = mailbox.Peers(deltas, RANK, layer & 1)
    else:
        if BOU_L:
            peers = mailbox.load_peers(bases, RANK, layer & 1, WORLD, True)
        else:
            peers = mailbox.load_peers(bases, RANK, layer & 1, WORLD)
        tag = mailbox.launch_tag(step, layer)
    mb = mailbox.Mailbox(scratch, tag, PLAN, peers)
    # [CWG] past 8 rows without own qkvg: the code warm after the CTA's head task (on the head CTAs) or gate task.
    CW_HEAD: tl.constexpr = CWG_K == 2 and not OWN and schedule.rows(PLAN) > 8 and (
        schedule._stage_base(PLAN, "code") == CWG_HEAD_BASE_K)
    CW_LATE: tl.constexpr = (CWG_K == 1 and not OWN and schedule.rows(PLAN) > 8) or CW_HEAD
    if not CW_LATE:
        task, active = schedule.stage_task(PLAN, "code")
        if active:
            code_warm.code_warm_stage(task, schedule.stage_tasks(PLAN, "code"), scratch, code_offset, code_quads)
    # KVW: the head tasks at entry (their input, the handed-on projection, is there at entry; layer_plan).
    KVW_K: tl.constexpr = schedule.has_region(PLAN, "kvw")
    OWN8: tl.constexpr = schedule.has_stage(PLAN, "own8")  # [L4]
    if KVW_K:
        task, active = schedule.stage_task(PLAN, "head")
        if active:
            attention.head_stage(mb, task, seq_len, slot, k_cache, v_cache, cos_sin, proj_in, ROPE, OWN,
                                 KV_PAGE, KVW=True)
    if CW_HEAD:
        task, active = schedule.stage_task(PLAN, "code")
        if active:
            code_warm.code_warm_stage(task, schedule.stage_tasks(PLAN, "code"), scratch, code_offset, code_quads)
    (router_w, router_bias, w_pool, w13, w13s, s13_we, s13_se, s13_lin, s13_nb, w2, w2s, s2_we, s2_se, s2_lin, s2_nb,
     pre_exp_gain, pen_gain, w_post, post_gain, alpha2, beta2, in_gain, h_next, a_out) = moe_ops

    if AOG_EARLY:
        k_ring, v_ring = attention.aog_ring(k_cache)
        task, active = schedule.stage_task(PLAN, "attn")
        if active:
            attention.aog_prologue(mb, task, seq_len, page_table, table_stride, k_cache, v_cache, k_ring, v_ring,
                                   SPLITS, KV_PAGE)
        if OWN:
            # WE's exception: the qkvg task of a CTA that also holds an AOG-early attn task, here as before WE.
            q_task, q_active = schedule.stage_task(PLAN, "qkvg")
            if q_active and active:
                qkvg.qkvg_stage(mb, q_task, w_qkvg, a_in, HIDDEN)
    XLS: tl.constexpr = OWN and XL_K and schedule.has_stage(PLAN, "gate") and not schedule.has_stage(PLAN, "gate2") and (
        schedule._stage_base(PLAN, "gate") == schedule._stage_base(PLAN, "qkvg"))
    if XLS:
        task, active = schedule.stage_task(PLAN, "gate")
        if active & (xl_done == 0):
            qkvg.gate_stage(mb, task, w_qkvg, a_in, HIDDEN)
    else:
        task, active = schedule.stage_task(PLAN, "gate")
        if active:
            qkvg.gate_stage(mb, task, w_qkvg, a_in, HIDDEN)
    if schedule.has_stage(PLAN, "gate2"):
        GT1: tl.constexpr = schedule.stage_tasks(PLAN, "gate")
        GT2: tl.constexpr = schedule.stage_tasks(PLAN, "gate2")
        task, active = schedule.stage_task(PLAN, "gate2")
        if active:
            qkvg.gate_stage(mb, GT1 + task, w_qkvg, a_in, HIDDEN)
        task, active = schedule.stage_task(PLAN, "gate3")
        if active:
            qkvg.gate_stage(mb, GT1 + GT2 + task, w_qkvg, a_in, HIDDEN)
    if CW_LATE and not CW_HEAD:
        task, active = schedule.stage_task(PLAN, "code")
        if active:
            code_warm.code_warm_stage(task, schedule.stage_tasks(PLAN, "code"), scratch, code_offset, code_quads)
    G: tl.constexpr = schedule.grid(PLAN)
    if AG > 1:
        if not AOG_EARLY and not OWN:
            # [ATL] qnext: the prologue also issues the handed-on projection's words, ahead of its copies.
            k_ring, v_ring = attention.aog_ring(k_cache)
            task, active = schedule.stage_task(PLAN, "attn")
            if active:
                words = attention.aog_prologue(mb, task, seq_len, page_table, table_stride, k_cache, v_cache, k_ring,
                                               v_ring, SPLITS, KV_PAGE, proj=proj_in, KVW=KVW_K)
                attention.aog_stage(mb, task, seq_len, page_table, table_stride, k_cache, v_cache, k_ring, v_ring,
                                    SPLITS, KV_PAGE, proj=proj_in, OWN=OWN, words=words, KVW=KVW_K)
        else:
            if not AOG_EARLY:
                k_ring, v_ring = attention.aog_ring(k_cache)
                task, active = schedule.stage_task(PLAN, "attn")
                if active:
                    attention.aog_prologue(mb, task, seq_len, page_table, table_stride, k_cache, v_cache, k_ring,
                                           v_ring, SPLITS, KV_PAGE)
            task, active = schedule.stage_task(PLAN, "attn")
            if active:
                attention.aog_stage(mb, task, seq_len, page_table, table_stride, k_cache, v_cache, k_ring, v_ring,
                                    SPLITS, KV_PAGE, proj=proj_in, OWN=OWN)
    else:
        attn_task, attn_rounds = schedule.stage_rounds(PLAN, "attn")
        for i in range(attn_rounds):
            attention.attn_stage(mb, attn_task + i * G, seq_len, page_table, table_stride, k_cache, v_cache, cos_sin,
                                 proj_in, ROPE, OWN, SPLITS, WIN, KV_PAGE, MULTI, KVW_K, OWN8)
    if OWN8:
        task, active = schedule.stage_task(PLAN, "own8")
        if active:
            attention.own8_stage(mb, task, seq_len, cos_sin, k_cache, ROPE, KV_PAGE, SPLITS, proj_in, OWN, KVW_K)
    # The head tasks (the launch's k and v to the KV cache) run after the CTA's attention tasks: nothing in the launch
    # reads them (attention takes cached keys before the launch's first position, and the launch's own k and v from
    # the projection), and on a CTA that also holds an attention task a head task would hold it back until qkvg ends.
    if not KVW_K:
        task, active = schedule.stage_task(PLAN, "head")
        if active:
            attention.head_stage(mb, task, seq_len, slot, k_cache, v_cache, cos_sin, proj_in, ROPE, OWN, KV_PAGE)
    if schedule.has_stage(PLAN, "merge"):
        task, active = schedule.stage_task(PLAN, "merge")
        if active:
            if OWN8:
                attention.merge_stage(mb, task, 32, seq_len, WIN, MULTI, SPLITS + 1)
            else:
                attention.merge_stage(mb, task, SPLITS, seq_len, WIN, MULTI)
    if schedule.has_stage(PLAN, "mergep"):  # [MGP]
        task, active = schedule.stage_task(PLAN, "mergep")
        if active:
            if OWN8:
                attention.merge_pair_stage(mb, task, 32, seq_len, WIN, MULTI, SPLITS + 1)
            else:
                attention.merge_pair_stage(mb, task, SPLITS, seq_len, WIN, MULTI)
    if schedule.has_stage(PLAN, "merge2"):
        task, active = schedule.stage_task(PLAN, "merge2")
        if active:
            if OWN8:
                attention.merge_stage(mb, schedule.stage_tasks(PLAN, "merge") + task, 32, seq_len, WIN, MULTI,
                                      SPLITS + 1)
            else:
                attention.merge_stage(mb, schedule.stage_tasks(PLAN, "merge") + task, SPLITS, seq_len, WIN, MULTI)
    if schedule.has_stage(PLAN, "routerpre"):
        # RE: the wrapped router tasks' weights and lg2 term, while these CTAs wait for z (oproj's input).
        task, active = schedule.stage_task(PLAN, "routerpre")
        if active:
            moe_route.router_stage(mb, task, router_w, pre_gain, h_in, alpha1, beta1, RANK, 1)
    task, active = schedule.stage_task(PLAN, "oproj")
    if active:
        attn_tail.oproj_stage(mb, task, w_o, RANK)
    task, active = schedule.stage_task(PLAN, "tail1")
    if active:
        # [KTAB] each table pointer is loaded in the branch that uses it, and passed on under its own name (a
        # reassigned argument would merge with the kernarg after the branch and keep it live).
        if KT:
            ah_lo, ah_hi = attn_tail.tail_stages(mb, task, h_in, alpha1, beta1, pre_gain, _kp(ktab, 3, alpha2), RANK,
                                                   h_w, alpha1_w, beta1_w, gain_w)
        else:
            ah_lo, ah_hi = attn_tail.tail_stages(mb, task, h_in, alpha1, beta1, pre_gain, alpha2, RANK, h_w,
                                                   alpha1_w, beta1_w, gain_w)
        # [TR1a] out's alpha2 h' words into every rank's ffz now, fire-and-forget (the CTA's next wait is ex1's slot
        # table), not in unpool's boundary put.
        moe_tail.ah_put(mb, task, ah_lo, ah_hi, RANK)
    if schedule.has_stage(PLAN, "pw"):
        # PW (past 8 rows): the pool's weight blocks into the MALL / L2 from CTAs idle from here to ex1.
        task, active = schedule.stage_task(PLAN, "pw")
        if active:
            moe_pool.warm_stage(task, w_pool, scratch, layer < 0)
    task, active = schedule.stage_task(PLAN, "router")
    if active:
        moe_route.router_stage(mb, task, router_w, pre_gain, h_in, alpha1, beta1, RANK)
    if schedule.has_stage(PLAN, "routerpost"):
        task, active = schedule.stage_task(PLAN, "routerpost")
        if active:
            moe_route.router_stage(mb, task, router_w, pre_gain, h_in, alpha1, beta1, RANK, 2)
    task, active = schedule.stage_task(PLAN, "topk")
    if active:
        moe_route.topk_stage(mb, task, router_bias, BF16_EXPERTS)
    task, active = schedule.stage_task(PLAN, "pool")
    if active:
        moe_pool.pool_stage(mb, task, w_pool, RANK)
    if schedule.has_stage(PLAN, "slt"):
        task, active = schedule.stage_task(PLAN, "slt")
        if active:
            moe_experts.slot_table_stage(mb)
    if BF16_EXPERTS:
        task, active = schedule.stage_task(PLAN, "xb")
        if active:
            moe_ep.xb_stage(mb, task, pre_exp_gain)
    else:
        task, active = schedule.stage_task(PLAN, "xq")
        if active:
            moe_experts.xq_stage(mb, task, pre_exp_gain)
    # red's re-arm, on CTAs that run none of the stages since topk (its code here keeps the stamps of those stages).
    if schedule.has_stage(PLAN, "rearm"):
        task, active = schedule.stage_task(PLAN, "rearm")
        if active:
            moe_route.rearm_stage(mb, task)
    if BF16_EXPERTS:
        task, active = schedule.stage_task(PLAN, "ug")
        if active:
            moe_ep.ug_any(mb, task, w13, RANK)
        task, active = schedule.stage_task(PLAN, "dn")
        if active:
            moe_ep.dn_any(mb, task, w2, RANK)
    else:
        task1, active1 = schedule.stage_task(PLAN, "ex1")
        task2, active2 = schedule.stage_task(PLAN, "ex2")
        task2 = tl.where(active2, task2, 0)
        # [PX2] With TP2, not on an AOG launch (AG > 1: a full verify layer, no next qkvg): PX2 + TP2 there spilled 1 VGPR.
        PX2L: tl.constexpr = moe_experts.px2(schedule.rows(PLAN)) and not (moe_experts.TP2 and AG > 1)
        if schedule.rows(PLAN) <= moe_experts.KSPLIT_ROWS:
            # Up to KSPLIT_ROWS rows a CTA's ex1 and ex2 tasks run in parts: ex1's routes and weights (the first slots'
            # experts come from route alone, so their weights go out before the slot-table wait), the A operand, ex1's
            # K-quarter products, the K sums (exr), then ex2's weights ahead of ex2's gather.
            task1 = tl.where(active1, task1, 0)
            e1, e2 = moe_experts.ex1k_first_experts(mb, task1, task2)
            loads1 = moe_experts.ex1k_issue(task1, active1, e1, w13, w13s, s13_we, s13_se, s13_lin, s13_nb)
            union = moe_experts.union_of(moe_experts.ex1_poll_slt(mb))
            a1 = moe_experts.ex1k_xq(mb, task1)
            if active1:
                moe_experts.ex1k_finish(mb, task1, a1, loads1, e1, union, w13, w13s, s13_we, s13_se, s13_lin, s13_nb)
            task, active = schedule.stage_task(PLAN, "exr")
            if active:
                moe_experts.exr_stage(mb, task, union, False, "exr")
        else:
            # A CTA's ex1 and ex2 tasks run in parts: the slot table, the A operand, ex1's items (products over the
            # whole K, SiLU and the quant into h1), then ex2's weights ahead of ex2's gather. The ex2 lane's first
            # expert comes from route alone, so its weights go out before the gather.
            if moe_experts.slr(schedule.rows(PLAN)):
                # [SLR] The lane's first slot is by readiness: its expert from the union (built here, before ex1).
                union = moe_experts.ex1_union(mb)
                e2 = moe_experts.ex2_first_slr(union, task2)
                if moe_experts.PKE:
                    pkeb = moe_experts.ex2_pke_prep(mb, union, task2)  # [PKE] the lone lanes' picks and h1 offsets
            else:
                e2 = moe_experts.ex2_first_expert(mb, task2)
                union = moe_experts.ex1_union(mb)
            first1 = moe_experts.ex1_first(task1, union, w13, w13s, s13_we, s13_se, s13_lin, s13_nb,
                                           moe_experts.eq2(schedule.rows(PLAN)))
            if PX2L:
                # [PX2] past 64 distinct experts: the short second batches' picks and h1 offsets, in the xq wait
                px2b = moe_experts.ex2_px2_prep(mb, union, task2)
            if moe_experts.rpv(schedule.rows(PLAN)) >= 3:
                union = moe_experts.ex1_rpv_union(union)  # [RPV3] the table once to ex1's row layout (ex2 reads it)
            a1 = moe_experts.ex1_xq(mb)
            if active1:
                moe_experts.ex1_stage(mb, task1, a1, union, first1, w13, w13s, s13_we, s13_se, s13_lin, s13_nb)
            if moe_experts.rpv(schedule.rows(PLAN)) == 5:
                union = moe_experts.ex2_rpv_union(union)  # [RPV5] ex2's register copy of the table, then a barrier
        loads2 = moe_experts.ex2_issue(mb, task2, active2, e2, w2, w2s, s2_we, s2_se, s2_lin, s2_nb)
        if active2:
            if moe_experts.PKE and moe_experts.slr(schedule.rows(PLAN)) and schedule.rows(PLAN) > moe_experts.KSPLIT_ROWS:
                moe_experts.ex2_finish(mb, task2, loads2, e2, union, w2, w2s, s2_we, s2_se, s2_lin, s2_nb, RANK, pkeb)
            elif PX2L:
                moe_experts.ex2_finish(mb, task2, loads2, e2, union, w2, w2s, s2_we, s2_se, s2_lin, s2_nb, RANK, None,
                                       px2b)
            else:
                moe_experts.ex2_finish(mb, task2, loads2, e2, union, w2, w2s, s2_we, s2_se, s2_lin, s2_nb, RANK)
    # MWT: the next layer's q | k | v rows into the MALL (w_next), on the unpool CTAs between ex2 and unpool.
    # [XMW] the warm's shards by the XCD of the next launch's qkvg CTAs (its plan has this one's qkvg base: the mw
    # stage exists only in a launch that projects its own q | k | v, and so does the next one).
    MWXK: tl.constexpr = mwx(schedule.rows(PLAN), BF16_EXPERTS)
    if schedule.has_stage(PLAN, "mw"):
        if not MWXK:  # [MWX] off: the warm stays here past MWG_MIN, as before
            task, active = schedule.stage_task(PLAN, "mw")
            if (MWG_K or MWR_K) and not BF16_EXPERTS:
                active = active & (union[3] > MWG_MIN)
            if active:
                if KT:
                    qkvg.mw_stage(task, _kp(ktab, 9, w_next), scratch, layer < 0,
                                   qkvg.xmw(schedule.rows(PLAN)), schedule._stage_base(PLAN, "qkvg"))
                else:
                    qkvg.mw_stage(task, w_next, scratch, layer < 0,
                                   qkvg.xmw(schedule.rows(PLAN)), schedule._stage_base(PLAN, "qkvg"))
    task, active = schedule.stage_task(PLAN, "comb1")
    if active:
        if KT:
            moe_tail.comb_stages(mb, task, _kp(ktab, 0, pen_gain), RANK, BF16_EXPERTS)
        else:
            moe_tail.comb_stages(mb, task, pen_gain, RANK, BF16_EXPERTS)
    task, active = schedule.stage_task(PLAN, "unpool")
    if active:
        if KT:
            moe_tail.unpool_stages(mb, task, _kp(ktab, 1, w_post), _kp(ktab, 2, post_gain), _kp(ktab, 3, alpha2),
                                   _kp(ktab, 4, beta2), RANK, BF16_EXPERTS)
        else:
            moe_tail.unpool_stages(mb, task, w_post, post_gain, alpha2, beta2, RANK, BF16_EXPERTS)
    if MWR_K and not BF16_EXPERTS:
        if schedule.has_stage(PLAN, "mw"):
            # [MWR] the CTAs past the mw stage's tasks (counted from its base) take its tasks, one each, at <= MWG_MIN
            MWN: tl.constexpr = schedule.stage_tasks(PLAN, "mw")
            MWR_G: tl.constexpr = schedule.grid(PLAN)
            tl.static_assert(MWR_G - MWN >= MWN, "MWR: fewer spare CTAs than mw tasks")
            r_task, r_active = schedule.stage_task(PLAN, "mw")
            r_task = r_task - MWN
            r_go = (r_task >= 0) & (r_task < MWN)
            if not MWXK:  # [MWX] off: only up to MWG_MIN, as before
                r_go = r_go & (union[3] <= MWG_MIN)
            if r_go:
                if KT:
                    qkvg.mw_stage(r_task, _kp(ktab, 9, w_next), scratch, layer < 0,
                                   qkvg.xmw(schedule.rows(PLAN)), schedule._stage_base(PLAN, "qkvg"))
                else:
                    qkvg.mw_stage(r_task, w_next, scratch, layer < 0,
                                   qkvg.xmw(schedule.rows(PLAN)), schedule._stage_base(PLAN, "qkvg"))
    task, active = schedule.stage_task(PLAN, "out")
    if KT:
        # out / qnext: the last uses, so these rebindings merge with nothing (no kernarg read after them)
        post_gain = _kp(ktab, 2, post_gain)
        beta2 = _kp(ktab, 4, beta2)
        in_gain = _kp(ktab, 5, in_gain)
        h_next = _kp(ktab, 6, h_next)
        a_out = _kp(ktab, 7, a_out)
        proj_out = _kp(ktab, 8, proj_out)
        w_next = _kp(ktab, 9, w_next)
    OPR: tl.constexpr = schedule.stage_tasks(PLAN, "out") // schedule.rows(PLAN)
    if schedule.has_stage(PLAN, "qnext") and schedule.rows(PLAN) > 8 and QN_WIDE_K:
        # QN-B (as Gluon): past 8 rows out's 128 tasks share CTAs with qnext's 160. Those CTAs issue their qnext
        # weights before the out task (qnext reads every out task's words, so out runs first), not after it.
        q_task, q_active = schedule.stage_task(PLAN, "qnext")
        if q_active:
            tiles = qkvg.qnext_tiles(w_next, q_task)
            if active:
                moe_tail.out_stage(mb, task, post_gain, beta2, in_gain, a_out, h_next, tap, tap_col, tap_row, RANK,
                                   TAP, WHOLE_ROWS, OPR, True)
            qkvg.qnext_finish(mb, q_task, tiles, proj_out, OPR)
        elif active:
            moe_tail.out_stage(mb, task, post_gain, beta2, in_gain, a_out, h_next, tap, tap_col, tap_row, RANK, TAP,
                               WHOLE_ROWS, OPR, True)
    else:
        if active:
            moe_tail.out_stage(mb, task, post_gain, beta2, in_gain, a_out, h_next, tap, tap_col, tap_row, RANK, TAP,
                               WHOLE_ROWS, OPR, schedule.has_stage(PLAN, "qnext"))
        if schedule.has_stage(PLAN, "qnext"):
            task, active = schedule.stage_task(PLAN, "qnext")
            if active:
                qkvg.qnext_stage(mb, task, w_next, proj_out, OPR)


def launch_layer(scratch, step, layer, bases, attn_ops, moe_ops, tap, tap_slot, proj_in, proj_out, next_qkvg,
                 rank: int, full: bool, rows: int, chain: int, whole_rows: bool, bf16_experts: bool,
                 compile_only: bool, multi_req: bool | None = None, kv_page: int = 64, window: int = WINDOW,
                 warm_next=None):
    """Compile layer ``layer``'s launch (``warmup``), then, unless ``compile_only``, launch it with the binary's code
    range. ``proj_in``, ``proj_out`` and ``next_qkvg``: the fused next-layer QKV projection, ``None`` without it.

    ``multi_req``: ``rows`` one-token requests, ``chain`` 1 (see :func:`layer_plan`; ``None``: the per-kind mode,
    :func:`served_multi_req`). ``kv_page``: tokens a KV page, 64 (BF16 cache) or 16 (SGLang's FP8 e4m3 serving
    cache). ``window``: a sliding layer's attended keys, its own included (SGLang's ``sliding_window - 1``, 2047).
    ``warm_next``: the next kernel layer's fused weight, warmed into the MALL by a verify launch (MWT), or None."""
    if multi_req is None:
        multi_req = served_multi_req(full, rows, chain)
    # [TLF] every launch writes whole residual rows (the next launch's tail2 forms u from them)
    whole_rows = whole_rows or attn_tail.tlf_rows(rows)
    if kv_page not in (64, 16) or (kv_page == 16 and attn_ops[6].dtype != torch.float8_e4m3fn):
        raise ValueError("kv_page: 64, or 16 with an FP8 e4m3 cache")
    plan = layer_plan(full, rows, chain, proj_in is None, proj_out is not None, bf16_experts, multi_req, kv_page,
                      warm_next is not None, last=whole_rows == 2)
    if tap is None:
        tap_args = (attn_ops[0], 0, 0)
    else:
        tap_args = (tap, tap_slot * tap.shape[2], tap.stride(0))
    proj_args = (scratch.view(torch.int32) if proj_in is None else proj_in,
                 scratch.view(torch.int32) if proj_out is None else proj_out,
                 next_qkvg if next_qkvg is not None else attn_ops[0] if warm_next is None else warm_next)

    ktab = ktab_table(moe_ops, proj_args[1], proj_args[2]) if ktab_on(rows, proj_in is None and proj_out is None) else None

    def kernel_args(code):
        return (scratch, step, layer, bases, attn_ops, moe_ops, *tap_args, *code, *proj_args, plan.key, rank,
                attn_splits(full, rows, multi_req), 0 if full else window, not full, tap is not None, whole_rows,
                bf16_experts, kv_page, multi_req, aog(full, rows, chain, proj_in is None, proj_out is not None,
                                                      multi_req, kv_page), ktab)

    # FP fusion is passed explicitly: both compilers fuse by default today, and upstream Triton turns that default
    # off in 3.10, which would change the numerics silently on a Triton bump.
    options = dict(num_warps=8, enable_fp_fusion=True, **sched_compile_options())
    kernel = tlx_muse_spark_layer_gfx950.warmup(*kernel_args((0, 0)), grid=(plan.grid, ), **options)
    if compile_only:
        return kernel
    tlx_muse_spark_layer_gfx950[(plan.grid, )](*kernel_args(code_warm.text_range(kernel)), **options)
    return kernel
