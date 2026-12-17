"""Tagged-pair mailboxes: how monokernel CTAs hand values to each other.

Each 32-bit value that one CTA gives another is an aligned 8-byte pair ``(tag << 32) | payload``. One 64-bit store
writes the pair. The tag is unique per launch (:func:`launch_tag`), so a pair is its own ready flag: the consumer
re-loads it until the tag matches. No flag, fence or clearing. A stale pair from an earlier launch never matches.

Memory rules on gfx950 (coarse-grained VRAM):

* Stores and polls are agent scope (``sc1``): ``tl.atomic_store(sem="relaxed", scope="gpu")`` lowers to
  ``global_store_dwordx2 ... sc1``, and the poll's asm loads with ``sc1``.
* The 64-bit store and load are single-copy atomic, so a pair never mixes an old payload with a new tag.
* :func:`pre_poll` lets one wave spin on one hint pair per producer before a wide poll (the livelock throttle).
* Fail-stop: a poll traps (``s_trap 2``) after ``MAX_RETRIES`` retries (at least about 8 s).

Across ranks (attn_tail): ``Peers``, ``load_peers``, ``put_peer``, ``store_words_peer``,
``raise_flag_peers`` and the system-scope (``sc0 sc1``) polls of peer regions.

Zero-sentinel words (``zs_put_peer_pinned``, ``zs_poll_pinned``, ``zs_rearm_pinned``): a 4-byte word is its own
ready flag, half a tagged pair's bytes. The producer stores the value complemented (:func:`zs_enc`: never 0), so a
word that reads 0 has not arrived. Every word has one reader, which re-arms it (stores 0) in the launch that wrote it.
A zero-sentinel region is a ``Plan.fixed`` region (its words never move with the plan's rows) and a peer region (two
copies by launch parity), so the next store to a word comes two launches later: no fence.

``tl.inline_asm_elementwise`` needs one shape for all of its operands, so :func:`poll_many` polls each run of up to
four consecutive tensors of one shape in one asm (one round trip), and tensors of different shapes in separate round
trips.
"""

from __future__ import annotations


import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from . import schedule
from ._tlx import (aggregate, asm_in_layout, asm_multi, asm_void, barrier, lane_layout, lanes, regs_per_thread, utlx,
                   UTLX_ATOMIC_STORE, UTLX_BUFFER_ACCESSES,
                   where_in_layout)
from .glayouts import G, as_linear, blocked, elems, pin
from .plan import LAYER_SLOTS as _SLOTS

LAYER_SLOTS = tl.constexpr(_SLOTS)  # the device copy of plan.LAYER_SLOTS
# Retries before a poll traps. A retry (an sc1 load round trip and an s_sleep) takes at least about 0.12 us on
# MI350X, so 2**26 is at least about 8 s. The host sets it from the server's deadline before compiling
# (``muse_tlx/runner.py``: ``set_deadline``).
MAX_RETRIES = 1 << 26


@triton.jit
def launch_tag(step_ptr, layer):
    """This launch's tag: ``step * LAYER_SLOTS + layer + 1`` (wraps at 2**32)."""
    return tl.load(step_ptr) * LAYER_SLOTS + layer + 1


@triton.jit
def put(scratch, offsets, payload, tag, mask=None):
    """Publish ``payload`` (32-bit values) at pair ``offsets`` of ``scratch`` (agent scope)."""
    _put(scratch + offsets, payload, tag, mask, "gpu")


@triton.jit
def _put(ptrs, payload, tag, mask, SCOPE: tl.constexpr):
    bits = payload.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    pair = (tag.to(tl.int64) << 32) | bits
    if utlx() and not UTLX_ATOMIC_STORE:
        # uTLX before triton-ext #197 does not legalize tt.atomic_store: the same relaxed, scoped 64-bit store as _put_pinned's asm, a pair an
        # instance.
        if mask is None:
            pred = tl.full(ptrs.shape, 1, tl.int32)
        else:
            pred = mask.to(tl.int32)
        tl.inline_asm_elementwise(_put_asm(1, SCOPE, False), _put_constraints(1), [ptrs, pair, pred], dtype=tl.int64,
                                  is_pure=False, pack=1)
    else:
        tl.atomic_store(ptrs, pair, mask=mask, sem="relaxed", scope=SCOPE)


# --- Puts in a pinned layout ----------------------------------------------------------------------------------------
# The Coalesce pass re-lays out every tt.atomic_store to its own blocked layout. It honours a pinned
# (tlx.require_layout) layout on a tt.store value only, not on an atomic store, so a put of a value that a reduction
# left in a replicated layout would cost an LDS layout conversion with two CTA barriers per operand. put_pinned stores
# in place instead: the duplicates of each value are masked off by lane and warp id (the layout's broadcast bits),
# then each remaining element is one global_store_dwordx2 with the scope bits of tl.atomic_store(sem="relaxed")
# ("gpu": sc1, "sys": sc0 sc1).

_STORE_BITS = {"gpu": "sc1", "sys": "sc0 sc1"}


@triton.constexpr_function
def _broadcast_mask(bases):
    """The bits of a lane or warp id whose basis maps to no element (copies of the same values)."""
    return sum(1 << i for i, b in enumerate(bases) if all(int(x) == 0 for x in b))


@triton.constexpr_function
def _elems_per_thread(layout):
    return 1 << len(layout.reg_bases)


@triton.constexpr_function
def _contiguous_run(layout):
    """Whether a 1-D layout's registers hold consecutive elements (register bases 1, 2, 4, ..): a thread's ``P`` pairs
    are then one run of ``8 P`` bytes, stored from one address with immediate offsets."""
    return len(layout.shape) == 1 and [list(b) for b in layout.reg_bases] == [[1 << i] for i in range(len(
        layout.reg_bases))]


@triton.constexpr_function
def _put_asm(P, SCOPE, RUN):
    """Store ``P`` pairs per thread under the thread's predicate. Operands (pack = P): outputs $0.. (=&s i64; $0 holds
    the saved EXEC); inputs ptrs $P.. (with ``RUN`` all equal to the run's first address: $P + offset 8 k), pairs
    $2P.., predicate $3P.. (all equal; $3P is used)."""
    P = int(P)
    lines = [f"v_cmp_ne_u32 vcc, 0, ${3 * P}", "s_and_saveexec_b64 $0, vcc", "s_cbranch_execz 1f"]
    if RUN:
        lines += [f"global_store_dwordx2 ${P}, ${2 * P + k}, off" + (f" offset:{8 * k}" if k else "") +
                  f" {_STORE_BITS[SCOPE]}" for k in range(P)]
    else:
        lines += [f"global_store_dwordx2 ${P + k}, ${2 * P + k}, off {_STORE_BITS[SCOPE]}" for k in range(P)]
    lines += ["1:", "s_or_b64 exec, exec, $0"]
    return "\n".join(lines)


@triton.constexpr_function
def _put_asm_each(P, SCOPE):
    """:func:`_put_asm` with a predicate a pair (``$3P + k`` for pair ``k``, saved EXEC in ``$k``): for a ``mask``
    that differs between a thread's pairs (``_put_asm`` takes the first pair's for all ``P``)."""
    P = int(P)
    lines = []
    for k in range(P):
        lines += [f"v_cmp_ne_u32 vcc, 0, ${3 * P + k}", f"s_and_saveexec_b64 ${k}, vcc", f"s_cbranch_execz {k + 1}f",
                  f"global_store_dwordx2 ${P + k}, ${2 * P + k}, off {_STORE_BITS[SCOPE]}", f"{k + 1}:",
                  f"s_or_b64 exec, exec, ${k}"]
    return "\n".join(lines)


@triton.constexpr_function
def _put_constraints(P):
    P = int(P)
    return ",".join(["=&s"] * P + ["v"] * (3 * P)) + ",~{vcc},~{scc}"


@triton.jit
def _put_pinned(ptrs, payload, tag, mask, SCOPE: tl.constexpr, LAYOUT: tl.constexpr, EACH: tl.constexpr = False,
                UNIFORM: tl.constexpr = False):
    """:func:`_put` of ``ptrs`` / ``payload`` in layout ``LAYOUT`` (a ``_tlx.linear_layout`` or a Gluon layout
    ``glayouts.G``), stored in that layout: one EXEC mask that keeps the first copy of each value (and ``mask``),
    then the thread's stores. A ``mask`` that may differ between a thread's ``P`` pairs takes ``EACH`` (a predicate
    a pair, :func:`_put_asm_each`): the plain asm stores all ``P`` under the first pair's, and a pair left unstored
    hangs its reader's poll. ``UNIFORM``: the caller's mask is one value across a thread's pairs (say why at the call),
    so the plain asm is exact."""
    LIN: tl.constexpr = as_linear(LAYOUT, ptrs.shape)
    P: tl.constexpr = _elems_per_thread(LIN)
    tl.static_assert(EACH or UNIFORM or mask is None or P == 1,
                     "a masked put of several pairs a thread takes EACH=True (one predicate a pair) or UNIFORM=True")
    # EACH stores a pair from its own address, so a contiguous run takes no shared-address form there.
    RUN: tl.constexpr = _contiguous_run(LIN) and not EACH
    LANE_DUP: tl.constexpr = _broadcast_mask(LIN.lane_bases)
    WARP_DUP: tl.constexpr = _broadcast_mask(LIN.warp_bases)
    bits = payload.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    pair = pin((tag.to(tl.int64) << 32) | bits, LAYOUT)
    tid = tlx.thread_id(0)
    owner = (((tid % 64) & LANE_DUP) | ((tid // 64) & WARP_DUP)) == 0
    if mask is None:
        # One per-thread value: the asm's P predicate operands are one register.
        pred = owner.to(tl.int32)
    else:
        tl.static_assert(not RUN, "a masked put stores element by element")
        pred = pin((owner & mask).to(tl.int32), LAYOUT)
    if RUN:
        # Every register of a thread's run carries the run's first address.
        ptrs = ptrs - tl.arange(0, ptrs.shape[0]) % P
    asm_in_layout(_put_asm_each(P, SCOPE) if EACH else _put_asm(P, SCOPE, RUN), _put_constraints(P),
                  [pin(ptrs, LAYOUT), pair, pred], dtype=tl.int64, is_pure=False, pack=P)


# Load modifiers of a poll by scope: agent scope bypasses the vL1D; system scope also bypasses the L2.
_POLL_CACHE = {"agent": "sc1", "system": "sc0 sc1"}

# --- Plain words on uTLX -------------------------------------------------------------------------------------------
# uTLX lowers a ``.cv`` load or ``.wt`` store that misses its buffer-op conversion as an LLVM volatile access, and
# the backend then waits (``s_waitcnt vmcnt(0)``) after each one: a round trip per register. These asm forms issue
# the same loads (``sc0 sc1``) without the waits: the loads of a thread's registers in one asm with one wait at
# its end.


@triton.constexpr_function
def _words_load_asm(P, MASKED):
    """Load ``P`` words a thread, then wait once. Operands (pack = P): outputs the words $0.. (=&v i32); when
    ``MASKED`` the saved EXEC $P (=&s i64; one output's P registers), then the inputs ptrs and the predicates;
    else the inputs ptrs $P... A word whose predicate is zero is not loaded and reads 0."""
    P = int(P)
    if not MASKED:
        lines = [f"global_load_dword ${k}, ${P + k}, off sc0 sc1" for k in range(P)]
        return "\n".join(lines + ["s_waitcnt vmcnt(0)"])
    save, ptrs, preds = f"${P}", 2 * P, 3 * P
    lines = [f"v_mov_b32 ${k}, 0" for k in range(P)] + [f"s_mov_b64 {save}, exec"]
    for k in range(P):
        lines += [f"v_cmp_ne_u32 vcc, 0, ${preds + k}", f"s_and_b64 exec, {save}, vcc",
                  f"global_load_dword ${k}, ${ptrs + k}, off sc0 sc1"]
    lines += [f"s_mov_b64 exec, {save}", "s_waitcnt vmcnt(0)"]
    return "\n".join(lines)


@triton.constexpr_function
def _words_store_asm(P):
    """Store ``P`` words a thread (``sc0 sc1``, write-through to system scope), each under its predicate, with no
    wait: the publisher's ``raise_flag_peers`` waits once. Operands (pack = P): output the saved EXEC $0 (=&s i64;
    one output's P registers), then the inputs ptrs $P.., words $2P.., predicates $3P.."""
    P = int(P)
    lines = ["s_mov_b64 $0, exec"]
    for k in range(P):
        lines += [f"v_cmp_ne_u32 vcc, 0, ${3 * P + k}", "s_and_b64 exec, $0, vcc",
                  f"global_store_dword ${P + k}, ${2 * P + k}, off sc0 sc1"]
    return "\n".join(lines + ["s_mov_b64 exec, $0"])


@triton.constexpr_function
def _words_store_each_asm(P):
    """Store ``P`` words a thread (``sc0 sc1``), every copy, with no predicate and no wait: no EXEC save. Operands
    (pack = P): the dummy outputs $0.. (=s), then the inputs ptrs $P.., words $2P.."""
    P = int(P)
    lines = [f"global_store_dword ${P + k}, ${2 * P + k}, off sc0 sc1" for k in range(P)]
    return "\n".join(lines + [f"s_mov_b32 ${k}, 0" for k in range(P)])


@triton.constexpr_function
def _words_store_each_constraints(P):
    P = int(P)
    return ",".join(["=s"] * P + ["v"] * (2 * P))


@triton.constexpr_function
def _words_store_constraints(P):
    P = int(P)
    return ",".join(["=&s"] * P + ["v"] * (3 * P)) + ",~{vcc},~{scc}"


@triton.jit
def _store_words_asm(ptrs, values, LAYOUT: tl.constexpr, mask, EACH: tl.constexpr):
    """uTLX without buffer accesses (no triton-ext #198): the ``sc0 sc1`` stores of 32-bit ``values`` at ``ptrs``
    (int32 pointers) in layout ``LAYOUT``, the first copy of each value only (and only where ``mask`` holds), a
    thread's registers in one asm and no wait (uTLX would make each a volatile store and wait after it). ``EACH``
    (``mask`` None): every copy stores its value, without predicates or an EXEC save."""
    if EACH:
        tl.static_assert(mask is None, "EACH stores every copy: no mask")
        P_ALL: tl.constexpr = _regs(LAYOUT, ptrs.shape)
        asm_in_layout(_words_store_each_asm(P_ALL), _words_store_each_constraints(P_ALL),
                      [pin(ptrs, LAYOUT), pin(values.to(tl.int32, bitcast=True), LAYOUT)], dtype=tl.int32,
                      is_pure=False, pack=P_ALL)
        return
    LIN: tl.constexpr = as_linear(LAYOUT, ptrs.shape)
    P: tl.constexpr = _elems_per_thread(LIN)
    LANE_DUP: tl.constexpr = _broadcast_mask(LIN.lane_bases)
    WARP_DUP: tl.constexpr = _broadcast_mask(LIN.warp_bases)
    tid = tlx.thread_id(0)
    owner = (((tid % 64) & LANE_DUP) | ((tid // 64) & WARP_DUP)) == 0
    if mask is not None:
        owner = owner & mask
    pred = pin(tl.full(ptrs.shape, 0, tl.int32) + owner.to(tl.int32), LAYOUT)
    asm_in_layout(_words_store_asm(P), _words_store_constraints(P),
                  [pin(ptrs, LAYOUT), pin(values.to(tl.int32, bitcast=True), LAYOUT), pred], dtype=tl.int64,
                  is_pure=False, pack=P)


@triton.constexpr_function
def _words_load_constraints(P, MASKED):
    P = int(P)
    if not MASKED:
        return ",".join(["=&v"] * P + ["v"] * P)
    return ",".join(["=&v"] * P + ["=&s"] * P + ["v"] * (2 * P)) + ",~{vcc},~{scc}"


@triton.constexpr_function
def _regs(L, shape):
    """Registers a thread holds of a tensor of ``shape`` in ``L`` (a Gluon ``G``, a linear layout or a slice of
    one)."""
    return elems(L, shape) if isinstance(L, G) else regs_per_thread(L)


@triton.jit
def _load_words_asm(ptrs, mask, LAYOUT: tl.constexpr):
    """uTLX: the ``sc0 sc1`` words at ``ptrs`` (int32 pointers) in layout ``LAYOUT``, a thread's registers in one asm
    and one round trip; 0 where ``mask`` is false."""
    P: tl.constexpr = _regs(LAYOUT, ptrs.shape)
    if mask is None:
        got = asm_in_layout(_words_load_asm(P, False), _words_load_constraints(P, False), [pin(ptrs, LAYOUT)],
                            dtype=tl.int32, is_pure=False, pack=P)
    else:
        out = asm_multi(_words_load_asm(P, True), _words_load_constraints(P, True),
                        [pin(ptrs, LAYOUT), pin(mask.to(tl.int32), LAYOUT)], dtype=(tl.int32, tl.int64),
                        is_pure=False, pack=P)
        got = out[0]
    return pin(got, LAYOUT)


@triton.constexpr_function
def _poll_operands(G, P):
    """Operand names of the poll asm of ``G`` index tensors (one shape and layout) with ``P`` pairs per thread each,
    as ``tl.inline_asm_elementwise(pack=P)`` numbers them (every output and input contributes ``P`` operands):

    outputs: the pairs of tensor ``k`` (``$kP ..``, =&v i64), then tmp (=&v i64), then acc and the saved EXEC (=&s
    i64: two outputs when P == 1, else two of one output's P registers), then retries (=&s i32); inputs: the
    pointers of tensor ``k``, the tag (v i64) and the spin flag (v i32).
    """
    G, P = int(G), int(P)
    i = 0
    pairs = [[f"${i + k * P + j}" for j in range(P)] for k in range(G)]
    i += G * P
    tmp = f"${i}"
    i += P
    acc, save = f"${i}", f"${i + 1}"
    i += 2 if P == 1 else P
    retries = f"${i}"
    i += P
    ptrs = [[f"${i + k * P + j}" for j in range(P)] for k in range(G)]
    i += G * P
    return dict(pairs=sum(pairs, []), ptrs=sum(ptrs, []), tmp=tmp, acc=acc, save=save, retries=retries,
                tag=f"${i}", spin=f"${i + P}")


@triton.constexpr_function
def _poll_asm(G, P, SCOPE):
    """The poll asm of one thread holding ``P`` pairs of each of ``G`` tensors.

    All loads issue before one ``vmcnt`` wait. While any lane's tag differs, the wave loads again only the pairs
    whose tag differs. The wave traps after ``MAX_RETRIES`` retries. A wave whose ``spin`` flag is zero skips the
    loop. Branch on SCC, not VCCZ: the hardware does not interlock a VALU write of VCC with s_cbranch_vccz.
    """
    o = _poll_operands(G, P)
    cache = _POLL_CACHE[SCOPE]
    pairs, ptrs, tmp, acc, retries, save, tag, spin = (o[k] for k in ("pairs", "ptrs", "tmp", "acc", "retries",
                                                                      "save", "tag", "spin"))
    lines = [
        f"v_cmp_ne_u32 vcc, 0, {spin}",
        "s_cmp_eq_u64 vcc, 0",
        "s_cbranch_scc1 2f",
        f"s_mov_b32 {retries}, 0",
    ]
    lines += [f"global_load_dwordx2 {p}, {a}, off {cache}" for p, a in zip(pairs, ptrs)]
    lines += ["1:", "s_waitcnt vmcnt(0)", f"s_mov_b64 {acc}, 0"]
    for p in pairs:
        lines += [
            f"v_lshrrev_b64 {tmp}, 32, {p}",
            f"v_cmp_ne_u64 vcc, {tag}, {tmp}",
            f"s_or_b64 {acc}, {acc}, vcc",
        ]
    lines += [f"s_cmp_eq_u64 {acc}, 0", "s_cbranch_scc1 2f"]
    lines += [
        f"s_add_u32 {retries}, {retries}, 1",
        f"s_cmp_gt_u32 {retries}, {MAX_RETRIES}",
        "s_cbranch_scc1 3f",
        "s_sleep 1",
        f"s_mov_b64 {save}, exec",
    ]
    for p, a in zip(pairs, ptrs):
        lines += [
            f"v_lshrrev_b64 {tmp}, 32, {p}",
            f"v_cmp_ne_u64 vcc, {tag}, {tmp}",
            f"s_and_b64 exec, {save}, vcc",
            f"global_load_dwordx2 {p}, {a}, off {cache}",
            f"s_mov_b64 exec, {save}",
        ]
    lines += ["s_branch 1b", "3:", "s_trap 2", "2:"]
    return "\n".join(lines)


@triton.constexpr_function
def _poll_constraints(G, P):
    G, P = int(G), int(P)
    if P == 1:
        outs = ["=&v"] * G + ["=&v", "=&s", "=&s", "=&s"]
        ins = ["v"] * G + ["v", "v"]
    else:
        outs = ["=&v"] * (G * P) + ["=&v"] * P + ["=&s"] * P + ["=&s"] * P
        ins = ["v"] * (G * P) + ["v"] * P + ["v"] * P
    return ",".join(outs + ins) + ",~{vcc},~{scc}"


@triton.constexpr_function
def _poll_dtypes(G, P):
    return (tl.int64, ) * int(G) + ((tl.int64, tl.int64, tl.int64, tl.int32) if int(P) == 1 else
                                    (tl.int64, tl.int64, tl.int32))


# [CW] A flag poll on the scalar path. A vector poll's ``s_waitcnt vmcnt(0)`` also waits for every vector load
# issued before it (vmcnt retires in issue order), e.g. ex1's first weights. Scalar loads count in lgkmcnt, so this
# poll leaves those loads in flight. ``glc`` bypasses the scalar cache; the mailbox is uncached memory.
@triton.constexpr_function
def _sflags_asm(FPW, N):
    """Each wave polls ``FPW`` of ``N`` contiguous flag pairs (from pair ``start``): wave w's ``(w FPW + k) mod N``.
    Operands: outputs $0 .. $FPW-1 (tags), $FPW (byte offset), $FPW+1 (retries); inputs base, start, tag, tid."""
    FPW, N = int(FPW), int(N)
    t = [f"${k}" for k in range(FPW)]
    off, ret = f"${FPW}", f"${FPW + 1}"
    base, start, tag, tid = (f"${FPW + 2 + k}" for k in range(4))
    lines = [f"v_readfirstlane_b32 {off}, {tid}", f"s_lshr_b32 {off}, {off}, 6", f"s_mul_i32 {off}, {off}, {FPW}",
             f"s_and_b32 {off}, {off}, {N - 1}", f"s_add_u32 {off}, {off}, {start}", f"s_lshl_b32 {off}, {off}, 3",
             f"s_mov_b32 {ret}, 0", "1:"]
    lines += [f"s_load_dword {t[k]}, {base}, {off} offset:{8 * k + 4} glc" for k in range(FPW)]
    lines += ["s_waitcnt lgkmcnt(0)"]
    for k in range(FPW):
        lines += [f"s_cmp_lg_u32 {t[k]}, {tag}", "s_cbranch_scc1 4f"]
    lines += ["s_branch 2f", "4:", f"s_add_u32 {ret}, {ret}, 1", f"s_cmp_gt_u32 {ret}, {MAX_RETRIES}",
              "s_cbranch_scc1 3f", "s_sleep 1", "s_branch 1b", "3:", "s_trap 2", "2:"]
    return "\n".join(lines)


@triton.constexpr_function
def _sflags_constraints(FPW):
    return ",".join(["=&s"] * (int(FPW) + 2) + ["s", "s", "s", "v"]) + ",~{scc}"


@triton.constexpr_function
def _sflags_fpw(N, NW):
    N, NW = int(N), int(NW)
    assert N & (N - 1) == 0, "N: a power of two"
    return max(1, N // NW)


@triton.jit
def poll_flags_scalar(flags, start, N: tl.constexpr, tag):
    """[CW] Spin until the ``N`` contiguous flag pairs ``start ..`` at ``flags`` (a uniform pair pointer) carry
    ``tag``; each wave polls its share with scalar loads (no vector memory op, no ``vmcnt`` wait). The caller's barrier
    then makes every wave's share the CTA's."""
    FPW: tl.constexpr = _sflags_fpw(N, tlx.num_warps())
    tid = lanes()
    args = (flags.to(tl.int64) + tl.zeros(tid.shape, tl.int64), start + tl.zeros(tid.shape, tl.int32),
            tag + tl.zeros(tid.shape, tl.int32), tid)
    asm_multi(_sflags_asm(FPW, N), _sflags_constraints(FPW), args, dtype=(tl.int32, ) * (FPW + 2), is_pure=False,
              pack=1)


# [CWQ] The scalar flag poll of ``F`` contiguous flag pairs in each of ``R`` rows: wave w polls rows w, w + NW, ..
# (clamped to R - 1), F flags each, in one lgkmcnt round trip.
@triton.constexpr_function
def _sflags_rows_asm(F, RPW, NW, R, STRIDE):
    """Operands: outputs $0 .. $F*RPW-1 (tags), then RPW byte offsets, then retries; inputs base, start, tag, tid."""
    F, RPW, NW, R, STRIDE = int(F), int(RPW), int(NW), int(R), int(STRIDE)
    n = F * RPW
    t = [f"${k}" for k in range(n)]
    offs = [f"${n + j}" for j in range(RPW)]
    ret = f"${n + RPW}"
    base, start, tag, tid = (f"${n + RPW + 1 + k}" for k in range(4))
    lines = [f"v_readfirstlane_b32 {offs[0]}, {tid}", f"s_lshr_b32 {offs[0]}, {offs[0]}, 6"]
    for j in range(1, RPW):
        lines += [f"s_add_u32 {offs[j]}, {offs[0]}, {j * NW}"]
    for j in range(RPW):
        lines += [f"s_min_u32 {offs[j]}, {offs[j]}, {R - 1}", f"s_mul_i32 {offs[j]}, {offs[j]}, {STRIDE}",
                  f"s_add_u32 {offs[j]}, {offs[j]}, {start}", f"s_lshl_b32 {offs[j]}, {offs[j]}, 3"]
    lines += [f"s_mov_b32 {ret}, 0", "1:"]
    lines += [f"s_load_dword {t[j * F + k]}, {base}, {offs[j]} offset:{8 * k + 4} glc" for j in range(RPW)
              for k in range(F)]
    lines += ["s_waitcnt lgkmcnt(0)"]
    for k in range(n):
        lines += [f"s_cmp_lg_u32 {t[k]}, {tag}", "s_cbranch_scc1 4f"]
    lines += ["s_branch 2f", "4:", f"s_add_u32 {ret}, {ret}, 1", f"s_cmp_gt_u32 {ret}, {MAX_RETRIES}",
              "s_cbranch_scc1 3f", "s_sleep 1", "s_branch 1b", "3:", "s_trap 2", "2:"]
    return "\n".join(lines)


@triton.constexpr_function
def _sflags_rows_nouts(F, R, NW):
    F, R, NW = int(F), int(R), int(NW)
    rpw = (R + NW - 1) // NW
    assert F * rpw <= 16, "scalar row flag poll: at most 16 flags a wave"
    return F * rpw + rpw + 1


@triton.constexpr_function
def _sflags_rows_rpw(R, NW):
    return (int(R) + int(NW) - 1) // int(NW)


@triton.constexpr_function
def _sflags_rows_constraints(NOUT):
    return ",".join(["=&s"] * int(NOUT) + ["s", "s", "s", "v"]) + ",~{scc}"


@triton.jit
def poll_rows_flags_scalar(flags, start, F: tl.constexpr, R: tl.constexpr, STRIDE: tl.constexpr, tag):
    """[CWQ] Spin until flag pairs ``start .. start + F - 1`` of every row ``0 .. R - 1`` (rows ``STRIDE`` pairs
    apart from ``flags``) carry ``tag``, on the scalar path (see :func:`poll_flags_scalar`). The caller's barrier
    then makes every wave's rows the CTA's."""
    NW: tl.constexpr = tlx.num_warps()
    RPW: tl.constexpr = _sflags_rows_rpw(R, NW)
    NOUT: tl.constexpr = _sflags_rows_nouts(F, R, NW)
    tid = lanes()
    args = (flags.to(tl.int64) + tl.zeros(tid.shape, tl.int64), start + tl.zeros(tid.shape, tl.int32),
            tag + tl.zeros(tid.shape, tl.int32), tid)
    asm_multi(_sflags_rows_asm(F, RPW, NW, R, STRIDE), _sflags_rows_constraints(NOUT), args, dtype=(tl.int32, ) * NOUT,
              is_pure=False, pack=1)


@triton.constexpr_function
def _pairs_per_thread(numel, num_warps):
    return max(1, numel // (64 * num_warps))


@triton.jit
def _poll_group(ptrs, tag, spin, SCOPE: tl.constexpr, PACK: tl.constexpr = None):
    """Spin until every pair at the pointer tensors ``ptrs`` (a tuple of 1 to 4 tensors of one shape, in one layout)
    carries ``tag``, in one round trip; return the tuple of their pairs. Each thread must hold ``numel / (64 *
    num_warps)`` distinct pairs of each tensor (the asm packs that many), unless ``PACK`` gives the registers a thread
    holds of each tensor (``_tlx.regs_per_thread`` of its layout: a layout that replicates elements across threads
    holds more): an asm instance packs ``P`` registers and ``tl.inline_asm_elementwise`` emits one instance, so one
    sequential round trip, per ``P`` registers. Waves whose ``spin`` is zero skip the loop."""
    tl.static_assert(SCOPE == "agent" or SCOPE == "system", "scope: agent or system")
    G: tl.constexpr = len(ptrs)
    P: tl.constexpr = _pairs_per_thread(ptrs[0].numel, tlx.num_warps()) if PACK is None else PACK
    # Compare with the zero-extended tag: a sign-extended tag never matches once the tag wraps past bit 31.
    tag64 = tag.to(tl.int64) & 0xFFFFFFFF
    args = ptrs + (tag64 + tl.zeros(ptrs[0].shape, tl.int64), spin + tl.zeros(ptrs[0].shape, tl.int32))
    out = asm_multi(_poll_asm(G, P, SCOPE), _poll_constraints(G, P), args, dtype=_poll_dtypes(G, P), is_pure=False,
                    pack=P)
    pairs = ()
    for k in tl.static_range(G):
        pairs += (out[k], )
    return pairs


@triton.jit
def _poll_group_pinned(ptrs, tag, spin, SCOPE: tl.constexpr, LAYOUT: tl.constexpr):
    """:func:`_poll_group` with every operand pinned to ``LAYOUT`` (a Gluon ``G`` or a linear layout) and the asm
    packing the layout's registers per thread: a poll of index tensors in a replicated layout (every wave polls its
    own copy), which the numel rule would mis-pack. Returns the tuple of pairs, pinned."""
    tl.static_assert(SCOPE == "agent" or SCOPE == "system", "scope: agent or system")
    G: tl.constexpr = len(ptrs)
    shape: tl.constexpr = ptrs[0].shape
    P: tl.constexpr = elems(LAYOUT, shape)
    tag64 = tag.to(tl.int64) & 0xFFFFFFFF
    args = ()
    for k in tl.static_range(G):
        args += (pin(ptrs[k], LAYOUT), )
    args += (pin(tag64 + tl.zeros(shape, tl.int64), LAYOUT), pin(spin + tl.zeros(shape, tl.int32), LAYOUT))
    out = asm_multi(_poll_asm(G, P, SCOPE), _poll_constraints(G, P), args, dtype=_poll_dtypes(G, P), is_pure=False,
                    pack=P)
    pairs = ()
    for k in tl.static_range(G):
        pairs += (pin(out[k], LAYOUT), )
    return pairs


# [CMB1] Two row groups of one region in one round trip, addressed from two uniform bases (SGPR pairs) and one 32-bit
# byte offset a pair (``global_load_dwordx2 v, voff, s[base]``): the second group's pointers are not held in VGPRs,
# so the asm needs P fewer 64-bit registers than a two-tensor ``_poll_asm`` (which spilled at rows 16).
@triton.constexpr_function
def _poll2off_asm(P, SCOPE):
    """Operands (pack = P): outputs pairs of group 0 ``$0..``, of group 1 ``$P..`` (=&v i64), tmp ``$2P`` (=&v i64),
    acc / saved EXEC ``$3P``, ``$3P+1`` (=&s i64), retries ``$4P`` (=&s i32); inputs offsets ``$5P..`` (v i32), base 0
    ``$6P`` (s i64), base 1 ``$7P`` (s i64), tag ``$8P`` (v i64), spin ``$9P`` (v i32). As :func:`_poll_asm`
    otherwise (one vmcnt wait, re-load only the pairs whose tag differs, trap after MAX_RETRIES)."""
    P = int(P)
    assert P >= 2
    p0 = [f"${j}" for j in range(P)]
    p1 = [f"${P + j}" for j in range(P)]
    tmp, acc, save, retries = f"${2 * P}", f"${3 * P}", f"${3 * P + 1}", f"${4 * P}"
    off = [f"${5 * P + j}" for j in range(P)]
    b0, b1, tag, spin = f"${6 * P}", f"${7 * P}", f"${8 * P}", f"${9 * P}"
    cache = _POLL_CACHE[SCOPE]
    pairs = [(p, o, b0) for p, o in zip(p0, off)] + [(p, o, b1) for p, o in zip(p1, off)]
    lines = [f"v_cmp_ne_u32 vcc, 0, {spin}", "s_cmp_eq_u64 vcc, 0", "s_cbranch_scc1 2f", f"s_mov_b32 {retries}, 0"]
    lines += [f"global_load_dwordx2 {p}, {o}, {b} {cache}" for p, o, b in pairs]
    lines += ["1:", "s_waitcnt vmcnt(0)", f"s_mov_b64 {acc}, 0"]
    for p, _, _ in pairs:
        lines += [f"v_lshrrev_b64 {tmp}, 32, {p}", f"v_cmp_ne_u64 vcc, {tag}, {tmp}", f"s_or_b64 {acc}, {acc}, vcc"]
    lines += [f"s_cmp_eq_u64 {acc}, 0", "s_cbranch_scc1 2f"]
    lines += [f"s_add_u32 {retries}, {retries}, 1", f"s_cmp_gt_u32 {retries}, {MAX_RETRIES}", "s_cbranch_scc1 3f",
              "s_sleep 1", f"s_mov_b64 {save}, exec"]
    for p, o, b in pairs:
        lines += [f"v_lshrrev_b64 {tmp}, 32, {p}", f"v_cmp_ne_u64 vcc, {tag}, {tmp}", f"s_and_b64 exec, {save}, vcc",
                  f"global_load_dwordx2 {p}, {o}, {b} {cache}", f"s_mov_b64 exec, {save}"]
    lines += ["s_branch 1b", "3:", "s_trap 2", "2:"]
    return "\n".join(lines)


@triton.constexpr_function
def _poll2off_constraints(P):
    P = int(P)
    outs = ["=&v"] * (2 * P) + ["=&v"] * P + ["=&s"] * P + ["=&s"] * P
    ins = ["v"] * P + ["s"] * P + ["s"] * P + ["v"] * P + ["v"] * P
    return ",".join(outs + ins) + ",~{vcc},~{scc}"


@triton.jit
def _poll2off_pinned(base0, base1, offs, tag, SCOPE: tl.constexpr, LAYOUT: tl.constexpr):
    """[CMB1] The pairs at byte offsets ``offs`` (int32, pinned to ``LAYOUT``) from the uniform addresses ``base0`` and
    ``base1`` (int64), in one round trip: two tensors of pairs."""
    tl.static_assert(SCOPE == "agent" or SCOPE == "system", "scope: agent or system")
    shape: tl.constexpr = offs.shape
    P: tl.constexpr = elems(LAYOUT, shape)
    tag64 = tag.to(tl.int64) & 0xFFFFFFFF
    z64 = tl.zeros(shape, tl.int64)
    args = (pin(offs, LAYOUT), pin(base0 + z64, LAYOUT), pin(base1 + z64, LAYOUT), pin(tag64 + z64, LAYOUT),
            pin(1 + tl.zeros(shape, tl.int32), LAYOUT))
    out = asm_multi(_poll2off_asm(P, SCOPE), _poll2off_constraints(P), args,
                    dtype=(tl.int64, tl.int64, tl.int64, tl.int64, tl.int32), is_pure=False, pack=P)
    return pin(out[0], LAYOUT), pin(out[1], LAYOUT)


@triton.jit
def _poll_n(ptrs, tag, spin, SCOPE: tl.constexpr, LAYOUT: tl.constexpr = None):
    """:func:`_poll_group` of one pointer tensor (:func:`_poll_group_pinned` if ``LAYOUT``); returns its pairs."""
    if LAYOUT is None:
        return _poll_group((ptrs, ), tag, spin, SCOPE)[0]
    else:
        return _poll_group_pinned((ptrs, ), tag, spin, SCOPE, LAYOUT)[0]


@triton.constexpr_function
def _joins(group_len, a, b):
    """Whether a tensor of shape ``b`` joins the round trip of a group of ``group_len`` tensors of shape ``a``."""
    return group_len < 4 and [int(x) for x in a] == [int(x) for x in b]


@triton.jit
def _poll_many(ptrs, tag, spin, SCOPE: tl.constexpr, PACKS: tl.constexpr = None):
    """The pairs of every pointer tensor of ``ptrs`` (a tuple). Each run of up to four consecutive tensors of one
    shape (pinned to one layout) is one asm, one round trip. ``tl.inline_asm_elementwise`` needs one shape for all of
    its operands, so tensors of different shapes poll in separate round trips, in order. ``PACKS`` (optional): each
    tensor's registers per thread, see :func:`_poll_group`."""
    pairs = ()
    group = (ptrs[0], )
    for k in tl.static_range(1, len(ptrs)):
        if _joins(len(group), group[0].shape, ptrs[k].shape):
            group += (ptrs[k], )
        else:
            pairs += _poll_group(group, tag, spin, SCOPE, _pack_of(PACKS, k - len(group)))
            group = (ptrs[k], )
    pairs += _poll_group(group, tag, spin, SCOPE, _pack_of(PACKS, len(ptrs) - len(group)))
    return pairs


@triton.constexpr_function
def _pack_of(packs, k):
    return None if packs is None else packs[k]


@triton.jit
def _payload(pairs):
    return (pairs & 0xFFFFFFFF).to(tl.int32)


@triton.jit
def poll(scratch, offsets, tag):
    """Spin until every pair at ``offsets`` carries ``tag``. Return the ``int32`` payloads in ``offsets``'s layout."""
    return _payload(_poll_n(scratch + offsets, tag, 1, "agent"))


@triton.jit
def poll_waves(scratch, offsets, tag, spin):
    """:func:`poll` by the waves whose ``spin`` (one value per thread, in ``lane_layout``) is non-zero. The other
    waves skip the loop, and their payloads are undefined."""
    return _payload(_poll_n(scratch + offsets, tag, spin, "agent"))


@triton.jit
def poll_many(scratch, offsets, tag):
    """:func:`poll` of a tuple of index tensors: one round trip per run of up to four tensors of one shape (pin
    them to one layout), see :func:`_poll_many`. Returns the tuple of their payloads."""
    ptrs = ()
    for k in tl.static_range(len(offsets)):
        ptrs += (scratch + offsets[k], )
    pairs = _poll_many(ptrs, tag, 1, "agent")
    payloads = ()
    for k in tl.static_range(len(offsets)):
        payloads += (_payload(pairs[k]), )
    return payloads


@triton.jit
def pre_poll(scratch, hints, tag):
    """Wave 0 spins on ``hints`` (one pair per producer, in ``lane_layout``), then the CTA waits at a barrier. A
    throttle only: :func:`poll` still checks every payload pair afterwards. Every thread must call it."""
    _pre_poll(scratch + hints, tag, "agent")


@triton.jit
def _pre_poll(ptrs, tag, SCOPE: tl.constexpr):
    spin = (lanes() < 64).to(tl.int32)
    _poll_n(ptrs, tag, spin, SCOPE)
    barrier()


# --- Zero-sentinel words ----------------------------------------------------------------------------------------------
# A word that would be all ones becomes another NaN pair first (``SENT_NAN``, FlyDSL's ``sent_word``): ``~w`` is then
# never 0. True zeros (0x00000000, -0 halves) encode as non-zero words, so they never read as "not arrived".
SENT_NAN = tl.constexpr(-4128832)  # 0xFFC0FFC0: a NaN in each BF16 half


@triton.jit
def zs_enc(w):
    """The zero-sentinel word of 32-bit ``w``: ``~w``, and ``~SENT_NAN`` for ``w`` all ones (never 0)."""
    w = w.to(tl.int32, bitcast=True)
    return (w ^ -1) + (w == -1).to(tl.int32) * (SENT_NAN ^ -1)


@triton.constexpr_function
def _zs_store_asm(P):
    """Store ``P`` words per thread under the thread's predicate, system scope. Operands (pack = P): outputs $0..
    (=&s i64; $0 holds the saved EXEC); inputs ptrs $P.., words $2P.., predicate $3P.. ($3P is used).

    One predicate for all ``P`` words: a caller with a mask that differs between a thread's words takes
    :func:`_zs_store_asm_each` (``EACH``); :func:`_zs_store_pinned` asserts it (a word left unstored hangs its
    reader's poll)."""
    P = int(P)
    lines = [f"v_cmp_ne_u32 vcc, 0, ${3 * P}", "s_and_saveexec_b64 $0, vcc", "s_cbranch_execz 1f"]
    lines += [f"global_store_dword ${P + k}, ${2 * P + k}, off sc0 sc1" for k in range(P)]
    lines += ["1:", "s_or_b64 exec, exec, $0"]
    return "\n".join(lines)


@triton.constexpr_function
def _zs_store_asm_each(P):
    """:func:`_zs_store_asm` with a predicate a word (``$3P + k`` for word ``k``, saved EXEC in ``$k``): for a
    ``mask`` that differs between a thread's words (``_zs_store_asm`` takes the first word's for all ``P``)."""
    P = int(P)
    lines = []
    for k in range(P):
        lines += [f"v_cmp_ne_u32 vcc, 0, ${3 * P + k}", f"s_and_saveexec_b64 ${k}, vcc", f"s_cbranch_execz {k + 1}f",
                  f"global_store_dword ${P + k}, ${2 * P + k}, off sc0 sc1", f"{k + 1}:", f"s_or_b64 exec, exec, ${k}"]
    return "\n".join(lines)


# A 16-byte store takes its data in 4 consecutive VGPRs, which an asm operand list cannot ask for: the run form
# copies a run's 4 words into these (clobbered) registers first.
_RUN4_REGS = (252, 253, 254, 255)


@triton.constexpr_function
def _run4(layout):
    """Whether ``layout``'s registers come in runs of 4 consecutive elements along its last dimension (register bases
    1 and 2 there): a thread's words ``4 q .. 4 q + 3`` are then 16 consecutive bytes at a row-major index."""
    rb = [list(b) for b in layout.reg_bases]
    d = len(layout.shape)
    unit = lambda k: [0] * (d - 1) + [k]
    return len(rb) >= 2 and rb[0] == unit(1) and rb[1] == unit(2)


@triton.constexpr_function
def _zs_store_asm_run4(P):
    """:func:`_zs_store_asm` of ``P`` words a thread in runs of 4 (``P % 4 == 0``): a run is one 16-byte store from
    its first word's address, under its first word's predicate (``$3P + 4 q``; saved EXEC in ``$q``). The caller's
    mask is one value across a run."""
    P = int(P)
    lo, hi = _RUN4_REGS[0], _RUN4_REGS[-1]
    lines = []
    for q in range(P // 4):
        k = 4 * q
        lines += [f"v_cmp_ne_u32 vcc, 0, ${3 * P + k}", f"s_and_saveexec_b64 ${q}, vcc", f"s_cbranch_execz {q + 1}f"]
        lines += [f"v_mov_b32 v{_RUN4_REGS[i]}, ${2 * P + k + i}" for i in range(4)]
        lines += [f"global_store_dwordx4 ${P + k}, v[{lo}:{hi}], off sc0 sc1", f"{q + 1}:", f"s_or_b64 exec, exec, ${q}"]
    return "\n".join(lines)


@triton.constexpr_function
def _zs_store_constraints(P, RUN4):
    c = _put_constraints(P)
    return c + "".join(f",~{{v{r}}}" for r in _RUN4_REGS) if RUN4 else c


@triton.jit
def _zs_store_pinned(ptrs, words, mask, LAYOUT: tl.constexpr, EACH: tl.constexpr = False, RUN4: tl.constexpr = False):
    """Store the int32 ``words`` at ``ptrs`` (int32 pointers) in layout ``LAYOUT``, the first copy of each value only
    (as :func:`_put_pinned`), at system scope. ``RUN4``: ``LAYOUT``'s registers come in runs of 4 along the last
    dimension, at 16 consecutive bytes each (the caller's addresses), and ``mask`` is one value across a run: one
    16-byte store a run (:func:`_zs_store_asm_run4`) instead of one store a word."""
    LIN: tl.constexpr = as_linear(LAYOUT, ptrs.shape)
    P: tl.constexpr = _elems_per_thread(LIN)
    tl.static_assert(not RUN4 or (P % 4 == 0 and _run4(LIN)), "RUN4 needs register runs of 4 along the last dim")
    LANE_DUP: tl.constexpr = _broadcast_mask(LIN.lane_bases)
    WARP_DUP: tl.constexpr = _broadcast_mask(LIN.warp_bases)
    tid = tlx.thread_id(0)
    owner = (((tid % 64) & LANE_DUP) | ((tid // 64) & WARP_DUP)) == 0
    tl.static_assert(EACH or RUN4 or mask is None or P == 1,
                     "a masked zero-sentinel store of several words a thread takes EACH=True (one predicate a word)")
    if mask is None:
        pred = owner.to(tl.int32)
    else:
        pred = pin((owner & mask).to(tl.int32), LAYOUT)
    asm_in_layout(_zs_store_asm_run4(P) if RUN4 else (_zs_store_asm_each(P) if EACH else _zs_store_asm(P)),
                  _zs_store_constraints(P, RUN4), [pin(ptrs, LAYOUT), pin(words, LAYOUT), pred], dtype=tl.int64,
                  is_pure=False, pack=P)


@triton.jit
def _zs_put2_pinned(ptrs, lo, hi, mask, LAYOUT: tl.constexpr):
    """Store the word pairs ``(lo, hi)`` (int32, in ``LAYOUT``) as zero-sentinel words at ``ptrs`` (int64 pointers to
    the ``lo`` word; ``hi`` is the next word), one ``global_store_dwordx2`` a pair at system scope: the tagged put's
    asm (:func:`_put_asm`) with ``zs_enc(hi) << 32 | zs_enc(lo)`` in place of ``tag << 32 | w``. The first copy of
    each value only (as :func:`_put_pinned`); one pair a thread, so ``mask`` is exact."""
    LIN: tl.constexpr = as_linear(LAYOUT, ptrs.shape)
    P: tl.constexpr = _elems_per_thread(LIN)
    tl.static_assert(mask is None or P == 1, "a masked zs pair put stores one pair a thread")
    LANE_DUP: tl.constexpr = _broadcast_mask(LIN.lane_bases)
    WARP_DUP: tl.constexpr = _broadcast_mask(LIN.warp_bases)
    pair = pin((zs_enc(hi).to(tl.int64) << 32) | (zs_enc(lo).to(tl.int64) & 0xFFFFFFFF), LAYOUT)
    tid = tlx.thread_id(0)
    owner = (((tid % 64) & LANE_DUP) | ((tid // 64) & WARP_DUP)) == 0
    if mask is None:
        pred = owner.to(tl.int32)
    else:
        pred = pin((owner & mask).to(tl.int32), LAYOUT)
    asm_in_layout(_put_asm(P, "sys", False), _put_constraints(P), [pin(ptrs, LAYOUT), pair, pred], dtype=tl.int64,
                  is_pure=False, pack=P)


@triton.constexpr_function
def _zs_poll_asm(P):
    """Spin until none of a thread's ``P`` words is 0, in one round trip, re-loading only the zero words. Operands
    (pack = P): outputs the words $0.. (=&v i32), then acc and the saved EXEC (=&s i64: two outputs when P == 1,
    else two of one output's P registers), then retries (=&s i32); inputs the pointers. Traps after
    ``MAX_RETRIES`` retries."""
    P = int(P)
    words = [f"${k}" for k in range(P)]
    acc, save = f"${P}", f"${P + 1}"
    retries = f"${P + 2}" if P == 1 else f"${2 * P}"
    first = P + 3 if P == 1 else 3 * P
    ptrs = [f"${first + k}" for k in range(P)]
    lines = [f"s_mov_b32 {retries}, 0"]
    lines += [f"global_load_dword {w}, {a}, off sc0 sc1" for w, a in zip(words, ptrs)]
    lines += ["1:", "s_waitcnt vmcnt(0)", f"s_mov_b64 {acc}, 0"]
    for w in words:
        lines += [f"v_cmp_eq_u32 vcc, 0, {w}", f"s_or_b64 {acc}, {acc}, vcc"]
    lines += [f"s_cmp_eq_u64 {acc}, 0", "s_cbranch_scc1 2f"]
    lines += [
        f"s_add_u32 {retries}, {retries}, 1",
        f"s_cmp_gt_u32 {retries}, {MAX_RETRIES}",
        "s_cbranch_scc1 3f",
        "s_sleep 1",
        f"s_mov_b64 {save}, exec",
    ]
    for w, a in zip(words, ptrs):
        lines += [
            f"v_cmp_eq_u32 vcc, 0, {w}",
            f"s_and_b64 exec, {save}, vcc",
            f"global_load_dword {w}, {a}, off sc0 sc1",
            f"s_mov_b64 exec, {save}",
        ]
    lines += ["s_branch 1b", "3:", "s_trap 2", "2:"]
    return "\n".join(lines)


@triton.constexpr_function
def _zs_poll_constraints(P):
    P = int(P)
    if P == 1:
        return "=&v,=&s,=&s,=&s,v,~{vcc},~{scc}"
    return ",".join(["=&v"] * P + ["=&s"] * P + ["=&s"] * P + ["v"] * P) + ",~{vcc},~{scc}"


@triton.constexpr_function
def _zs_poll_dtypes(P):
    return (tl.int32, tl.int64, tl.int64, tl.int32) if int(P) == 1 else (tl.int32, tl.int64, tl.int32)


@triton.jit
def _zs_poll_pinned(ptrs, LAYOUT: tl.constexpr):
    """The words at ``ptrs`` (int32 pointers, in ``LAYOUT``) once none is 0, decoded (``~word``)."""
    P: tl.constexpr = elems(LAYOUT, ptrs.shape)
    out = asm_multi(_zs_poll_asm(P), _zs_poll_constraints(P), [pin(ptrs, LAYOUT)], dtype=_zs_poll_dtypes(P),
                    is_pure=False, pack=P)
    return pin(out[0], LAYOUT) ^ -1


# [CZ2] _poll2off_asm's two row groups for zero-sentinel words: one global_load_dword a word from two uniform bases.
@triton.constexpr_function
def _zs_poll2off_asm(P):
    """Spin until none of a thread's ``2 P`` words (``P`` from base 0, ``P`` from base 1, at the same byte offsets) is
    0, in one round trip, re-loading only the zero words. Operands (pack = P): outputs words of group 0 ``$0..``, of
    group 1 ``$P..`` (=&v i32), acc / saved EXEC ``$2P``, ``$2P+1`` (=&s i64), retries ``$3P`` (=&s i32); inputs
    offsets ``$4P..`` (v i32), base 0 ``$5P`` (s i64), base 1 ``$6P`` (s i64). Traps after ``MAX_RETRIES`` retries."""
    P = int(P)
    assert P >= 2
    w0 = [f"${j}" for j in range(P)]
    w1 = [f"${P + j}" for j in range(P)]
    acc, save, retries = f"${2 * P}", f"${2 * P + 1}", f"${3 * P}"
    off = [f"${4 * P + j}" for j in range(P)]
    b0, b1 = f"${5 * P}", f"${6 * P}"
    words = [(w, o, b0) for w, o in zip(w0, off)] + [(w, o, b1) for w, o in zip(w1, off)]
    lines = [f"s_mov_b32 {retries}, 0"]
    lines += [f"global_load_dword {w}, {o}, {b} sc0 sc1" for w, o, b in words]
    lines += ["1:", "s_waitcnt vmcnt(0)", f"s_mov_b64 {acc}, 0"]
    for w, _, _ in words:
        lines += [f"v_cmp_eq_u32 vcc, 0, {w}", f"s_or_b64 {acc}, {acc}, vcc"]
    lines += [f"s_cmp_eq_u64 {acc}, 0", "s_cbranch_scc1 2f"]
    lines += [f"s_add_u32 {retries}, {retries}, 1", f"s_cmp_gt_u32 {retries}, {MAX_RETRIES}", "s_cbranch_scc1 3f",
              "s_sleep 1", f"s_mov_b64 {save}, exec"]
    for w, o, b in words:
        lines += [f"v_cmp_eq_u32 vcc, 0, {w}", f"s_and_b64 exec, {save}, vcc",
                  f"global_load_dword {w}, {o}, {b} sc0 sc1", f"s_mov_b64 exec, {save}"]
    lines += ["s_branch 1b", "3:", "s_trap 2", "2:"]
    return "\n".join(lines)


@triton.constexpr_function
def _zs_poll2off_constraints(P):
    P = int(P)
    outs = ["=&v"] * (2 * P) + ["=&s"] * P + ["=&s"] * P
    ins = ["v"] * P + ["s"] * P + ["s"] * P
    return ",".join(outs + ins) + ",~{vcc},~{scc}"


@triton.jit
def _zs_poll2off_pinned(base0, base1, offs, LAYOUT: tl.constexpr):
    """[CZ2] The zero-sentinel words at byte offsets ``offs`` (int32, pinned to ``LAYOUT``) from the uniform addresses
    ``base0`` and ``base1`` (int64) once none is 0, in one round trip, decoded (``~word``): two tensors."""
    shape: tl.constexpr = offs.shape
    P: tl.constexpr = elems(LAYOUT, shape)
    z64 = tl.zeros(shape, tl.int64)
    args = (pin(offs, LAYOUT), pin(base0 + z64, LAYOUT), pin(base1 + z64, LAYOUT))
    out = asm_multi(_zs_poll2off_asm(P), _zs_poll2off_constraints(P), args,
                    dtype=(tl.int32, tl.int32, tl.int64, tl.int32), is_pure=False, pack=P)
    return pin(out[0], LAYOUT) ^ -1, pin(out[1], LAYOUT) ^ -1


# [UPX4] _zs_poll2off_asm with each thread's words in quads of 4 consecutive words: one global_load_dwordx4 a quad.
UPX4_V0 = 8  # first VGPR of the asm's words (v[8 : 8 + 2 P]); even, so every quad is an aligned 128-bit tuple


@triton.constexpr_function
def _zs_poll2off_x4_asm(P):
    """[UPX4] Spin until none of a thread's ``2 P`` words is 0, its words as ``P // 4`` quads of 4 consecutive words
    a group (group 1 at the same byte offsets from base 1): one ``global_load_dwordx4`` a quad, a lane re-loading only
    its quads with a word still 0 (no CTA reduce, no barrier). Operands (pack = P): outputs words of group 0 ``$0..``,
    of group 1 ``$P..`` (in VGPRs ``v[UPX4_V0 ..]``), acc / saved EXEC / quad mask ``$2P..$2P+2`` (=&s i64), retries
    ``$3P`` (=&s i32); inputs offsets ``$4P..`` (v i32, a quad's first word's used), base 0 ``$5P``, base 1 ``$6P``
    (s i64). Traps after ``MAX_RETRIES`` retries."""
    P = int(P)
    assert P % 4 == 0 and P >= 4
    acc, save, qm, retries = f"${2 * P}", f"${2 * P + 1}", f"${2 * P + 2}", f"${3 * P}"
    b0, b1 = f"${5 * P}", f"${6 * P}"
    quads = []  # (tuple, words, offset, base)
    for g, b in ((0, b0), (1, b1)):
        for q in range(P // 4):
            v = UPX4_V0 + g * P + 4 * q
            quads.append((f"v[{v}:{v + 3}]", [f"v{v + k}" for k in range(4)], f"${4 * P + 4 * q}", b))
    lines = [f"s_mov_b32 {retries}, 0"]
    lines += [f"global_load_dwordx4 {t}, {o}, {b} sc0 sc1" for t, _, o, b in quads]
    lines += ["1:", "s_waitcnt vmcnt(0)", f"s_mov_b64 {acc}, 0"]
    for _, ws, _, _ in quads:
        for w in ws:
            lines += [f"v_cmp_eq_u32 vcc, 0, {w}", f"s_or_b64 {acc}, {acc}, vcc"]
    lines += [f"s_cmp_eq_u64 {acc}, 0", "s_cbranch_scc1 2f"]
    lines += [f"s_add_u32 {retries}, {retries}, 1", f"s_cmp_gt_u32 {retries}, {MAX_RETRIES}", "s_cbranch_scc1 3f",
              "s_sleep 1", f"s_mov_b64 {save}, exec"]
    for t, ws, o, b in quads:
        lines += [f"s_mov_b64 {qm}, 0"]
        for w in ws:
            lines += [f"v_cmp_eq_u32 vcc, 0, {w}", f"s_or_b64 {qm}, {qm}, vcc"]
        lines += [f"s_and_b64 exec, {save}, {qm}", f"global_load_dwordx4 {t}, {o}, {b} sc0 sc1",
                  f"s_mov_b64 exec, {save}"]
    lines += ["s_branch 1b", "3:", "s_trap 2", "2:"]
    return "\n".join(lines)


@triton.constexpr_function
def _zs_poll2off_x4_constraints(P):
    P = int(P)
    outs = [f"=&{{v{UPX4_V0 + j}}}" for j in range(2 * P)] + ["=&s"] * P + ["=&s"] * P
    ins = ["v"] * P + ["s"] * P + ["s"] * P
    return ",".join(outs + ins) + ",~{vcc},~{scc}"


@triton.jit
def _zs_poll2off_x4_pinned(base0, base1, offs, LAYOUT: tl.constexpr):
    """[UPX4] :func:`_zs_poll2off_pinned` with dwordx4 loads: ``LAYOUT`` gives a thread quads of 4 consecutive words
    (16-byte aligned byte offsets ``offs``)."""
    shape: tl.constexpr = offs.shape
    P: tl.constexpr = elems(LAYOUT, shape)
    z64 = tl.zeros(shape, tl.int64)
    args = (pin(offs, LAYOUT), pin(base0 + z64, LAYOUT), pin(base1 + z64, LAYOUT))
    out = asm_multi(_zs_poll2off_x4_asm(P), _zs_poll2off_x4_constraints(P), args,
                    dtype=(tl.int32, tl.int32, tl.int64, tl.int32), is_pure=False, pack=P)
    return pin(out[0], LAYOUT) ^ -1, pin(out[1], LAYOUT) ^ -1


@triton.constexpr_function
def _zs_pre_poll_asm():
    """[CZ2] Spin until the thread's word is not 0, on the lanes whose spin operand is non-zero only (EXEC is
    narrowed to them; the others skip the loads and the waits), re-loading only the zero words. Operands: outputs
    the word $0 (=&v i32), the saved EXEC $1 (=&s i64), retries $2 (=&s i32); inputs the pointer $3, spin $4.
    Traps after ``MAX_RETRIES`` retries."""
    return "\n".join([
        "s_mov_b32 $2, 0",
        "s_mov_b64 $1, exec",
        "v_cmp_ne_u32 vcc, 0, $4",
        "s_and_b64 exec, exec, vcc",
        "s_cbranch_execz 2f",
        "global_load_dword $0, $3, off sc0 sc1",
        "1:",
        "s_waitcnt vmcnt(0)",
        "v_cmp_eq_u32 vcc, 0, $0",
        "s_cmp_eq_u64 vcc, 0",
        "s_cbranch_scc1 2f",
        "s_add_u32 $2, $2, 1",
        f"s_cmp_gt_u32 $2, {MAX_RETRIES}",
        "s_cbranch_scc1 3f",
        "s_sleep 1",
        "s_mov_b64 exec, vcc",
        "global_load_dword $0, $3, off sc0 sc1",
        "s_branch 1b",
        "3:",
        "s_trap 2",
        "2:",
        "s_mov_b64 exec, $1",
    ])


@triton.jit
def _zs_pre_poll(ptrs, spin, LAYOUT: tl.constexpr):
    """[CZ2] Wave(s) with ``spin`` set spin on the zero-sentinel words at ``ptrs`` (one a thread, in ``LAYOUT``), then
    the CTA meets at a barrier. A throttle only: the wide poll after it still checks every word."""
    asm_multi(_zs_pre_poll_asm(), "=&v,=&s,=&s,v,v,~{vcc},~{scc}", [pin(ptrs, LAYOUT), pin(spin, LAYOUT)],
              dtype=(tl.int32, tl.int64, tl.int32), is_pure=False, pack=1)
    barrier()


@triton.constexpr_function
def _bcast_reps(layout, shape, DIM):
    """The registers of a thread in ``layout`` (over ``shape``) whose element is first along every dimension but
    ``DIM``'s register bases: a value constant along ``DIM`` is distinct only in these (the others copy them). Each
    register basis must step along ``DIM`` alone or not at all."""
    lin = as_linear(layout, shape)
    rb = [[int(x) for x in b] for b in lin.reg_bases]
    along = [i for i, b in enumerate(rb) if b[int(DIM)] != 0]
    assert all(sum(1 for x in rb[i] if x != 0) == 1 for i in along), "a register basis mixes DIM with another dim"
    mask = sum(1 << i for i in along)
    return tuple(k & ~mask for k in range(1 << len(rb)))


@triton.constexpr_function
def _zs_pairs_poll_asm(P, REP, SCOPE):
    """One spin over ``P`` zero-sentinel words and ``P`` tagged pairs a thread, in one round trip: every load issues
    before one ``vmcnt`` wait, and a retry re-loads only the zero words and the pairs whose tag differs. Pair ``k``
    loads only where ``REP[k] == k`` (the pair index is constant along a broadcast dimension: the copies ``k`` take
    pair ``REP[k]``'s value at the end, a 64-bit move). Traps after ``MAX_RETRIES`` retries.

    Operands (pack = P): outputs the words $0.. (=&v i32), the pairs $P.. (=&v i64), then ``_zs_pairs_aux(P)``
    outputs of i64 whose registers $2P.. hold tmp (=&v), acc and the saved EXEC (=&s) and the rest unused (=&s), then
    retries (=&s i32; the first of one output's P registers); inputs the word pointers, the pair pointers and the tag
    (v i64)."""
    P = int(P)
    A = _zs_pairs_aux(P)
    REP = [int(r) for r in REP]
    cache = _POLL_CACHE[SCOPE]
    words = [f"${k}" for k in range(P)]
    pairs = [f"${P + k}" for k in range(P)]
    tmp, acc, save, retries = f"${2 * P}", f"${2 * P + 1}", f"${2 * P + 2}", f"${(2 + A) * P}"
    i = (3 + A) * P
    wptrs = [f"${i + k}" for k in range(P)]
    pptrs = [f"${i + P + k}" for k in range(P)]
    tags = [f"${i + 2 * P + k}" for k in range(P)]
    reps = [k for k in range(P) if REP[k] == k]
    lines = [f"s_mov_b32 {retries}, 0"]
    lines += [f"global_load_dword {w}, {a}, off sc0 sc1" for w, a in zip(words, wptrs)]
    lines += [f"global_load_dwordx2 {pairs[k]}, {pptrs[k]}, off {cache}" for k in reps]
    lines += ["1:", "s_waitcnt vmcnt(0)", f"s_mov_b64 {acc}, 0"]
    for w in words:
        lines += [f"v_cmp_eq_u32 vcc, 0, {w}", f"s_or_b64 {acc}, {acc}, vcc"]
    for k in reps:
        lines += [f"v_lshrrev_b64 {tmp}, 32, {pairs[k]}", f"v_cmp_ne_u64 vcc, {tags[k]}, {tmp}",
                  f"s_or_b64 {acc}, {acc}, vcc"]
    lines += [f"s_cmp_eq_u64 {acc}, 0", "s_cbranch_scc1 2f"]
    lines += [
        f"s_add_u32 {retries}, {retries}, 1",
        f"s_cmp_gt_u32 {retries}, {MAX_RETRIES}",
        "s_cbranch_scc1 3f",
        "s_sleep 1",
        f"s_mov_b64 {save}, exec",
    ]
    for w, a in zip(words, wptrs):
        lines += [
            f"v_cmp_eq_u32 vcc, 0, {w}",
            f"s_and_b64 exec, {save}, vcc",
            f"global_load_dword {w}, {a}, off sc0 sc1",
            f"s_mov_b64 exec, {save}",
        ]
    for k in reps:
        lines += [
            f"v_lshrrev_b64 {tmp}, 32, {pairs[k]}",
            f"v_cmp_ne_u64 vcc, {tags[k]}, {tmp}",
            f"s_and_b64 exec, {save}, vcc",
            f"global_load_dwordx2 {pairs[k]}, {pptrs[k]}, off {cache}",
            f"s_mov_b64 exec, {save}",
        ]
    lines += ["s_branch 1b", "3:", "s_trap 2", "2:"]
    lines += [f"v_lshrrev_b64 {pairs[k]}, 0, {pairs[REP[k]]}" for k in range(P) if REP[k] != k]
    return "\n".join(lines)


@triton.constexpr_function
def _zs_pairs_poll2_asm(P, REP, SCOPE):
    """[MGP] :func:`_zs_pairs_poll_asm` of two groups (two heads' words and pairs, one shape and layout) in one spin,
    one round trip: every load of both groups issues before one ``vmcnt`` wait, and a retry re-loads only the words and
    pairs still missing. The same lines as :func:`_zs_pairs_poll_asm` over ``2 P`` words and ``2 P`` pairs.

    Operands (pack = P): outputs the words of group 0 then 1 $0.. (=&v i32, 2 tensors), the pairs $2P.. (=&v i64,
    2 tensors), then ``_zs_pairs_aux(P)`` i64 outputs whose registers $4P.. hold tmp (=&v), acc and the saved EXEC
    (=&s), then retries (=&s i32); inputs the word pointers (2 tensors), the pair pointers (2) and the tag (2 copies)."""
    P = int(P)
    A = _zs_pairs_aux(P)
    REP = [int(r) for r in REP] + [int(r) + P for r in REP]
    Q = 2 * P
    cache = _POLL_CACHE[SCOPE]
    words = [f"${k}" for k in range(Q)]
    pairs = [f"${Q + k}" for k in range(Q)]
    tmp, acc, save, retries = f"${2 * Q}", f"${2 * Q + 1}", f"${2 * Q + 2}", f"${2 * Q + A * P}"
    i = 2 * Q + (A + 1) * P
    wptrs = [f"${i + k}" for k in range(Q)]
    pptrs = [f"${i + Q + k}" for k in range(Q)]
    tags = [f"${i + 2 * Q + k}" for k in range(Q)]
    reps = [k for k in range(Q) if REP[k] == k]
    lines = [f"s_mov_b32 {retries}, 0"]
    lines += [f"global_load_dword {w}, {a}, off sc0 sc1" for w, a in zip(words, wptrs)]
    lines += [f"global_load_dwordx2 {pairs[k]}, {pptrs[k]}, off {cache}" for k in reps]
    lines += ["1:", "s_waitcnt vmcnt(0)", f"s_mov_b64 {acc}, 0"]
    for w in words:
        lines += [f"v_cmp_eq_u32 vcc, 0, {w}", f"s_or_b64 {acc}, {acc}, vcc"]
    for k in reps:
        lines += [f"v_lshrrev_b64 {tmp}, 32, {pairs[k]}", f"v_cmp_ne_u64 vcc, {tags[k]}, {tmp}",
                  f"s_or_b64 {acc}, {acc}, vcc"]
    lines += [f"s_cmp_eq_u64 {acc}, 0", "s_cbranch_scc1 2f"]
    lines += [
        f"s_add_u32 {retries}, {retries}, 1",
        f"s_cmp_gt_u32 {retries}, {MAX_RETRIES}",
        "s_cbranch_scc1 3f",
        "s_sleep 1",
        f"s_mov_b64 {save}, exec",
    ]
    for w, a in zip(words, wptrs):
        lines += [
            f"v_cmp_eq_u32 vcc, 0, {w}",
            f"s_and_b64 exec, {save}, vcc",
            f"global_load_dword {w}, {a}, off sc0 sc1",
            f"s_mov_b64 exec, {save}",
        ]
    for k in reps:
        lines += [
            f"v_lshrrev_b64 {tmp}, 32, {pairs[k]}",
            f"v_cmp_ne_u64 vcc, {tags[k]}, {tmp}",
            f"s_and_b64 exec, {save}, vcc",
            f"global_load_dwordx2 {pairs[k]}, {pptrs[k]}, off {cache}",
            f"s_mov_b64 exec, {save}",
        ]
    lines += ["s_branch 1b", "3:", "s_trap 2", "2:"]
    lines += [f"v_lshrrev_b64 {pairs[k]}, 0, {pairs[REP[k]]}" for k in range(Q) if REP[k] != k]
    return "\n".join(lines)


@triton.constexpr_function
def _zs_pairs_poll2_constraints(P):
    P = int(P)
    A = _zs_pairs_aux(P)
    outs = ["=&v"] * (4 * P) + ["=&v"] + ["=&s"] * (A * P - 1) + ["=&s"] * P
    return ",".join(outs + ["v"] * (6 * P)) + ",~{vcc},~{scc}"


@triton.constexpr_function
def _zs_pairs_poll2_dtypes(P):
    return (tl.int32, tl.int32, tl.int64, tl.int64) + (tl.int64, ) * _zs_pairs_aux(P) + (tl.int32, )


@triton.jit
def _zs_pairs_poll2_pinned(word_ptrs0, word_ptrs1, pair_ptrs0, pair_ptrs1, tag, SCOPE: tl.constexpr,
                           LAYOUT: tl.constexpr, DIM: tl.constexpr):
    """[MGP] :func:`_zs_pairs_poll_pinned` of two groups in one spin (:func:`_zs_pairs_poll2_asm`). Returns (group 0's
    words decoded, group 1's, group 0's payloads, group 1's)."""
    shape: tl.constexpr = word_ptrs0.shape
    P: tl.constexpr = elems(LAYOUT, shape)
    REP: tl.constexpr = _bcast_reps(LAYOUT, shape, DIM)
    tag64 = pin((tag.to(tl.int64) & 0xFFFFFFFF) + tl.zeros(shape, tl.int64), LAYOUT)
    out = asm_multi(_zs_pairs_poll2_asm(P, REP, SCOPE), _zs_pairs_poll2_constraints(P),
                    [pin(word_ptrs0, LAYOUT), pin(word_ptrs1, LAYOUT), pin(pair_ptrs0, LAYOUT),
                     pin(pair_ptrs1, LAYOUT), tag64, tag64],
                    dtype=_zs_pairs_poll2_dtypes(P), is_pure=False, pack=P)
    return (pin(out[0], LAYOUT) ^ -1, pin(out[1], LAYOUT) ^ -1, _payload(pin(out[2], LAYOUT)),
            _payload(pin(out[3], LAYOUT)))


@triton.constexpr_function
def _zs_pairs_aux(P):
    """The i64 outputs that hold :func:`_zs_pairs_poll_asm`'s tmp, acc and saved EXEC (3 registers, P an output)."""
    return -(-3 // int(P))


@triton.constexpr_function
def _zs_pairs_poll_constraints(P):
    P = int(P)
    A = _zs_pairs_aux(P)
    outs = ["=&v"] * P + ["=&v"] * P + ["=&v"] + ["=&s"] * (A * P - 1) + ["=&s"] * P
    return ",".join(outs + ["v"] * (3 * P)) + ",~{vcc},~{scc}"


@triton.constexpr_function
def _zs_pairs_poll_dtypes(P):
    return (tl.int32, tl.int64) + (tl.int64, ) * _zs_pairs_aux(P) + (tl.int32, )


@triton.jit
def _zs_pairs_poll_pinned(word_ptrs, pair_ptrs, tag, SCOPE: tl.constexpr, LAYOUT: tl.constexpr, DIM: tl.constexpr):
    """:func:`_zs_poll_pinned` of the zero-sentinel words at ``word_ptrs`` and, in the same round trip, the poll of
    the tagged pairs at ``pair_ptrs`` (constant along dimension ``DIM``: a pair loads once a thread). Both in
    ``LAYOUT``, one shape. Returns (the words decoded, the pairs' payloads)."""
    shape: tl.constexpr = word_ptrs.shape
    P: tl.constexpr = elems(LAYOUT, shape)
    REP: tl.constexpr = _bcast_reps(LAYOUT, shape, DIM)
    tag64 = tag.to(tl.int64) & 0xFFFFFFFF
    out = asm_multi(_zs_pairs_poll_asm(P, REP, SCOPE), _zs_pairs_poll_constraints(P),
                    [pin(word_ptrs, LAYOUT), pin(pair_ptrs, LAYOUT), pin(tag64 + tl.zeros(shape, tl.int64), LAYOUT)],
                    dtype=_zs_pairs_poll_dtypes(P), is_pure=False, pack=P)
    return pin(out[0], LAYOUT) ^ -1, _payload(pin(out[1], LAYOUT))


@triton.constexpr_function
def _peer_layout(world, num_warps):
    return blocked([world], [64], [num_warps], [0])


@aggregate
class Peers:
    """A rank's view of the other ranks of a plan of ``world`` > 1.

    The mailbox buffer sits on a symmetric heap, so a region has the same offset on every rank. ``deltas`` holds, for
    every rank, its heap base minus this rank's (read once a launch), so a put to another rank needs no load.
    ``parity`` (0 or 1) selects this launch's copy of every peer region: it must alternate from launch to launch.
    """

    deltas: tl.tensor
    rank: tl.constexpr
    parity: tl.tensor
    BOU: tl.constexpr  # [BOU] 0: ``deltas`` holds the deltas; W > 0: ``deltas`` is the group's int64 [W] bases pointer

    @triton.constexpr_function
    def __init__(self, deltas, rank, parity, BOU=0):
        self.deltas = deltas
        self.rank = tl.constexpr(rank)
        self.parity = parity
        self.BOU = tl.constexpr(BOU)

    @triton.jit
    def _delta(self, peer):
        if self.BOU:
            W1: tl.constexpr = self.BOU
            d = bou_deltas(self.deltas, self.rank, W1)
            i1 = pin(tl.arange(0, W1), _peer_layout(W1, tlx.num_warps()))
            out = tl.sum(tl.where(i1 == peer, d, 0), axis=0)
        else:
            W: tl.constexpr = self.deltas.shape[0]
            i = pin(tl.arange(0, W), _peer_layout(W, tlx.num_warps()))
            out = tl.sum(tl.where(i == peer, self.deltas, 0), axis=0)
        return out

    @triton.jit
    def translate(self, ptrs, peer):
        """``ptrs`` (on this rank's heap) as seen on rank ``peer``'s heap."""
        return (ptrs.to(tl.int64) + self._delta(peer)).to(ptrs.dtype)

    @triton.jit
    def translate_lanes(self, ptrs, peers):
        """``ptrs`` (on this rank's heap), each as seen on the rank in ``peers`` (a tensor like ``ptrs``; values past
        the group map to the last rank)."""
        if self.BOU:
            # [BOU] one load of the W bases for the W deltas
            W1: tl.constexpr = self.BOU
            d = bou_deltas(self.deltas, self.rank, W1)
            i1 = pin(tl.arange(0, W1), _peer_layout(W1, tlx.num_warps()))
            delta1 = tl.zeros(ptrs.shape, tl.int64)
            for p1 in tl.static_range(W1):
                delta1 = where_in_layout(tl.minimum(peers, W1 - 1) == p1, tl.sum(tl.where(i1 == p1, d, 0), axis=0),
                                         delta1)
            out = (ptrs.to(tl.int64) + delta1).to(ptrs.dtype)
        else:
            W: tl.constexpr = self.deltas.shape[0]
            delta = tl.zeros(ptrs.shape, tl.int64)
            for p in tl.static_range(W):
                delta = where_in_layout(tl.minimum(peers, W - 1) == p, self._delta(p), delta)
            out = (ptrs.to(tl.int64) + delta).to(ptrs.dtype)
        return out


# [BOU] TLX_BOU=1: past 8 rows on a sliding layer the entry's 16 SGPRs of bases spilled (16 slots, read
# once each where a stage translates a peer address). With BOU the Peers hold the bases pointer, and each translation
# loads the W bases at its use (one non-pure asm: W s_load_dwordx2 through the scalar cache, one lgkmcnt wait), then
# forms the same deltas (b - b[rank]) as load_peers. Same values: exact.
@triton.constexpr_function
def _bou_asm(W):
    W = int(W)
    return "\n".join([f"s_load_dwordx2 ${k}, ${W}, {8 * k}" for k in range(W)] + ["s_waitcnt lgkmcnt(0)"])


@triton.constexpr_function
def _bou_constraints(W):
    return ",".join(["=&s"] * int(W) + ["s"])


@triton.constexpr_function
def _bou_dtypes(W):
    return (tl.int64, ) * int(W)


@triton.jit
def bou_deltas(bases, rank: tl.constexpr, W: tl.constexpr):
    """[BOU] load_peers' deltas from the bases, loaded here."""
    v = tl.inline_asm_elementwise(_bou_asm(W), _bou_constraints(W), [bases.to(tl.int64)], dtype=_bou_dtypes(W),
                                  is_pure=False, pack=1)
    i = pin(tl.arange(0, W), _peer_layout(W, tlx.num_warps()))
    b = tl.zeros([W], tl.int64)
    for k in tl.static_range(W):
        b = where_in_layout(i == k, v[k], b)
    return b - v[rank]


@triton.jit
def load_peers(bases, rank: tl.constexpr, parity, WORLD: tl.constexpr, BOU: tl.constexpr = False):
    """:class:`Peers` from the ``int64 [WORLD]`` heap bases of the group (``BOU``: loaded at each use)."""
    # Every thread holds all WORLD bases, loaded as scalars. The buffer-op conversion would turn a tensor load of the
    # bases into per-lane buffer loads, the translated pointers would then live in VGPRs, and every buffer store to a
    # peer would need a readfirstlane loop over the lanes' bases. The scalar loads keep the deltas, and the translated
    # bases, in SGPRs.
    if BOU:
        out = Peers(bases, rank, parity, WORLD)
    else:
        i = pin(tl.arange(0, WORLD), _peer_layout(WORLD, tlx.num_warps()))
        b = tl.zeros([WORLD], tl.int64)
        for k in tl.static_range(WORLD):
            b = where_in_layout(i == k, tl.load(bases + k), b)
        out = Peers(b - tl.load(bases + rank), rank, parity)
    return out


@triton.constexpr_function
def _scope(plan, region):
    return "system" if plan.plan.is_peer(region) else "agent"


@triton.constexpr_function
def _scopes(plan, regions):
    """A poll of several tensors that includes a peer region is system scope for every tensor."""
    return "system" if any(plan.plan.is_peer(region) for region in regions) else "agent"


@triton.constexpr_function
def _put_scope(plan, region):
    return "sys" if plan.plan.is_peer(region) else "gpu"


# ``plan`` below is a ``PlanKey`` (see plan.py).
@aggregate
class Mailbox:
    """A launch's mailbox buffer, tag and plan, and its view of the other ranks.

    A caller addresses a region by name, with pair indices relative to the region's row 0. :meth:`row` gives the
    view of another row, so a stage written for one row serves any row through that view.
    """

    scratch: tl.tensor
    tag: tl.tensor
    plan: tl.constexpr
    peers: Peers | tl.constexpr

    @triton.constexpr_function
    def __init__(self, scratch, tag, plan, peers=None):
        self.scratch = scratch
        self.tag = tag
        self.plan = tl.constexpr(plan)
        self.peers = tl.constexpr(None) if peers is None else peers

    @tl.core.builtin
    def row_offset(self, row, _semantic=None):
        """Pair offset of row ``row``'s copy of every region. Rows past the launch's rows map to its last row, which
        a poll may read. A put must mask them.

        A builtin, so its two ops are emitted in the caller, in ``row``'s layout: uTLX keys a ``@triton.jit``
        helper's specialization on shape and dtype only, so a jit ``row_offset`` called on two layouts of one shape
        would put the second caller's rows in the first's layout."""
        key = tl.core._unwrap_if_constexpr(self.plan)
        last = tl.minimum(row, key.plan.rows - 1, _semantic=_semantic)
        return last.__mul__(key.plan.row_pairs, _semantic=_semantic)

    @triton.jit
    def row(self, row):
        """This mailbox as seen by row ``row``: every region index addresses that row's copy of the region."""
        return Mailbox(self.scratch + row * schedule.row_pairs(self.plan), self.tag, self.plan, self.peers)

    @triton.jit
    def _base(self, region: tl.constexpr):
        """Pair offset of ``region`` in this launch: its copy by parity for a peer region."""
        if schedule.is_peer(self.plan, region):
            return schedule.region(self.plan, region) + self.peers.parity * schedule.peer_copy(self.plan, region)
        else:
            return schedule.region(self.plan, region)

    @triton.jit
    def put(self, region: tl.constexpr, index, payload, mask=None):
        """Publish ``payload`` at ``index`` of this rank's copy of ``region``."""
        _put(self.scratch + self._base(region) + index, payload, self.tag, mask, _put_scope(self.plan, region))

    @triton.jit
    def put_pinned(self, region: tl.constexpr, index, payload, LAYOUT: tl.constexpr, mask=None,
                   EACH: tl.constexpr = False):
        """:meth:`put` of ``index`` / ``payload`` that are in layout ``LAYOUT``, stored in that layout (see
        ``_put_pinned``): a put of a value in the layout a reduction left it in."""
        _put_pinned(self.scratch + self._base(region) + index, payload, self.tag, mask, _put_scope(self.plan, region),
                    LAYOUT, EACH)

    @triton.jit
    def put_peer(self, region: tl.constexpr, peer, index, payload, mask=None):
        """Publish ``payload`` at ``index`` of rank ``peer``'s copy of peer region ``region`` (a system-scope store;
        ``peer`` may be this rank)."""
        tl.static_assert(schedule.is_peer(self.plan, region), "put_peer needs a peer region")
        ptrs = self.peers.translate(self.scratch + self._base(region) + index, peer)
        _put(ptrs, payload, self.tag, mask, "sys")

    @triton.jit
    def put_peer_once(self, region: tl.constexpr, peer, index, payload, LAYOUT: tl.constexpr, mask=None):
        """:meth:`put_peer` of ``index`` / ``payload`` in a layout ``LAYOUT`` that may hold copies of a value. On a
        uTLX whose ``_put`` is the asm store (no triton-ext #197) the asm would store every copy, so there it is
        :meth:`put_peer_pinned` (the first copy of each value only); elsewhere ``tl.atomic_store`` already stores
        each value once."""
        if utlx() and not UTLX_ATOMIC_STORE:
            self.put_peer_pinned(region, peer, pin(index, LAYOUT), pin(payload, LAYOUT), LAYOUT,
                                 mask=None if mask is None else pin(mask, LAYOUT))
        else:
            self.put_peer(region, peer, index, payload, mask=mask)

    @triton.jit
    def put_peer_pinned(self, region: tl.constexpr, peer, index, payload, LAYOUT: tl.constexpr, mask=None,
                        EACH: tl.constexpr = False, UNIFORM: tl.constexpr = False):
        """:meth:`put_peer` stored in layout ``LAYOUT`` (see :meth:`put_pinned`)."""
        tl.static_assert(schedule.is_peer(self.plan, region), "put_peer needs a peer region")
        ptrs = self.peers.translate(self.scratch + self._base(region) + index, peer)
        _put_pinned(ptrs, payload, self.tag, mask, "sys", LAYOUT, EACH, UNIFORM)

    @triton.jit
    def _words(self, region: tl.constexpr):
        """``int32`` base pointer of ``region``'s 32-bit words (a region of ``n`` pairs holds ``2 n`` words)."""
        return (self.scratch + self._base(region)).to(tl.pointer_type(tl.int32), bitcast=True)

    @triton.jit
    def store_words(self, region: tl.constexpr, index, values, mask=None):
        """Store 32-bit ``values`` at word ``index`` of ``region`` without tags, as write-through vector buffer stores
        (``sc0 sc1``), for a producer that publishes many values and one flag (:meth:`raise_flag`)."""
        tl.static_assert(not schedule.is_peer(self.plan, region), "store_words is local: use store_words_peer")
        tlx.buffer_store(values.to(tl.int32, bitcast=True), self._words(region), index, mask=mask, cache=".wt")

    @triton.jit
    def store_words_pinned(self, region: tl.constexpr, index, values, mask, LAYOUT: tl.constexpr,
                           EACH: tl.constexpr):
        """:meth:`store_words` of ``index`` / ``values`` / ``mask`` in layout ``LAYOUT``. On a uTLX without buffer
        accesses (triton-ext #198) each ``.wt`` store would wait (``s_waitcnt vmcnt(0)``) for its round trip: the
        same stores in asm, without the waits. ``EACH``: the caller's ``mask`` holds everywhere, so the asm lets
        every copy of a value store it (the copies hold one value) with no predicate; the buffer store keeps
        ``mask``."""
        if utlx() and not UTLX_BUFFER_ACCESSES:
            tl.static_assert(not schedule.is_peer(self.plan, region), "store_words is local: use store_words_peer")
            if EACH:
                _store_words_asm(self._words(region) + index, values, LAYOUT, None, True)
            else:
                _store_words_asm(self._words(region) + index, values, LAYOUT, mask, False)
        else:
            self.store_words(region, index, values, mask=mask)

    @triton.jit
    def raise_flag(self, region: tl.constexpr, index):
        """Publish the CTA's earlier :meth:`store_words` with the flag pair ``index`` of ``region``: every wave waits
        for its stores to land (on gfx9 ``vmcnt`` counts stores), the CTA meets at a barrier, then one thread puts
        the pair."""
        asm_void("s_waitcnt vmcnt(0)")
        barrier()
        i = lanes()
        _put(self.scratch + self._base(region) + index + i * 0, tl.full(i.shape, 1, tl.int32), self.tag, i == 0,
             "gpu")

    @triton.jit
    def raise_flags(self, region: tl.constexpr, index, N: tl.constexpr):
        """:meth:`raise_flag` of the ``N`` consecutive flag pairs ``index ..`` of ``region`` after one wait and one
        barrier: thread ``i < N`` puts pair ``index + i``."""
        asm_void("s_waitcnt vmcnt(0)")
        barrier()
        i = lanes()
        _put(self.scratch + self._base(region) + index + i, tl.full(i.shape, 1, tl.int32), self.tag, i < N, "gpu")

    @triton.jit
    def store_words_peer(self, region: tl.constexpr, peer, index, values):
        """:meth:`store_words` into rank ``peer``'s copy of peer region ``region`` (``peer`` may be this rank),
        published with :meth:`raise_flag_peers`. The write-through stores cross the links to the peer's memory;
        ``vmcnt`` counts them until they land there."""
        tl.static_assert(schedule.is_peer(self.plan, region), "store_words_peer needs a peer region")
        base = self.peers.translate(self._words(region), peer)
        tlx.buffer_store(values.to(tl.int32, bitcast=True), base, index, cache=".wt")

    @triton.jit
    def store_words_peer_pinned(self, region: tl.constexpr, peer, index, values, LAYOUT: tl.constexpr):
        """:meth:`store_words_peer` of ``index`` / ``values`` in layout ``LAYOUT``. On a uTLX without buffer
        accesses (triton-ext #198) the translated peer base misses the buffer-op conversion and each ``.wt`` store
        would wait (``s_waitcnt vmcnt(0)``) for its round trip: the same stores in asm, without the waits."""
        if utlx() and not UTLX_BUFFER_ACCESSES:
            tl.static_assert(schedule.is_peer(self.plan, region), "store_words_peer needs a peer region")
            base = self.peers.translate(self._words(region), peer)
            _store_words_asm(base + index, values, LAYOUT, None, False)
        else:
            self.store_words_peer(region, peer, index, values)

    @triton.jit
    def raise_flag_peers(self, region: tl.constexpr, index):
        """Publish the CTA's earlier :meth:`store_words_peer` with the flag pair ``index`` of every rank's copy of
        peer region ``region``: every wave waits for its stores to land, the CTA meets at a barrier, then thread
        ``p`` puts rank ``p``'s flag at system scope."""
        tl.static_assert(schedule.is_peer(self.plan, region), "raise_flag_peers needs a peer region")
        asm_void("s_waitcnt vmcnt(0)")
        barrier()
        W: tl.constexpr = schedule.world(self.plan)
        i = lanes()
        ptrs = self.peers.translate_lanes(self.scratch + self._base(region) + index + i * 0, i)
        _put(ptrs, tl.full(i.shape, 1, tl.int32), self.tag, i < W, "sys")

    @triton.jit
    def zs_put_peer_pinned(self, region: tl.constexpr, peer, index, words, LAYOUT: tl.constexpr, mask=None,
                           EACH: tl.constexpr = False):
        """Store the 32-bit ``words`` (in ``LAYOUT``) as zero-sentinel words (:func:`zs_enc`) at word ``index`` of
        rank ``peer``'s copy of zero-sentinel region ``region``, system scope. ``self`` is the launch's mailbox (not
        a :meth:`row` view): ``index`` includes the row."""
        tl.static_assert(schedule.is_peer(self.plan, region), "zs_put_peer_pinned needs a peer region")
        tl.static_assert(schedule.is_fixed(self.plan, region), "zero-sentinel words need a fixed region")
        ptrs = self.peers.translate(self._words(region) + index, peer)
        _zs_store_pinned(ptrs, zs_enc(words), mask, LAYOUT, EACH)

    @triton.jit
    def zs_put2_peer_pinned(self, region: tl.constexpr, peer, index, lo, hi, LAYOUT: tl.constexpr, mask=None):
        """:meth:`zs_put_peer_pinned` of the word pairs ``(lo, hi)`` at words ``index`` and ``index + 1`` (``index``
        even), one ``dwordx2`` a pair: a wave's pairs are then whole runs, not two strided dword stores."""
        tl.static_assert(schedule.is_peer(self.plan, region), "zs_put2_peer_pinned needs a peer region")
        tl.static_assert(schedule.is_fixed(self.plan, region), "zero-sentinel words need a fixed region")
        ptrs = self.peers.translate(self._words(region) + index, peer).to(tl.pointer_type(tl.int64), bitcast=True)
        _zs_put2_pinned(ptrs, lo, hi, mask, LAYOUT)

    @triton.jit
    def zs_put2_lanes_pinned(self, region: tl.constexpr, peers, index, lo, hi, LAYOUT: tl.constexpr, mask=None):
        """[RO3] :meth:`zs_put2_peer_pinned` with a peer a pair (``peers``, like ``index``; :meth:`Peers.translate_lanes`)."""
        tl.static_assert(schedule.is_peer(self.plan, region), "zs_put2_lanes_pinned needs a peer region")
        tl.static_assert(schedule.is_fixed(self.plan, region), "zero-sentinel words need a fixed region")
        ptrs = self.peers.translate_lanes(self._words(region) + index, peers).to(tl.pointer_type(tl.int64), bitcast=True)
        _zs_put2_pinned(ptrs, lo, hi, mask, LAYOUT)

    @triton.jit
    def zs_poll_pinned(self, region: tl.constexpr, index, LAYOUT: tl.constexpr):
        """Spin until the zero-sentinel words at word ``index`` of ``region`` (in ``LAYOUT``; a replicated layout
        polls a copy a thread) have all arrived, system scope; return them decoded. Re-arm them after every thread
        that polls them has met at a barrier (:meth:`zs_rearm_pinned`)."""
        tl.static_assert(schedule.is_fixed(self.plan, region), "zero-sentinel words need a fixed region")
        return _zs_poll_pinned(self._words(region) + index, LAYOUT)

    @triton.jit
    def poll_with_zs(self, region: tl.constexpr, index, word_ptrs, LAYOUT: tl.constexpr, DIM: tl.constexpr):
        """Poll the pairs at ``index`` of ``region`` (in ``LAYOUT``, constant along dimension ``DIM``) and the
        zero-sentinel words at ``word_ptrs`` (int32 pointers into a fixed region, same shape and layout) in one spin,
        one round trip (:func:`_zs_pairs_poll_pinned`). Returns (the words decoded, the payloads). Re-arm the words
        as for :meth:`zs_poll_pinned`."""
        return _zs_pairs_poll_pinned(word_ptrs, self.scratch + self._base(region) + index, self.tag,
                                     _scope(self.plan, region), LAYOUT, DIM)

    @triton.jit
    def poll2_with_zs(self, region: tl.constexpr, index0, index1, word_ptrs0, word_ptrs1, LAYOUT: tl.constexpr,
                      DIM: tl.constexpr):
        """[MGP] :meth:`poll_with_zs` of two groups (index / word pointers 0 and 1, one shape) in one spin, one
        round trip. Returns (words 0, words 1, payloads 0, payloads 1)."""
        base = self.scratch + self._base(region)
        return _zs_pairs_poll2_pinned(word_ptrs0, word_ptrs1, base + index0, base + index1, self.tag,
                                      _scope(self.plan, region), LAYOUT, DIM)

    @triton.jit
    def zs_poll2_rows(self, region: tl.constexpr, index, DELTA: tl.constexpr, LAYOUT: tl.constexpr):
        """[CZ2] :meth:`zs_poll_pinned` of words ``index`` and ``index + DELTA`` of zero-sentinel region ``region``
        (``LAYOUT``), in one round trip, the second tensor's addresses from a second uniform base (as
        :meth:`poll2_rows`). Returns the two tensors of words, decoded."""
        tl.static_assert(schedule.is_fixed(self.plan, region), "zero-sentinel words need a fixed region")
        base0 = (self.scratch + self._base(region)).to(tl.int64)
        return _zs_poll2off_pinned(base0, base0 + DELTA * 4, (index * 4).to(tl.int32), LAYOUT)

    @triton.jit
    def zs_poll2_rows_x4(self, region: tl.constexpr, index, DELTA: tl.constexpr, LAYOUT: tl.constexpr):
        """[UPX4] :meth:`zs_poll2_rows` with ``index`` in quads of 4 consecutive words a thread (``LAYOUT``), each
        quad one ``global_load_dwordx4``; a lane re-loads only its quads with a word still 0."""
        tl.static_assert(schedule.is_fixed(self.plan, region), "zero-sentinel words need a fixed region")
        base0 = (self.scratch + self._base(region)).to(tl.int64)
        return _zs_poll2off_x4_pinned(base0, base0 + DELTA * 4, (index * 4).to(tl.int32), LAYOUT)

    @triton.jit
    def zs_pre_poll_spread(self, region: tl.constexpr, at, N: tl.constexpr):
        """[CZ2] :meth:`pre_poll_spread` of zero-sentinel region ``region``: wave 0 spins on up to 64 of the ``N``
        words ``at ..``, spread evenly; then a barrier."""
        tl.static_assert(schedule.is_fixed(self.plan, region), "zero-sentinel words need a fixed region")
        i = lanes()
        LL: tl.constexpr = lane_layout(tlx.num_warps())
        _zs_pre_poll(self._words(region) + at + tl.minimum((i % 64) * N // 64, N - 1), (i < 64).to(tl.int32), LL)

    @triton.jit
    def zs_rearm_pinned(self, region: tl.constexpr, index, LAYOUT: tl.constexpr):
        """Re-arm (store 0 to) the zero-sentinel words at word ``index`` of ``region``, the first copy of each in
        ``LAYOUT``. No fence: the next store to them comes two launches later (``region`` is a peer region)."""
        tl.static_assert(schedule.is_fixed(self.plan, region), "zero-sentinel words need a fixed region")
        _zs_store_pinned(self._words(region) + index, tl.zeros(index.shape, tl.int32), None, LAYOUT)

    @triton.jit
    def load_words(self, region: tl.constexpr, index, LAYOUT: tl.constexpr = None):
        """Load the 32-bit words at ``index`` of ``region`` (int32) that a producer published with
        :meth:`raise_flag`, past the caches (``sc0 sc1``). Call it after the CTA polled the flags and met at a
        barrier. ``LAYOUT``: ``index``'s layout; on uTLX the loads then issue in one asm with one wait
        (``_load_words_asm``), for a site where uTLX would wait after each load."""
        if utlx() and LAYOUT is not None:
            return _load_words_asm(self._words(region) + index, None, LAYOUT)
        else:
            return tlx.buffer_load(self._words(region), index, cache=".cv")

    @triton.jit
    def load_words_to_local(self, dest, region: tl.constexpr, index):
        """:meth:`load_words` straight into the LDS buffer ``dest`` (direct-to-LDS buffer loads past the caches,
        ``sc0 sc1``): no registers, no LDS store pass. ``index`` has ``dest``'s shape and an explicit layout whose
        lanes run along ``dest``'s rows. The caller commits and waits (``tlx.async_load_commit_group``,
        ``tlx.async_load_wait_group``) and meets at a barrier before reading ``dest``."""
        tlx.buffer_load_to_local(dest, self._words(region), index, cache_modifier=".cv")

    @triton.jit
    def load_words_masked(self, region: tl.constexpr, index, mask, LAYOUT: tl.constexpr = None):
        """:meth:`load_words` of the words where ``mask`` holds (0 elsewhere, no load)."""
        if utlx() and LAYOUT is not None:
            return _load_words_asm(self._words(region) + index, mask, LAYOUT)
        else:
            return tlx.buffer_load(self._words(region), index, mask=mask, other=0, cache=".cv")

    @triton.jit
    def poll(self, region: tl.constexpr, index):
        """A poll of a peer region is system scope (``sc0 sc1``)."""
        return _payload(_poll_n(self.scratch + self._base(region) + index, self.tag, 1, _scope(self.plan, region)))

    @triton.jit
    def poll_pinned(self, region: tl.constexpr, index, LAYOUT: tl.constexpr):
        """:meth:`poll` of ``index`` in layout ``LAYOUT`` (see ``_poll_n``): a poll of a replicated index tensor,
        every thread polling the pairs its registers hold."""
        return _payload(_poll_n(self.scratch + self._base(region) + index, self.tag, 1, _scope(self.plan, region),
                                LAYOUT))

    @triton.jit
    def poll_flags_scalar(self, region: tl.constexpr, start, N: tl.constexpr, PEER: tl.constexpr = False):
        """[CW] :func:`poll_flags_scalar` of the ``N`` contiguous flag pairs ``start ..`` of ``region``: a local region
        (agent-scope puts into this rank's uncached mailbox), or with ``PEER`` a peer region (system-scope puts from
        other ranks into the same uncached mailbox; a scalar load cannot set ``sc1``, so it relies on the mailbox
        being uncached)."""
        tl.static_assert(PEER or not schedule.is_peer(self.plan, region), "scalar flag poll: a peer region needs PEER")
        poll_flags_scalar(self.scratch + self._base(region), start, N, self.tag)

    @triton.jit
    def poll_rows_flags_scalar(self, region: tl.constexpr, start, F: tl.constexpr, R: tl.constexpr):
        """[CWQ] :func:`poll_rows_flags_scalar` of flag pairs ``start .. start + F - 1`` of ``region`` in rows ``0 ..
        R - 1`` (a local region; see :meth:`poll_flags_scalar`)."""
        tl.static_assert(not schedule.is_peer(self.plan, region), "scalar row flag poll: local regions only")
        poll_rows_flags_scalar(self.scratch + self._base(region), start, F, R, schedule.row_pairs(self.plan), self.tag)

    @triton.jit
    def poll_waves(self, region: tl.constexpr, index, spin):
        return _payload(_poll_n(self.scratch + self._base(region) + index, self.tag, spin, _scope(self.plan,
                                                                                                    region)))

    @triton.jit
    def poll_many(self, regions: tl.constexpr, indices, PACKS: tl.constexpr = None):
        """Poll ``indices[k]`` (pairs from region ``regions[k]``'s row 0) for every ``k``, in the round trips of
        :func:`_poll_many` (``PACKS``: each tensor's registers per thread, if its layout replicates). Returns the
        tuple of payloads. A poll that includes a peer region is system scope for every tensor (``_scopes``)."""
        return self.poll_many_waves(regions, indices, 1, PACKS)

    @triton.jit
    def poll_scoped(self, region: tl.constexpr, index, SCOPE: tl.constexpr, LAYOUT: tl.constexpr = None):
        """:meth:`poll` (pinned to ``LAYOUT`` if given) at scope ``SCOPE``: one tensor of a group of polls whose
        regions mix peer and local ones (system scope for all, ``_scopes``) but whose index tensors have different
        layouts."""
        return _payload(_poll_n(self.scratch + self._base(region) + index, self.tag, 1, SCOPE, LAYOUT))

    @triton.jit
    def poll2_rows(self, region: tl.constexpr, index, DELTA: tl.constexpr, LAYOUT: tl.constexpr):
        """[CMB1] Pairs ``index`` and ``index + DELTA`` of ``region`` (``LAYOUT``), in one round trip, with the second
        tensor's addresses from a second uniform base (see :func:`_poll2off_asm`). Returns the two payloads."""
        base0 = (self.scratch + self._base(region)).to(tl.int64)
        a, b = _poll2off_pinned(base0, base0 + DELTA * 8, (index * 8).to(tl.int32), self.tag,
                                _scope(self.plan, region), LAYOUT)
        return _payload(a), _payload(b)

    @triton.jit
    def poll_group(self, regions: tl.constexpr, indices, LAYOUT: tl.constexpr):
        """:meth:`poll_many` of index tensors of one shape and layout ``LAYOUT``, in one round trip (system scope if
        any region is a peer region). Returns the tuple of payloads."""
        ptrs = ()
        for k in tl.static_range(len(regions)):
            ptrs += (self.scratch + self._base(regions[k]) + indices[k], )
        pairs = _poll_group_pinned(ptrs, self.tag, 1, _scopes(self.plan, regions), LAYOUT)
        payloads = ()
        for k in tl.static_range(len(regions)):
            payloads += (_payload(pairs[k]), )
        return payloads

    @triton.jit
    def poll_many_pinned(self, regions: tl.constexpr, indices, LAYOUT: tl.constexpr):
        """:meth:`poll_many` of index tensors in layout ``LAYOUT`` (see :meth:`poll_pinned`)."""
        SCOPE: tl.constexpr = _scopes(self.plan, regions)
        payloads = ()
        for k in tl.static_range(len(regions)):
            payloads += (_payload(
                _poll_n(self.scratch + self._base(regions[k]) + indices[k], self.tag, 1, SCOPE, LAYOUT)), )
        return payloads

    @triton.jit
    def poll_many_waves(self, regions: tl.constexpr, indices, spin, PACKS: tl.constexpr = None):
        ptrs = ()
        for k in tl.static_range(len(regions)):
            ptrs += (self.scratch + self._base(regions[k]) + indices[k], )
        pairs = _poll_many(ptrs, self.tag, spin, _scopes(self.plan, regions), PACKS)
        payloads = ()
        for k in tl.static_range(len(regions)):
            payloads += (_payload(pairs[k]), )
        return payloads

    @triton.jit
    def pairs(self, region: tl.constexpr, index):
        """Mailbox pair offsets of pairs ``index`` of ``region``, for :meth:`poll_pairs`."""
        return index + self._base(region)

    @triton.jit
    def poll_pairs(self, offsets):
        """Poll a tuple of tensors of :meth:`pairs` offsets."""
        return poll_many(self.scratch, offsets, self.tag)

    @triton.jit
    def pre_poll(self, region: tl.constexpr, hints):
        """:func:`pre_poll` of ``region``'s ``hints``: system scope for a peer region."""
        _pre_poll(self.scratch + self._base(region) + hints, self.tag, _scope(self.plan, region))

    @triton.jit
    def pre_poll_spread(self, region: tl.constexpr, N: tl.constexpr):
        """:meth:`pre_poll` on up to 64 of a region's first ``N`` pairs, spread evenly."""
        i = lanes()
        self.pre_poll(region, tl.minimum(i * N // 64, N - 1))
