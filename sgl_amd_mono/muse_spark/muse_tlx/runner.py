# SPDX-License-Identifier: Apache-2.0
"""One rank's Muse Spark launches on gfx950, TLX kernels (``SGLANG_AMD_MONO_MUSE_IMPL=tlx``).

The runner the FlyDSL spec's forward drives (``spec._Built``): ``launch`` takes a decoder
layer's ``(stream, attn_input)``, the fp32 residual rows and the layer's bf16 attention
input, and hands on the next pair. Layers 1-60 run one persistent launch each of the
TLX layer kernel (``kernels/``, vendored): q | k | v | gate, the KV write and the
attention over the cache, o_proj with its TP reduction, the residual
gate, the router and top-8, the pooler, the MXFP4 experts on this rank's slices of every
expert, the unpooler and the FFN boundary. Layers 0 and 61 (BF16 experts) run the same
launch with the rank's 32 whole experts (EP, ``moe_ep``; ``TLX_BCS=1``: every expert, split by
columns); the last one writes whole rows and SGLang's final norm follows it (``launch``), or
with ``F2P`` the launch computes it. ``SGLANG_AMD_MONO_MUSE_BF16_MONO=0`` runs them on SGLang's layer.

Between two kernel layers a rank keeps only its 1024 hidden columns of the residual
(``_owned``; ``TLX_TLF=1``: whole rows, up to 8 rows) and hands ``stream`` back unread;
a launch whose next layer is SGLang's, or that check mode compares, writes the whole rows
into ``stream`` (``whole_rows``; a DFlash2 tap stores its aux row itself, ``tap``).

What the launch reads of SGLang (``launch``; the glue below is CPU-tested):

* each row's key count (``row_lengths``): a verify's ``seq_lens`` exclude its draft
  rows, a decode step's include its row;
* the rows' KV slots (``write_slots``): ``out_cache_loc``, through
  ``full_to_swa_index_mapping`` on a sliding layer (its own SWA pool);
* the requests' page tables: ``forward_metadata.kv_indices`` (full layers) or
  ``.swa_page_table`` (sliding layers), in pages of ``--page-size`` keys;
* the layer's K and V caches, ``[slots, 2, 64]`` FP8 e4m3 at unit scale in 16-key pages
  (the cookbook's) or BF16 in 64-key pages, the format compiled in
  at the build (``kv_format``), with SGLang's sliding window (``sliding_window - 1``).

The launches' mailboxes are one ``PeerBuffer`` (``common/peer.py``: every rank's
address in ``peers.addresses``, the kernels' peer bases, the scratch at offset 0 of
each). A launch's tag is ``step * LAYER_SLOTS + layer + 1``, ``step`` an int32 the host
moves on after a step's last launch, in the graph. A wait traps (``s_trap 2``) after
``MAX_RETRIES`` polls (``retries_for``: at least min(the server's deadline, ~8 s)).

Every launch variant compiles at the build (``precompile``; the spec then puts the ranks
through one CPU barrier), so a launch only launches. The experts' slices are built at
the first bind (``experts.tp_slices``, collective, eager), from the memory SGLang leaves
outside its static fraction. They are gathered from SGLang's stored MXFP4 experts, which
SGLang keeps beside its a4w4 copy for a monokernel: unless its own MoE reads them
(:func:`sglang_reads_stored_experts`, never in upstream SGLang), they wait in host
memory from the build to that bind (``_stage_stored_experts``), so SGLang sizes the KV
cache as without the monokernel. The BF16 EP layers' N16 tile copies (``bf16_expert_tiles``,
~3 GiB a layer) are made at the build instead (``_build_bf16_tiles``): SGLang's own MoE
still reads the row-major experts (prefill, extend, any step the spec does not route), so
the copy is extra memory, and made before SGLang sizes the KV cache it counts against the
static fraction (a smaller KV pool) and not against the memory outside it.

No compile while serving: a launch's Triton key holds no value that changes from step
to step. The layer (``layer``) and the code range are ``do_not_specialize``; every other
int is the same at every launch (the experts' strides, ``TABLE_STRIDE``, the tap's
zeros); the step's tag is read from a tensor. What remains are the tensors' dtypes, 16-byte
alignment and, on AMD, whether a tensor's storage is within 2 GiB (buffer ops): the
build's stand-ins are small and aligned like the per-step tensors (SGLang's caching
allocator), but a KV cache or an expert slice may be larger, so the first bind compiles
every layer's variants again on its real caches and experts (a cache hit when the key is
the same). After that a compile is a bug: ``end_step`` (eager steps) logs an error when the
kernel's compiled binaries grew (``jit_entries``).

``SGLANG_AMD_MONO_MUSE_KERNELS=0`` (stage 0) runs every layer on SGLang's modules
through this runner.

The fail-stop test hook (``SGLANG_AMD_MONO_FAULT_INJECT=rank:site[:after]``, the format
of ``common/guard.fault_injection``) is host-side here, so the kernels compile the same
with it or without it: at site ``FAULT_SKIP_LAUNCH`` the armed rank enqueues no kernel
for its launch after ``after`` launches (``fault_skip``). Its peers' polls for that
launch then trap at their deadline, and the armed rank's next launch traps waiting for
them. The count is of ``_launch_layer`` calls, eager or captured: a graph captured
around the skipped launch replays without it.
"""

from __future__ import annotations

import dataclasses
import logging
import os

import torch

logger = logging.getLogger(__name__)

# The SGLang names the runner reads, by file under the sglang package;
# test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/layers/attention/aiter_backend.py": (
        "AiterAttnBackend",
        "page_size",
        "kv_cache_dtype",
        "use_sliding_window_kv_pool",
        "forward_metadata",
        "max_num_pages",
        "swa_page_table",
        "kv_indices",
        "k_scale",
        "v_scale",
    ),
    "srt/mem_cache/swa_memory_pool.py": (
        "SWAKVPool",
        "layers_mapping",
        "get_kv_buffer",
        "full_to_swa_index_mapping",
    ),
    "srt/rocm_muse_spark/model.py": (
        "forward(attn_input)",
        "forward(ffn_boundary)",
        "forward(pre_norm_dtype)",
        "self_attn",
        "attn",
        "mlp",
        "experts",
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
        "local_expert_start",
    ),
    "srt/layers/radix_attention.py": ("sliding_window_size", "layer_id"),
    "srt/model_executor/forward_batch_info.py": (
        "out_cache_loc",
        "seq_lens",
        "forward_mode",
    ),
    # ForwardMode and CaptureHiddenMode, in forward_batch_info.py before forward_mode.py
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_target_verify",
    ),
}

HIDDEN = 8192
HEAD_DIM = 64
LOCAL_KV_HEADS = 2  # 16 / TP8
Q_K = 1024  # 16 local q heads x HEAD_DIM
WORLD = 8
OWNED = HIDDEN // WORLD  # a rank's residual columns between two kernel layers
WINDOW = 2047  # a sliding layer attends to sliding_window - 1 keys (SGLang's, FlyDSL's)
# The rows a launch serves: up to 16 one-token decode requests (the kernel's per-kind mode,
# ``layer.served_multi_req``: full layers share their attention tasks out over the rows by
# their keys, sliding layers run the request loop), or up to two DFlash2 verifies of 8
# (the request loop: each request's attention against its own pages, causal in its rows).
MAX_REQUESTS = 16
MAX_VERIFY_REQUESTS = 2
CHAIN_ROWS = 16
MAX_ROWS = 64  # the widest step the spec routes (the check-mode q / o are sized for it)
LAYER_SLOTS = 64  # mailbox tags: step * LAYER_SLOTS + layer + 1 (kernels/plan.py)
# A poll's retry takes at least ~0.12 us on MI350X (kernels/mailbox.py), so a wait traps
# after at least RETRY_S x MAX_RETRIES; the kernels' default 2**26 is ~8 s
RETRY_S = 0.12e-6
DEFAULT_RETRIES = 1 << 26
# One request's page table: the launch reads its row 0 only, so the row stride it takes
# is a constant (one compiled variant whatever the table's width). Several requests' rows
# are copied into the runner's tables of a fixed row stride (``_tables``), a multiple of
# 16 as this one: Triton specializes an int on its divisibility by 16, so both strides
# share the compiled variants.
TABLE_STRIDE = 16
FP8_CACHE = torch.float8_e4m3fn
# (cache dtype, keys a page) the kernels read: the cookbook's FP8 caches, or BF16 in 64-key pages
CACHES = frozenset({(FP8_CACHE, 16), (torch.bfloat16, 64)})
_KV_DTYPES = {
    "fp8_e4m3": FP8_CACHE,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

# SGLANG_AMD_MONO_MUSE_KERNELS=0: every layer on SGLang's modules (stage 0), as for FlyDSL
USE_KERNELS = os.environ.get("SGLANG_AMD_MONO_MUSE_KERNELS", "1") == "1"
# SGLANG_AMD_MONO_MUSE_BF16_MONO=0: layers 0 and 61 on SGLang's modules (FlyDSL's switch, the same default)
BF16_MONO = os.environ.get("SGLANG_AMD_MONO_MUSE_BF16_MONO", "1") == "1"
# [QNEXT] the runner's ``qnext`` (``projection``): past one row, a launch whose next layer is an MXFP4
# kernel layer hands that layer's q | k | v on (the kernel's qnext stage); off by default (the served path)
QNEXT = os.environ.get("SGLANG_AMD_MONO_MUSE_TLX_QNEXT", "0") == "1"
# qnext on one-token decode launches too (chain 1, past one row); off: verify launches only (the measured win)
QNEXT_DECODE = os.environ.get("SGLANG_AMD_MONO_MUSE_TLX_QNEXT_DECODE", "0") == "1"
# qnext on verify launches of one request (rows <= 8: measured +0.43 us/layer at 1x8, vs -1.89 at 2x8); off: past 8
# rows only
QNEXT_SMALL = os.environ.get("SGLANG_AMD_MONO_MUSE_TLX_QNEXT_SMALL", "0") == "1"
# int32 words of one row's hand-off: FP32 partial sums of two K halves of q | k | v's 1280 rows (qkvg.PROJ_WORDS)
PROJ_WORDS = 2560

# F1a: a step's row lengths, write slots, multi-request page tables and the first launch's
# owned columns in one kernel (``step_prep``), not 9 to 11 torch kernels; the same integers
STEP_PREP = True
# [TLF] tail-local formation (kernels/muse_spark/attn_tail.TLF): whole residual rows between launches
TLF = os.environ.get("TLX_TLF", "0") == "1"
TLF_ROWS = 8  # [TLF8] as kernels/muse_spark/attn_tail.TLF_ROWS: launches of more rows keep owned columns
# F2: the last launch's own normed output (its ``a_out``: the final norm, fp32 residual,
# the norm's gain and eps as an inner layer's) is the final hidden state, not SGLang's
# torch norm of the residual rounded to bf16 first (``_final_norm``). Not bit-exact with it.
FINAL_NORM_IN_LAUNCH = False
# F2': the last launch's ``a_out`` is the final norm of bf16(h'') (``moe_tail.out_stage``, WHOLE_ROWS 2): SGLang's
# ``_final_norm`` math in the launch, its sum of squares in another order; not the torch norm after it
F2P = os.environ.get("SGLANG_AMD_MONO_MUSE_TLX_F2P", "0") == "1"
# MWT switch (host only): TLX_MWT=0 passes no ``warm_next``, so no launch plans the "mw" stage (default 1: as before)
MWT = os.environ.get("TLX_MWT", "1") == "1"
# the kernels' input-norm eps (``moe_tail.PRE_EPS``): the final norm folds in only with it
_KERNEL_PRE_EPS = 1e-5

# the stored MXFP4 expert tensors SGLang keeps beside its a4w4 preshuffled copy for a monokernel
STORED_EXPERTS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def _to_host(t: torch.Tensor) -> torch.Tensor:
    return t.to("cpu")


def bf16_experts(module) -> bool:
    """Whether decoder layer ``module``'s routed experts are BF16 (SGLang's unquantized
    layers 0 and 61): the launch runs them in ``moe_ep`` (EP, or by columns with ``TLX_BCS=1``)."""
    experts = getattr(getattr(module, "mlp", None), "experts", None)
    w13 = getattr(experts, "w13_weight", None)
    return w13 is not None and w13.dtype == torch.bfloat16


# a BF16 EP layer's experts: a rank's 32 whole experts' w13 [8192, 4096] and w2 [4096, 4096]
BF16_EP_LOCAL, BF16_EP_HIDDEN, BF16_EP_INTER = 32, 4096, 4096
BF16_EP_BYTES = BF16_EP_LOCAL * 3 * BF16_EP_INTER * BF16_EP_HIDDEN * 2


def bf16_expert_tiles(experts, rank: int, npes: int, layout: dict) -> tuple:
    """A BF16 EP layer's launch operands ``(w13, w13 scales, w2, w2 scales)``: the rank's
    32 experts' w13 (gate rows, then up rows) and w2 in N16 tiles (``bf16_tiles``) of
    ``[32 x rows, 4096]``, so expert ``e``'s tile block ``n`` is block ``e x rows / 16 + n``;
    the scales are stand-ins of the MXFP4 layout's strides (the launch keys on them, and
    reads none)."""
    from sgl_amd_mono.muse_spark.muse_tlx.kernels.weights import bf16_tiles

    w13, w2 = experts.w13_weight.data, experts.w2_weight.data
    want13 = (BF16_EP_LOCAL, 2 * BF16_EP_INTER, BF16_EP_HIDDEN)
    want2 = (BF16_EP_LOCAL, BF16_EP_HIDDEN, BF16_EP_INTER)
    if npes * BF16_EP_LOCAL != 256 or tuple(w13.shape) != want13 or tuple(w2.shape) != want2:
        raise ValueError(f"BF16 experts w13 {tuple(w13.shape)} w2 {tuple(w2.shape)} over {npes} ranks, the launch takes {want13} {want2} over 8")  # fmt: skip
    dev = w13.device
    scales = [torch.zeros(64, dtype=torch.uint8, device=dev).as_strided((1,) * len(st), st) for _, st in (layout["s13"], layout["s2"])]  # fmt: skip
    return (
        bf16_tiles(w13.reshape(-1, BF16_EP_HIDDEN)), scales[0],
        bf16_tiles(w2.reshape(-1, BF16_EP_INTER)), scales[1],
    )  # fmt: skip


# [BCS] TLX_BCS=1: layers 0 / 61's BF16 experts column-split over the ranks (kernels ``moe_ep``, ``dims.BCS``)
BCS = int(os.environ.get("TLX_BCS", "0")) != 0


def bcs_expert_tiles(experts, rank: int, npes: int, layout: dict, group) -> tuple:
    """[BCS] A BF16 layer's column-split launch operands ``(w13, w13 scales, w2, w2 scales)``:
    every expert's w13 gate rows ``512 rank ..`` then up rows ``512 rank ..`` (``[256 x 1024,
    4096]``) and w2 output rows ``512 rank ..`` (``[256 x 512, 4096]``), in N16 tiles
    (``bf16_tiles``, which permutes within 16-row blocks only, so these are row slices of the
    EP tiles, bit for bit). Collective: an all-to-all of the ranks' EP experts (every rank
    calls it for every BF16 layer in the same order)."""
    import torch.distributed as dist

    from sgl_amd_mono.muse_spark.muse_tlx.kernels.weights import bf16_tiles

    w13, w2 = experts.w13_weight.data, experts.w2_weight.data
    want13 = (BF16_EP_LOCAL, 2 * BF16_EP_INTER, BF16_EP_HIDDEN)
    want2 = (BF16_EP_LOCAL, BF16_EP_HIDDEN, BF16_EP_INTER)
    if npes * BF16_EP_LOCAL != 256 or tuple(w13.shape) != want13 or tuple(w2.shape) != want2:
        raise ValueError(f"BF16 experts w13 {tuple(w13.shape)} w2 {tuple(w2.shape)} over {npes} ranks, the launch takes {want13} {want2} over 8")  # fmt: skip
    S, S2 = BF16_EP_INTER // npes, BF16_EP_HIDDEN // npes  # a rank's inter rows, its output rows

    def a2a(parts):
        sent = torch.stack(parts).contiguous()
        if npes == 1:
            return sent.flatten(0, 1)
        got = torch.empty_like(sent)
        dist.all_to_all_single(got, sent, group=group)
        del sent
        # rank d sent its experts 32 d ..: the received slices are in global expert order
        return got.flatten(0, 1)

    dev = w13.device
    scales = [torch.zeros(64, dtype=torch.uint8, device=dev).as_strided((1,) * len(st), st) for _, st in (layout["s13"], layout["s2"])]  # fmt: skip
    with torch.no_grad():
        g13 = a2a([torch.cat((w13[:, S * d:S * (d + 1)], w13[:, BF16_EP_INTER + S * d:BF16_EP_INTER + S * (d + 1)]), dim=1) for d in range(npes)])  # fmt: skip
        t13 = bf16_tiles(g13.reshape(-1, BF16_EP_HIDDEN))
        del g13
        g2 = a2a([w2[:, S2 * d:S2 * (d + 1)] for d in range(npes)])
        t2 = bf16_tiles(g2.reshape(-1, BF16_EP_INTER))
        del g2
    return t13, scales[0], t2, scales[1]


def sglang_reads_stored_experts() -> bool:
    """Whether SGLang's own MoE reads the stored MXFP4 experts. Upstream SGLang never does:
    its Muse Spark MoE reads the a4w4 preshuffled copy, and the stored one is the
    monokernel's alone (``model._a4w4_keeps_native``), so this is always false there. A
    SGLang build with the ROCm Muse Spark ``tlx_ops`` module routes its MoE to the stored
    experts under ``SGLANG_TLX_MOE_A16W4=1`` (read here as that module reads it); the
    stored experts must then stay on the device. Not a switch of this plugin."""
    return os.environ.get("SGLANG_TLX_MOE_A16W4", "0") == "1"


CHECK = os.environ.get("SGLANG_AMD_MONO_CHECK", "0") == "1"

# SGLANG_AMD_MONO_FAULT_INJECT's one site in the TLX runner: the armed rank skips a launch
FAULT_SKIP_LAUNCH = 1


def fault_injection(rank: int) -> tuple[int, int] | None:
    """This rank's test fault injection from ``SGLANG_AMD_MONO_FAULT_INJECT``
    (``rank:site[:after]``): (site, after), or None. ``common/guard.fault_injection``'s
    parse, repeated here because guard imports FlyDSL, which a TLX image may not have."""
    spec = os.environ.get("SGLANG_AMD_MONO_FAULT_INJECT", "")
    if not spec:
        return None
    r, site, after = (spec.split(":") + ["0", "0"])[:3]
    if int(r) != rank:
        return None
    if int(site or 0) != FAULT_SKIP_LAUNCH:
        raise ValueError(
            f"SGLANG_AMD_MONO_FAULT_INJECT={spec}: the TLX runner's one site is "
            f"{FAULT_SKIP_LAUNCH} (skip a launch)"
        )
    return int(site), int(after or 0)


def capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def no_capture(what: str) -> None:
    """Raise inside a CUDA graph capture: builds, binds and allocations run eagerly."""
    if capturing():
        raise RuntimeError(f"Muse Spark TLX monokernels: {what} inside a graph capture")


def max_requests(q_len: int) -> int:
    """The requests a launch takes: up to ``MAX_REQUESTS`` one-token decode requests, or
    up to ``MAX_VERIFY_REQUESTS`` DFlash2 verifies of ``q_len`` rows (``CHAIN_ROWS`` in all)."""
    return MAX_REQUESTS if q_len == 1 else min(MAX_VERIFY_REQUESTS, CHAIN_ROWS // q_len)


def kv_format(kv_cache_dtype, page_size: int, window: int = WINDOW) -> tuple:
    """The launches' KV format ``(cache dtype, keys a page, sliding window)`` from
    ``--kv-cache-dtype`` (a name or a dtype) and ``--page-size``; raises on a cache the
    kernels do not read."""
    dtype = _KV_DTYPES.get(kv_cache_dtype, kv_cache_dtype)
    if (dtype, int(page_size)) not in CACHES:
        raise ValueError(
            f"KV cache {kv_cache_dtype} in {page_size}-key pages: the TLX kernels read "
            f"{sorted((str(d), p) for d, p in CACHES)}"
        )
    return dtype, int(page_size), int(window)


def retries_for(seconds) -> int:
    """The polls' retries before a trap: the kernels' ~8 s, or fewer for a shorter
    deadline (a retry takes at least ``RETRY_S``, so the trap comes after at least
    min(deadline, ~8 s); the s_memrealtime deadline of FlyDSL's guard is a follow-up)."""
    if seconds is None:
        return DEFAULT_RETRIES
    return max(1, min(DEFAULT_RETRIES, int(seconds / RETRY_S)))


def row_lengths(
    seq_lens: torch.Tensor, rows: int, q_len: int, verify: bool
) -> torch.Tensor:
    """Each row's key count (its own key included), as the launch reads them: SGLang's
    verify ``seq_lens`` count a request's keys before its ``q_len`` draft rows, a decode
    step's include its row. Graph safe (device ops only)."""
    n = rows // q_len
    lens = seq_lens[:n] + (q_len if verify else 0)
    if q_len == 1:
        return lens.to(torch.int32)
    steps = torch.arange(1 - q_len, 1, dtype=lens.dtype, device=lens.device)
    return (lens[:, None] + steps[None, :]).reshape(-1).to(torch.int32)


def write_slots(out_cache_loc: torch.Tensor, rows: int, swa_map) -> torch.Tensor:
    """The rows' KV write slots (int32) in a layer's pool: SGLang's full-pool slots, or
    (a sliding layer) their SWA pool slots through the full-to-SWA table."""
    slots = out_cache_loc[:rows]
    if swa_map is not None:
        slots = swa_map[slots.clamp_min(0)]
    return slots.to(torch.int32)


def page_table(meta, is_swa: bool, requests: int) -> torch.Tensor:
    """The requests' page tables of a layer's pool (int32 ``[requests, pages]``, page
    ids in ``--page-size`` keys, indexed by absolute position)."""
    table = meta.swa_page_table if is_swa else meta.kv_indices
    if (
        table is None
        or table.dtype != torch.int32
        or table.dim() != 2
        or table.shape[0] < requests
        or table.stride(1) != 1
    ):
        raise RuntimeError(f"Muse Spark TLX launch: {'SWA' if is_swa else 'full'} page table {None if table is None else (table.dtype, tuple(table.shape), table.stride())}")  # fmt: skip
    return table[:requests]


def kernel_layer_ids(n: int, ends: bool) -> frozenset:
    """The layers a launch runs of ``n``: every one, or (``ends`` false) all but the two
    ends (0 and ``n - 1``, the BF16-expert layers), which then run SGLang's layer."""
    return frozenset(range(n) if ends else range(1, n - 1))


def whole_rows(i: int, kernel_layers, checked: bool) -> bool:
    """Whether layer ``i``'s launch writes whole residual rows (into the caller's
    ``stream``): its next layer is SGLang's, or check mode compares it. Else it keeps the
    rank's 1024 owned columns for the next launch (``TLX_TLF=1``: whole rows, up to 8 rows;
    a DFlash2 tap included: the launch stores the bf16 aux row itself, ``tap``)."""
    return i + 1 not in kernel_layers or checked


def projection(i: int, rows: int, kernel_layers, bf16_layers, qnext: bool, chain: int = 8) -> tuple[bool, bool]:
    """``(own, next)`` of layer ``i``'s launch on ``rows`` rows: whether it projects its own q | k | v (else it reads
    the one the previous launch handed on), and whether it ends with the next layer's (qnext). Past one row only,
    between two MXFP4 kernel layers."""
    if not qnext or rows == 1 or (chain == 1 and not QNEXT_DECODE) or (chain > 1 and rows <= 8 and not QNEXT_SMALL):
        return True, False
    mx = lambda j: j in kernel_layers and j not in bf16_layers  # noqa: E731
    return not (mx(i - 1) and mx(i)), mx(i) and mx(i + 1)


def owned(rank: int) -> slice:
    """Rank ``rank``'s residual columns between two kernel layers."""
    return slice(rank * OWNED, (rank + 1) * OWNED)


class MuseTlxRunner:
    """The buffers, kernels and launches of one TP rank's Muse Spark layers (TLX)."""

    def __init__(self, *, modules, boundaries, rank: int, npes: int, cpu_group, device, device_group=None, kv=None, copies=None):  # fmt: skip
        assert len(modules) == len(boundaries) <= LAYER_SLOTS
        self.modules, self.boundaries = list(modules), list(boundaries)
        self.rank, self.npes, self.device = rank, npes, torch.device(device)
        self.cpu_group, self.device_group = cpu_group, device_group
        self.use_kernels = USE_KERNELS
        # the layers a launch runs: every layer, or all but the BF16-expert ends (BF16_MONO off)
        self.kernel_layers = kernel_layer_ids(len(self.modules), BF16_MONO)
        # the kernel layers whose experts are BF16 (``moe_ep``: EP, or by columns with TLX_BCS=1)
        self.bf16_layers = frozenset(i for i in self.kernel_layers if bf16_experts(self.modules[i]))  # fmt: skip
        self.qnext = QNEXT
        self._proj = None  # [2, CHAIN_ROWS, PROJ_WORDS] int32: the qnext hand-offs, by layer parity
        self._proj_for = None  # the layer the previous launch of this step handed a projection to
        # the launches' (cache dtype, keys a page, window): the build's, from the server args
        self.kv = kv
        self.deadline_s = None
        self.retries = DEFAULT_RETRIES
        # the fail-stop test hook (``fault_skip``) and the launches it counts
        self.fault = fault_injection(rank)
        self.launches = 0
        self.step = torch.zeros(1, dtype=torch.int32, device=self.device)
        # check mode's attention isolation reads q / o (``spec._Built._attn_check``,
        # a no-op for TLX: the launch keeps them in its mailboxes)
        self.q = torch.zeros(MAX_ROWS, Q_K, dtype=torch.bfloat16, device=self.device)
        self.o = torch.zeros_like(self.q)
        self._owned = (
            None  # [rows, OWNED] fp32: the residual columns the last launch wrote
        )
        self._ops = (
            None  # this step's (rows, q_len, row lengths, full slots, SWA slots)
        )
        self._positions_checked = False
        self.peers = None
        self.scratch = None
        self.layers = None  # by kernel layer: its pack.LayerWeights
        self.backend = None
        self.pool = None
        self.caches = None  # per layer: (k cache, v cache, is a sliding layer)
        self.swa_map = None
        self.windows = None
        self._tables = None  # [2, MAX_REQUESTS, pages] int32: full / SWA page tables of a multi-request step
        self._compiled: set = set()
        self._jit_entries = None  # the kernel's compiled binaries after the bind
        if self.use_kernels:
            if self.kv is None:
                raise ValueError("Muse Spark TLX monokernels: the build passes the KV format")  # fmt: skip
            # before SGLang sizes the KV cache: the dense packs, the residual hand-off and
            # the mailboxes count against the static fraction; the experts wait for ``bind``
            self.layers = self._pack_layers(copies if copies is not None else {})
            # the BF16 EP layers' tile copies too (SGLang's MoE keeps reading the experts)
            self._build_bf16_tiles()
        self._host_layers: set = (
            set()
        )  # kernel layers whose stored experts wait in host memory
        if not sglang_reads_stored_experts():
            self._stage_stored_experts(keep=self.use_kernels)
        if self.use_kernels:
            f32, bf16, dev = torch.float32, torch.bfloat16, self.device
            # ping-pong by layer parity: a launch's outputs never alias its inputs
            self._own = torch.zeros(2, CHAIN_ROWS, OWNED, dtype=f32, device=dev)
            # [TLF] whole residual rows between kernel launches (every rank forms u itself, attn_tail.TLF)
            self._whole = torch.zeros(2, CHAIN_ROWS, HIDDEN, dtype=f32, device=dev) if TLF else None
            self._attn = torch.zeros(2, CHAIN_ROWS, HIDDEN, dtype=bf16, device=dev)
            from sgl_amd_mono.common.peer import PeerBuffer

            nbytes = self._scratch_bytes()
            # the handshake is collective: every rank gets here (attach agreed first)
            self.peers = PeerBuffer(nbytes, cpu_group, rank, npes, self.device)
            self.peers.bytes.zero_()
            # the zeroing completes before the build's barrier (spec._build), so no rank's
            # first launch can find a peer's mailboxes not yet zeroed (CPU: the unit tests)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.scratch = self.peers.bytes[:nbytes].view(torch.int64)

    # ---------------------------------------------------------------- kernels
    @staticmethod
    def _kernels():
        """The vendored TLX layer module (imports TLX: GPU images only)."""
        from sgl_amd_mono.muse_spark.muse_tlx.kernels import mailbox
        from sgl_amd_mono.muse_spark.muse_tlx.kernels.muse_spark import layer

        return layer, mailbox

    def _is_full(self, i: int) -> bool:
        return self.modules[i].self_attn.attn.sliding_window_size in (None, -1, 0)

    def _scratch_bytes(self) -> int:
        """The mailbox scratch of the widest launch: every plan of up to ``CHAIN_ROWS``
        rows, of the requests a launch takes (``max_requests``: one-token requests in the
        kernel's per-kind mode, or verifies), lays its regions out alike for both kinds of
        layer (``layer_plan``)."""
        layer, _ = self._kernels()
        pairs = max(
            layer.layer_plan(
                full,
                rows,
                chain,
                own,  # own_qkvg
                nxt,  # next_qkvg
                bf16,
                layer.served_multi_req(full, rows, chain),
            ).scratch_pairs  # fmt: skip
            for bf16 in {False, bool(self.bf16_layers)}
            for full in (False, True)
            for rows in range(1, CHAIN_ROWS + 1)
            for chain in range(1, rows + 1)
            if rows % chain == 0 and rows // chain <= max_requests(chain)
            for own, nxt in ((True, False), (True, True), (False, True), (False, False))
            if (own, nxt) == (True, False) or (self.qnext and rows > 1 and not bf16)
        )
        return pairs * 8

    def _pack_layers(self, copies: dict) -> dict:
        """Per kernel layer, the operands the launch reads besides the experts
        (``pack.pack_layer``: N16 tiles of q | k | v | gate, o_proj and this rank's
        pooler / unpooler rows, ~71 MB a layer; the router columns of its hidden
        columns, the norm gains, the residual gate coefficients)."""
        from sgl_amd_mono.muse_spark.muse_tlx.pack import pack_layer

        tables = [
            m.self_attn.rotary_emb.cos_sin_cache.data
            for m in self.modules
            if m.self_attn.rotary_emb is not None
        ]
        if not tables:
            raise RuntimeError("Muse Spark TLX monokernels: no rotary table")
        return {
            i: pack_layer(
                self.modules[i], self._next_norm(i), i, self.rank, tables[0], copies
            )  # fmt: skip
            for i in sorted(self.kernel_layers)
        }

    def _next_norm(self, i: int):
        """The norm of layer ``i``'s output, its FFN boundary's: the next layer's input
        norm, or the model's final norm after the last layer."""
        b = self.boundaries[i]
        if b is not None:
            return b._pre_norm
        if i + 1 == len(self.modules):
            raise RuntimeError(f"Muse Spark TLX monokernels: layer {i} is the last, and no FFN boundary gives the final norm")  # fmt: skip
        return self.modules[i + 1].self_attn.pre_attn_norm

    def _stage_stored_experts(self, keep: bool) -> None:
        """Drop the kernel layers' stored MXFP4 experts from the device before SGLang sizes
        the KV cache, so the server holds the experts as a server without the monokernel
        does: SGLang keeps them beside its a4w4 preshuffled copy only for a monokernel,
        and (:func:`sglang_reads_stored_experts` false) its own paths read the preshuffled
        copy once ``native_dropped`` is set
        (``mxfp4_moe.prepare_a4w4_weights(keep_native=False)``).
        ``keep``: the launches' slices are gathered from them at the first bind, so they
        wait in host memory until then (``_build_experts``); else they go."""
        import time

        t0, moved = time.time(), 0
        for i in sorted(self.kernel_layers - self.bf16_layers):
            experts = getattr(getattr(self.modules[i], "mlp", None), "experts", None)
            params = [getattr(experts, n, None) for n in STORED_EXPERTS]
            if (
                experts is None
                or getattr(experts, "native_dropped", True)
                or any(p is None or p.numel() == 0 for p in params)
            ):
                continue
            for p in params:
                moved += p.numel() * p.element_size()
                p.data = _to_host(p.data) if keep else p.data.new_empty(0)
            experts.native_dropped = True
            if keep:
                self._host_layers.add(i)
        if moved:
            torch.cuda.empty_cache()
            logger.info(
                "Muse Spark TLX monokernels: rank %d stored experts %.1f GiB %s in %.1f s "
                "(SGLang's MoE reads its a4w4 copy)",
                self.rank, moved / 2**30,
                "moved to host for the first bind" if keep else "dropped",
                time.time() - t0,
            )  # fmt: skip

    def _bf16_operands(self, experts, lay) -> tuple:
        """A BF16 layer's launch operands: EP tiles (``bf16_expert_tiles``), or with
        ``TLX_BCS=1`` the column-split tiles (``bcs_expert_tiles``, collective)."""
        if BCS:
            return bcs_expert_tiles(experts, self.rank, self.npes, lay, self.device_group)
        return bf16_expert_tiles(experts, self.rank, self.npes, lay)

    def _build_bf16_tiles(self) -> None:
        """The BF16 layers' launch operands (``_bf16_operands``; EP: a copy of the rank's
        32 experts in N16 tiles, ``BF16_EP_BYTES`` a layer), local to the rank. Made at the
        build, before SGLang sizes the KV cache, so the copy counts against the static
        fraction: SGLang's own MoE goes on reading the row-major experts (prefill, extend
        and every step the spec does not route), so they stay, and the copy is extra."""
        import time

        from sgl_amd_mono.muse_spark.muse_tlx import experts as ex

        if not self.bf16_layers:
            return
        lay = ex.prepared_layout(self.npes)
        t0 = time.time()
        for i in sorted(self.bf16_layers):
            experts = self.modules[i].mlp.experts
            start = int(self.modules[i].mlp.local_expert_start)
            if start != self.rank * BF16_EP_LOCAL:
                raise ValueError(f"layer {i}: BF16 experts from {start} on rank {self.rank}: EP's contiguous {BF16_EP_LOCAL} a rank")  # fmt: skip
            self.layers[i] = dataclasses.replace(self.layers[i], experts=self._bf16_operands(experts, lay))
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        logger.info(
            "Muse Spark TLX monokernels: rank %d BF16 EP tiles %.1f GiB (layers %s) in %.1f s, before SGLang sizes the KV cache",
            self.rank, BF16_EP_BYTES * len(self.bf16_layers) / 2**30, sorted(self.bf16_layers), time.time() - t0,
        )  # fmt: skip

    def _build_experts(self) -> None:
        """This rank's slices of every expert for every kernel layer (MoE TP8 / EP1 out
        of the server's EP8 experts, ``experts.tp_slices``: w2 sliced along K, in the
        kernels' MXFP4 layout), ~0.8 GiB a layer. Collective and eager (the first
        bind); the ranks first agree that the memory outside SGLang's static fraction
        holds them, so no rank runs out of memory inside an all-to-all."""
        import time

        import torch.distributed as dist

        from sgl_amd_mono.muse_spark.muse_tlx import experts as ex

        lay = ex.prepared_layout(self.npes)
        per_layer = ex.layer_bytes(self.npes)
        mx_layers = self.kernel_layers - self.bf16_layers
        # the BF16 EP layers' tiles are the build's (``_build_bf16_tiles``), unless a test
        # dropped them: then here, outside the static fraction
        bf16_todo = sorted(i for i in self.bf16_layers if self.layers[i].experts is None)  # fmt: skip
        # + one layer's temporaries (and its stored experts, when they come from host)
        need = per_layer * len(mx_layers) + BF16_EP_BYTES * len(bf16_todo)
        need += (6 if self._host_layers else 4) * per_layer if mx_layers else 0
        free = torch.cuda.mem_get_info(self.device)[0]
        free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)  # fmt: skip
        ok = torch.tensor([int(free >= need)], dtype=torch.int32)
        if self.npes > 1:
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.cpu_group)
        if not ok.item():
            raise RuntimeError(
                f"Muse Spark TLX monokernels: the expert slices need {need / 2**30:.1f} GiB "
                f"outside SGLang's static fraction, rank {self.rank} has {free / 2**30:.1f} GiB "
                "(or another rank less): lower --mem-fraction-static"
            )
        t0 = time.time()
        for i in bf16_todo:
            experts = self.modules[i].mlp.experts
            start = int(self.modules[i].mlp.local_expert_start)
            if start != self.rank * BF16_EP_LOCAL:
                raise ValueError(f"layer {i}: BF16 experts from {start} on rank {self.rank}: EP's contiguous {BF16_EP_LOCAL} a rank")  # fmt: skip
            self.layers[i] = dataclasses.replace(self.layers[i], experts=self._bf16_operands(experts, lay))
        for i in sorted(mx_layers):
            experts = self.modules[i].mlp.experts
            start = int(self.modules[i].mlp.local_expert_start)
            local = experts.w13_weight.shape[0]
            if local * self.npes != ex.EXPERTS or start != self.rank * local:
                raise ValueError(f"layer {i}: {local} experts a rank from {start} on rank {self.rank}: the slices take EP's contiguous {ex.EXPERTS // self.npes} a rank")  # fmt: skip
            on_host = i in self._host_layers
            got = ex.tp_slices(experts, self.rank, self.npes, self.device_group, self.device if on_host else None)  # fmt: skip
            if on_host:  # their only reader: the host copy goes
                for n in STORED_EXPERTS:
                    p = getattr(experts, n)
                    p.data = p.data.new_empty(0)
            for t, (name, (shape, stride)) in zip(got, lay.items()):
                if tuple(t.shape) != shape or t.stride() != stride:
                    raise RuntimeError(f"layer {i} {name}: {tuple(t.shape)} {t.stride()}, compiled for {shape} {stride}")  # fmt: skip
            self.layers[i] = dataclasses.replace(self.layers[i], experts=got)
        torch.cuda.synchronize(self.device)
        logger.info(
            "Muse Spark TLX monokernels: rank %d expert slices %.1f GiB in %.1f s",
            self.rank, (per_layer * len(mx_layers) + BF16_EP_BYTES * len(bf16_todo)) / 2**30, time.time() - t0,
        )  # fmt: skip

    def jit_entries(self) -> int:
        """The layer kernel's compiled binaries in this process (Triton's in-memory cache,
        every device): a launch whose key is new adds one."""
        layer, _ = self._kernels()
        caches = layer.tlx_muse_spark_layer_gfx950.device_caches
        return sum(len(c[0]) for c in caches.values())

    def _call(self, i: int, *, full: bool, rows: int, chain: int, whole: bool, ops, compile_only: bool, tap=None, tap_slot=None, own: bool = True, nxt_qkvg: bool = False):  # fmt: skip
        """``kernels.muse_spark.layer.launch_layer`` of layer ``i`` (``ops``: the pack's
        ``kernel_args``) on the current stream: ``rows`` rows of requests of ``chain``
        (1: one-token decode requests, in the kernel's per-kind mode). ``tap``: the
        DFlash2 aux ``[rows, captures, HIDDEN]`` bf16 the launch stores slot ``tap_slot``
        of (``None``: no tap)."""
        layer, _ = self._kernels()
        attn_ops, moe_ops = ops
        # MWT: a launch with a next kernel layer (part rows out) warms that layer's q | k | v rows into the MALL
        nxt = None if whole or nxt_qkvg else self.layers.get(i + 1)
        if nxt is not None and not getattr(self, "_mwt_logged", False):
            # a one-time log of TLX_MWT: the first launch that has a next layer says whether it plans the mw stage
            self._mwt_logged = True
            logger.info("MWT %s layer=%d rank=%d", "on: warm_next passed (mw stage planned)" if MWT else "off: no warm_next (no mw stage)", i, self.rank)  # fmt: skip
        if (not own or nxt_qkvg) and self._proj is None:
            self._proj = torch.zeros(2, CHAIN_ROWS, PROJ_WORDS, dtype=torch.int32, device=self.device)
        return layer.launch_layer(
            self.scratch, self.step, i, self.peers.addresses, attn_ops, moe_ops,
            tap, tap_slot,  # a DFlash2 tap: the launch stores bf16(h'') into the aux slot
            None if own else self._proj[i & 1, :rows],  # proj_in: the previous launch's qnext
            self._proj[(i + 1) & 1, :rows] if nxt_qkvg else None,  # proj_out: this launch's qnext
            self.layers[i + 1].qkvg if nxt_qkvg else None,  # next_qkvg: the next layer's fused weight
            self.rank, full, rows, chain,
            whole, i in self.bf16_layers,  # bf16_experts: BF16 experts (moe_ep)
            compile_only,
            multi_req=None,  # the per-kind mode (layer.served_multi_req)
            kv_page=self.kv[1], window=self.kv[2],
            warm_next=None if (nxt is None or not MWT) else nxt.qkvg,
        )  # fmt: skip

    def _layers_of(self, key: tuple) -> list:
        """The kernel layers that launch variant ``key`` serves."""
        full = key[0]
        js = [j for j in sorted(self.kernel_layers) if self.layers[j].full == full]
        if key[3] == 2:  # F2': the model's last layer only
            js = [j for j in js if j + 1 == len(self.modules)]
        if len(key) == 7:  # (..., own, nxt): the layers of that qnext role
            js = [j for j in js if self._plan_of(j, key[1], key[2]) == tuple(key[5:])]
        return js

    def _plan_of(self, i: int, rows: int, chain: int) -> tuple[bool, bool]:
        """Layer ``i``'s launch on ``rows`` rows of requests of ``chain``: ``(own, nxt)`` (``projection``)."""
        return projection(i, rows, self.kernel_layers, self.bf16_layers, self.qnext, chain)

    def _compile(self, key: tuple, i: int | None = None, bound: bool = False) -> None:
        """Compile one launch variant ``(full, rows, chain, whole, tap)`` for this process
        without running it (layer ``i``, its first layer by default), on stand-in operands
        of the served dtypes, alignments and strides (Triton specializes on them): the
        experts' from ``prepared_layout``, the page table's row stride the constant
        ``TABLE_STRIDE``. ``bound``: on the layer's real caches and expert slices (their
        storage sizes are in the key on AMD), the per-step tensors still stand-ins."""
        from sgl_amd_mono.muse_spark.muse_tlx.experts import prepared_layout

        full, rows, chain, whole, tapped, *pn = key
        own, nq = pn if pn else (True, False)
        if i is None:  # the first layer of each expert kind
            for j in {j in self.bf16_layers: j for j in reversed(self._layers_of(key))}.values():
                self._compile(key, j, bound)
            return
        w, dev = self.layers[i], self.device

        def stand_in(dtype, stride=(1,)):
            return torch.zeros(64, dtype=dtype, device=dev).as_strided((1,) * len(stride), stride)  # fmt: skip

        if bound:
            experts = w.experts
            k_cache, v_cache = self.caches[i][:2]
        elif i in self.bf16_layers:  # BF16 N16 tiles [32 x rows, 4096], the MXFP4 scales' strides
            lay = prepared_layout(self.npes)
            w13s, w2s = (stand_in(torch.uint8, lay[n][1]) for n in ("s13", "s2"))
            # w13's tiles are 2 GiB, past the 2 GiB - 1 a buffer op reaches (a key on AMD):
            # the stand-in's storage too (allocated, never written)
            w13 = torch.empty(BF16_EP_BYTES * 2 // 3 // 2, dtype=torch.bfloat16, device=dev)
            w13 = w13.as_strided((1, 1), (BF16_EP_HIDDEN, 1))
            experts = (w13, w13s, stand_in(torch.bfloat16, (BF16_EP_INTER, 1)), w2s)
        else:
            experts = tuple(stand_in(torch.uint8, stride) for _, stride in prepared_layout(self.npes).values())  # fmt: skip
        if not bound:
            k_cache, v_cache = stand_in(self.kv[0]), stand_in(self.kv[0])
        # several requests read the runner's tables (``_step_tables``): at the bind, their
        # row stride (Triton keys it as TABLE_STRIDE, both multiples of 16)
        stride = self._tables.stride(1) if bound and rows // chain > 1 else TABLE_STRIDE
        ops = w.kernel_args(
            h=stand_in(torch.float32), a=stand_in(torch.bfloat16), seq_len=stand_in(torch.int32),
            slot=stand_in(torch.int32), page_table=stand_in(torch.int32), table_stride=stride,
            k_cache=k_cache, v_cache=v_cache, h_out=stand_in(torch.float32),
            a_out=stand_in(torch.bfloat16), experts=experts, tlf=TLF and rows <= TLF_ROWS,
        )  # fmt: skip
        # the tap's stand-in: bf16, a row stride and a slot column that are multiples of 16 like
        # the served aux's (captures x HIDDEN, slot x HIDDEN)
        tap = torch.zeros(64, dtype=torch.bfloat16, device=dev).as_strided((1, 2, 16), (32, 16, 1)) if tapped else None  # fmt: skip
        self._call(i, full=full, rows=rows, chain=chain, whole=whole, ops=ops, compile_only=True, tap=tap, tap_slot=1 if tapped else None, own=own, nxt_qkvg=nq)  # fmt: skip

    def _compile_bound(self) -> None:
        """The bind's compiles: every layer's variants on its real caches and experts
        (cache hits unless a storage over 2 GiB changes the key), then the count
        ``end_step`` watches."""
        import time

        t0, before = time.time(), self.jit_entries()
        for key in sorted(self._compiled):
            for i in self._layers_of(key):
                self._compile(key, i, bound=True)
        self._jit_entries = self.jit_entries()
        if self._jit_entries != before:
            logger.warning(
                "Muse Spark TLX monokernels: rank %d compiled %d variants again at the bind (%.1f s): a cache or an expert slice is not within 2 GiB",
                self.rank, self._jit_entries - before, time.time() - t0,
            )  # fmt: skip

    def _launch_layer(
        self, i: int, *, rows: int, chain: int, whole: bool, tap=None, tap_slot=None, **operands
    ) -> None:
        """Layer ``i``'s persistent launch on the current stream (graph capturable)."""
        own, nq = self._plan_of(i, rows, chain)
        if not own and self._proj_for != i:
            raise RuntimeError(f"Muse Spark TLX launch: layer {i} reads a projection handed to layer {self._proj_for}")  # fmt: skip
        self._proj_for = i + 1 if nq else None
        if self.fault_skip():
            return
        w = self.layers[i]
        self._call(i, full=w.full, rows=rows, chain=chain, whole=whole, ops=w.kernel_args(**operands, tlf=TLF and rows <= TLF_ROWS), compile_only=False, tap=tap, tap_slot=tap_slot, own=own, nxt_qkvg=nq)  # fmt: skip

    def fault_skip(self) -> bool:
        """Count a launch; whether the fail-stop test hook skips it: on the armed rank,
        the launch after ``after`` launches (``SGLANG_AMD_MONO_FAULT_INJECT``)."""
        n, self.launches = self.launches, self.launches + 1
        if self.fault is None or n != self.fault[1]:
            return False
        logger.warning(
            "Muse Spark TLX monokernels: rank %d skips launch %d (SGLANG_AMD_MONO_FAULT_INJECT)",
            self.rank, n,
        )  # fmt: skip
        return True

    def set_deadline(self, seconds: float) -> None:
        """Every wait's deadline: the polls' retries (``retries_for``), compiled in."""
        self.deadline_s = float(seconds)
        self.retries = retries_for(seconds)
        if self.use_kernels:
            _, mailbox = self._kernels()
            # read when a poll's asm is generated, i.e. by the compiles that follow
            mailbox.MAX_RETRIES = self.retries

    def variants(self, rows: int, q_len: int) -> set:
        """The launch variants a step of ``rows`` rows can run, ``(full, rows, chain
        (q_len), whole rows out, DFlash2 tap)``: whole rows at the last kernel layer or in
        check mode; a tapped launch keeps owned columns and stores the aux row (the taps
        are set after the build, so every kind with a kernel successor compiles it)."""
        if not (
            self.use_kernels
            and rows <= CHAIN_ROWS
            and rows % q_len == 0
            and rows // q_len <= max_requests(q_len)
        ):
            return set()
        out = set()
        for i in sorted(self.kernel_layers):
            full = self._is_full(i)
            pn = self._plan_of(i, rows, q_len)
            role = () if pn == (True, False) else pn  # qnext roles key (..., own, nxt): served precompiles them too
            out.add((full, rows, q_len, True, False) + role)
            if F2P and not CHECK and i + 1 == len(self.modules):
                out.add((full, rows, q_len, 2, False) + role)
            if i + 1 in self.kernel_layers and not CHECK:
                out.add((full, rows, q_len, False, False) + role)
                out.add((full, rows, q_len, False, True) + role)
        return out

    def precompile(self, rows: int, q_len: int = 1) -> None:
        """Compile every launch variant of a width (the spec's build, then a CPU barrier:
        a first launch must not wait on a rank still compiling)."""
        no_capture("a compile")
        for key in sorted(self.variants(rows, q_len)):
            if key not in self._compiled:
                self._compile(key)
                self._compiled.add(key)
        if self.bf16_layers and self.device.type == "cuda":
            # the BF16 EP compiles' 2 GiB w13 stand-in goes back before SGLang sizes the KV cache
            torch.cuda.empty_cache()

    # ---------------------------------------------------------------- caches
    def cache_reasons(self, backend, pool) -> list[str]:
        """Why the kernels cannot read this backend's caches (empty: they can)."""
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

        if not isinstance(backend, AiterAttnBackend):
            return [
                f"attention backend {type(backend).__name__}, the kernels read the aiter backend's caches"
            ]
        why = []
        if (backend.kv_cache_dtype, backend.page_size) not in CACHES:
            why.append(
                f"KV cache {backend.kv_cache_dtype} in {backend.page_size}-key pages, "
                f"the kernels read {sorted((str(d), p) for d, p in CACHES)}"
            )
        elif (
            self.kv is not None
            and (backend.kv_cache_dtype, backend.page_size) != self.kv[:2]
        ):
            why.append(f"KV cache {backend.kv_cache_dtype} in {backend.page_size}-key pages, the launches were compiled for {self.kv[:2]}")  # fmt: skip
        if not backend.use_sliding_window_kv_pool or type(pool).__name__ != "SWAKVPool":
            return why + [
                f"KV pool {type(pool).__name__}, the kernels read the sliding-window pool"
            ]
        m = pool.full_to_swa_index_mapping
        if (
            m is None
            or m.dtype not in (torch.int32, torch.int64)
            or not m.is_contiguous()
        ):
            why.append("no contiguous int32 / int64 full-to-SWA slot table")
        for name in ("k_scale", "v_scale"):
            s = getattr(backend, name, None)
            if s is not None and (
                not isinstance(s, torch.Tensor) or s.numel() != 1 or float(s) != 1.0
            ):
                why.append(f"backend {name} {s}: the kernels read fp8 at unit scale")
        for i, layer in enumerate(self.modules):
            attn = layer.self_attn.attn
            _, is_swa = pool.layers_mapping[attn.layer_id]
            if is_swa != (attn.sliding_window_size == WINDOW):
                why.append(f"layer {i}: pool {'sliding' if is_swa else 'full'} vs window {attn.sliding_window_size}")  # fmt: skip
            k, v = pool.get_kv_buffer(attn.layer_id)
            for t, what in ((k, "K"), (v, "V")):
                if not (t.is_contiguous() and t.dim() == 3 and tuple(t.shape[-2:]) == (LOCAL_KV_HEADS, HEAD_DIM)):  # fmt: skip
                    why.append(f"layer {i} {what} cache: {t.dtype} {tuple(t.shape)} {t.stride()}, want contiguous [*, {LOCAL_KV_HEADS}, {HEAD_DIM}]")  # fmt: skip
                elif t.dtype != backend.kv_cache_dtype:
                    why.append(f"layer {i} {what} cache: {t.dtype}, the backend's {backend.kv_cache_dtype}")  # fmt: skip
        return why

    def bind(self, backend, pool) -> None:
        """The layers' caches, windows and the SWA slot table, after SGLang sized them;
        the expert slices (collective, eager: the first routed forward)."""
        no_capture("the caches bound")
        self.caches, self.windows = [], []
        for layer in self.modules:
            attn = layer.self_attn.attn
            _, is_swa = pool.layers_mapping[attn.layer_id]
            k, v = pool.get_kv_buffer(attn.layer_id)
            self.caches.append((k, v, bool(is_swa)))
            w = int(attn.sliding_window_size or -1)
            self.windows.append(w if w > 0 else 0)
        self.swa_map = pool.full_to_swa_index_mapping
        self.backend, self.pool = backend, pool
        if self.use_kernels and self._tables is None:
            # a multi-request step's page tables at a fixed row stride (``TABLE_STRIDE``)
            pages = -(-int(backend.max_num_pages) // 16) * 16
            self._tables = torch.zeros(2, MAX_REQUESTS, pages, dtype=torch.int32, device=self.device)  # fmt: skip
        if self.use_kernels:
            if self.kv[2] not in {w for w in self.windows if w > 0}:
                raise RuntimeError(f"Muse Spark TLX monokernels: sliding window {sorted(set(self.windows))}, compiled for {self.kv[2]}")  # fmt: skip
            if any(w.experts is None for w in self.layers.values()):
                self._build_experts()
            self._compile_bound()

    # ---------------------------------------------------------------- launches
    def _step_ops(self, rows: int, q_len: int, forward_batch, stream=None, h=None) -> tuple:
        """This step's row lengths and full / SWA write slots (int32 ``[rows]``), made at
        its first kernel launch (in the graph when capturing) and shared by its layers.
        With ``h`` (``STEP_PREP``), the same launch also copies the rank's columns of
        ``stream`` into it."""
        if self._ops is None and STEP_PREP:
            self._ops = self._step_prep(rows, q_len, forward_batch, stream, h)
        if self._ops is None:
            verify = forward_batch.forward_mode.is_target_verify()
            loc = forward_batch.out_cache_loc
            self._ops = (
                rows,
                q_len,
                row_lengths(forward_batch.seq_lens, rows, q_len, verify),
                write_slots(loc, rows, None),
                write_slots(loc, rows, self.swa_map),
                self._step_tables(rows // q_len),
            )
        if self._ops[:2] != (rows, q_len):
            raise RuntimeError(f"Muse Spark TLX launch: {rows} rows of {q_len} in a step of {self._ops[:2]}")  # fmt: skip
        return self._ops[2:]

    def _step_prep(self, rows: int, q_len: int, forward_batch, stream, h) -> tuple:
        """``_step_ops``'s tuple from one ``step_prep`` launch: the same row lengths, slots
        and tables as ``row_lengths`` / ``write_slots`` / ``_step_tables``."""
        from .step_prep import step_prep

        requests = rows // q_len
        meta = self.backend.forward_metadata
        tables = {}
        if requests == 1:
            out_tables = (page_table(meta, False, 1), page_table(meta, True, 1), TABLE_STRIDE)
        else:
            tables = dict(src_full=page_table(meta, False, requests), src_swa=page_table(meta, True, requests), dst_tables=self._tables)  # fmt: skip
            out_tables = (self._tables[0, :requests], self._tables[1, :requests], self._tables.stride(1))
        lens, slot_full, slot_swa = step_prep(
            seq_lens=forward_batch.seq_lens, out_cache_loc=forward_batch.out_cache_loc, swa_map=self.swa_map,
            rows=rows, q_len=q_len, verify=forward_batch.forward_mode.is_target_verify(),
            stream=stream if h is not None else None, h_dst=h, own0=self.rank * OWNED, **tables,
        )  # fmt: skip
        return rows, q_len, lens, slot_full, slot_swa if slot_swa is not None else slot_full, out_tables

    def _step_tables(self, requests: int) -> tuple:
        """This step's (full, SWA) page tables and their row stride: one request's
        SGLang tables as they are (row 0 read), several requests' copied into
        ``_tables`` (a fixed row stride, so every step shares the compiled variants)."""
        meta = self.backend.forward_metadata
        if requests == 1:
            return page_table(meta, False, 1), page_table(meta, True, 1), TABLE_STRIDE
        out = []
        for k, is_swa in enumerate((False, True)):
            src = page_table(meta, is_swa, requests)
            if src.shape[1] > self._tables.shape[2]:
                raise RuntimeError(f"Muse Spark TLX launch: {'SWA' if is_swa else 'full'} page table of {src.shape[1]} pages, the runner's hold {self._tables.shape[2]}")  # fmt: skip
            dst = self._tables[k, :requests]
            dst[:, : src.shape[1]].copy_(src)
            out.append(dst)
        return out[0], out[1], self._tables.stride(1)

    def _check_positions(self, positions, seq_len, rows: int) -> None:
        """Check mode, the first step: the launch derives positions from the row lengths
        (``seq_len - 1``); SGLang's positions must agree."""
        if self._positions_checked or positions is None:
            return
        self._positions_checked = True
        got = positions[:rows].to(torch.int64).cpu()
        want = seq_len.to(torch.int64).cpu() - 1
        if not torch.equal(got, want):
            logger.warning("monokernel tlx check: positions %s, the launch's seq_len - 1 %s", got.tolist(), want.tolist())  # fmt: skip

    def launch(
        self,
        *,
        i: int,
        rows: int,
        q_len: int,
        positions,
        forward_batch,
        stream,
        attn_input,
        pre_norm_dtype,
        aux=None,
        aux_slot: int = -1,
    ):
        """Layer ``i`` on ``rows`` rows (``q_len`` a request): (stream, next layer's
        attention input). With ``aux`` and ``aux_slot >= 0``, the layer's residual out
        (bf16) goes to ``aux[:, slot * HIDDEN : (slot + 1) * HIDDEN]``. ``pre_norm_dtype``
        (the last layer's, bf16): the stream is rounded to it before the final norm, as
        SGLang's boundary does; a kernel layer's launch then writes whole rows and the
        norm runs here (``FusedPostNormResidualPreNorm.forward_native``'s math), or with ``F2P`` in the launch."""
        if not (self.use_kernels and i in self.kernel_layers and rows % q_len == 0):
            # (a kernel layer's successor: the launch wrote whole rows, ``_owned`` is None)
            assert self._owned is None, f"layer {i}: residual columns still owned"
            out = self.modules[i](
                positions, stream, forward_batch, attn_input=attn_input,
                ffn_boundary=self.boundaries[i], pre_norm_dtype=pre_norm_dtype,
            )  # fmt: skip
            if aux is not None and aux_slot >= 0:
                aux[:, aux_slot * HIDDEN : (aux_slot + 1) * HIDDEN].copy_(out[0])
            # newer SGLang layers also return an FP8 copy of the next attention input
            return out[0], out[1]
        if self.pool is None:
            raise RuntimeError("Muse Spark TLX monokernels: launch before bind")
        if rows > CHAIN_ROWS or rows // q_len > max_requests(q_len):
            raise RuntimeError(f"Muse Spark TLX launch: {rows} rows of {q_len} a request, the launch takes {CHAIN_ROWS} rows of up to {max_requests(q_len)} requests")  # fmt: skip
        if not (stream.dtype == torch.float32 and stream.is_contiguous() and tuple(stream.shape) == (rows, HIDDEN)):  # fmt: skip
            raise RuntimeError(f"Muse Spark TLX launch: stream {tuple(stream.shape)} {stream.dtype}")  # fmt: skip
        if not (attn_input.dtype == torch.bfloat16 and attn_input.is_contiguous() and tuple(attn_input.shape) == (rows, HIDDEN)):  # fmt: skip
            raise RuntimeError(f"Muse Spark TLX launch: attention input {tuple(attn_input.shape)} {attn_input.dtype}")  # fmt: skip
        k_cache, v_cache, is_swa = self.caches[i]
        # this rank's residual columns: the previous launch's, or sliced off whole rows
        # (into the other parity's buffer: the outputs never alias the inputs); at a step's
        # first launch ``step_prep`` slices them (``STEP_PREP``)
        h = self._owned if self._owned is not None else self._own[(i + 1) & 1, :rows]
        prep_h = STEP_PREP and self._ops is None and self._owned is None
        tlf = TLF and rows <= TLF_ROWS
        if tlf:
            # [TLF] whole rows in: the previous launch's, the stream itself (a step's first launch), or a copy of
            # the stream when this launch writes the stream (the outputs never alias the inputs)
            prep_h = False
            if self._owned is None:
                h = self._whole[(i + 1) & 1, :rows] if whole_rows(i, self.kernel_layers, CHECK and not capturing()) else stream
        seq_len, slot_full, slot_swa, (table_full, table_swa, stride) = self._step_ops(
            rows, q_len, forward_batch, stream=stream, h=h if prep_h else None
        )  # fmt: skip
        tapped = aux is not None and aux_slot >= 0
        checked = CHECK and not capturing()
        if checked:
            self._check_positions(positions, seq_len, rows)
        whole = whole_rows(i, self.kernel_layers, checked)
        if whole and pre_norm_dtype == torch.bfloat16 and self._f2p_folds(i, checked):
            whole = 2  # F2': the launch's a_out is the final norm
        # a tap on an owned-columns launch is the kernel's (bf16(h'') stored per task); on a
        # whole-rows one (SGLang's successor, check mode) the rows are copied
        tap = aux.unflatten(1, (-1, HIDDEN)) if tapped and not whole else None
        if tlf:
            if self._owned is None and h is not stream:
                h.copy_(stream)
            h_out = stream if whole else self._whole[i & 1, :rows]
        else:
            if self._owned is None and not prep_h:
                h.copy_(stream[:, owned(self.rank)])
            h_out = stream if whole else self._own[i & 1, :rows]
        a_out = self._attn[i & 1, :rows]
        self._launch_layer(
            i, rows=rows, chain=q_len, whole=whole, h=h, a=attn_input, h_out=h_out, a_out=a_out,
            seq_len=seq_len, slot=slot_swa if is_swa else slot_full,
            page_table=table_swa if is_swa else table_full,
            table_stride=stride, k_cache=k_cache, v_cache=v_cache,
            tap=tap, tap_slot=aux_slot if tap is not None else None,
        )  # fmt: skip
        if tapped and tap is None:
            aux[:, aux_slot * HIDDEN : (aux_slot + 1) * HIDDEN].copy_(h_out)
        self._owned = None if whole else h_out
        if pre_norm_dtype is not None:
            # the final norm of the whole rows (the launch normed the fp32 rows; SGLang
            # rounds them to pre_norm_dtype first)
            if not whole:
                raise RuntimeError(f"Muse Spark TLX launch: layer {i} rounds to {pre_norm_dtype} before its norm, its launch keeps owned columns")  # fmt: skip
            if whole == 2 or self._final_norm_folds(i, checked):
                return stream, a_out
            return stream, self._final_norm(i, stream, pre_norm_dtype)
        return stream, a_out

    def _final_norm_folds(self, i: int, checked: bool) -> bool:
        """Whether layer ``i``'s launch output stands for the final norm (``FINAL_NORM_IN_LAUNCH``):
        not in check mode (it compares SGLang's math), and only with the kernels' eps."""
        if not FINAL_NORM_IN_LAUNCH or checked:
            return False
        b = self.boundaries[i]
        eps = getattr(getattr(b, "_pre_norm", None), "eps", None)
        folds = eps is not None and abs(float(eps) - _KERNEL_PRE_EPS) < 1e-12
        if not getattr(self, "_final_norm_logged", False):
            self._final_norm_logged = True
            logger.info("Muse Spark TLX monokernels: rank %d final norm (eps %s) %s", self.rank, eps, "in the last launch" if folds else "as SGLang's torch norm")  # fmt: skip
        return folds

    def _f2p_folds(self, i: int, checked: bool) -> bool:
        """Whether layer ``i``'s launch computes the final norm of bf16(h'') (``F2P``): the model's last layer, not
        in check mode, and only with the kernels' eps."""
        if not F2P or checked or i + 1 != len(self.modules):
            return False
        eps = getattr(getattr(self.boundaries[i], "_pre_norm", None), "eps", None)
        folds = eps is not None and abs(float(eps) - _KERNEL_PRE_EPS) < 1e-12
        if not getattr(self, "_f2p_logged", False):
            self._f2p_logged = True
            logger.info("Muse Spark TLX monokernels: rank %d final norm (eps %s) %s", self.rank, eps, "of bf16(h'') in the last launch (F2')" if folds else "as SGLang's torch norm")  # fmt: skip
        if folds and not getattr(self, "_f2p_fold_logged", False):
            self._f2p_fold_logged = True
            logger.info("F2P folded layer=%d eps=%s rank=%d", i, eps, self.rank)
        return folds

    def _final_norm(self, i: int, stream, dtype):
        """Layer ``i``'s output norm of ``stream`` rounded to ``dtype``, in bf16: SGLang's
        boundary math (``pre_norm(new_stream.to(pre_norm_dtype)).to(bf16)``)."""
        b = self.boundaries[i]
        if b is None:
            raise RuntimeError(f"Muse Spark TLX launch: layer {i} has no FFN boundary for its final norm")  # fmt: skip
        return b._pre_norm(stream.to(dtype)).to(torch.bfloat16)

    def end_step(self) -> None:
        """The next step's tag, enqueued after this step's last launch; on an eager step,
        the no-compile watch (``jit_entries``)."""
        self.step.add_(1)
        self._owned = None
        self._ops = None
        if self._jit_entries is not None and not capturing():
            n = self.jit_entries()
            if n != self._jit_entries:
                logger.error(
                    "Muse Spark TLX monokernels: rank %d compiled %d launch variants while serving (a launch key the build did not compile)",
                    self.rank, n - self._jit_entries,
                )  # fmt: skip
                self._jit_entries = n
