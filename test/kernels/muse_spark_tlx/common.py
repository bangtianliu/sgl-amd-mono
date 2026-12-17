# SPDX-License-Identifier: Apache-2.0
"""What the Muse Spark TLX kernel checks share, at TP8 (one process a rank).

* ``Model``: a rank's synthetic decoder layers in SGLang's ROCm Muse Spark layouts, the
  modules ``MuseTlxRunner`` packs (``pack.pack_layer``) and slices the EP8 experts of
  (``experts.tp_slices``): layers 0 and 3 SGLang's, layer 1 sliding, layer 2 full.
* ``Case``: a step's requests in SGLang's paged layout: per request its lengths, its
  rows of the full pool's ``kv_indices`` and the SWA pool's ``swa_page_table`` (16-key
  pages, by absolute position), ``out_cache_loc`` and the full-to-SWA slot table; and
  the FP8 e4m3 K / V caches, with poison (+448) where no row may attend.
* ``reference``: a torch transcription of SGLang's ops for the decoder layer
  (``rocm_muse_spark``), adapted from the FlyDSL kernels' references
  (``test_muse_spark_k1/k2/k3/kattn.py``): q | k | v | gate, the q / k norm and RoPE,
  SGLang's FP8 K / V write, the paged attention with the window, the output norm-gate,
  o_proj and the TP all-reduce, the residual gate, the router and top-8, the pooler, the
  A4W4 experts, the unpooler and the FFN boundary. Its dot products are FP64 (exact sums,
  then SGLang's roundings).
* the launch's own values from its mailboxes (``mailbox``), and the error stats.

Imports torch, ``torch.distributed`` and ``sgl_amd_mono`` only (no SGLang).
"""

from __future__ import annotations

import dataclasses
import os
import sys
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sgl_amd_mono.muse_spark.gfx950.config import (
    EXPERTS,
    HEAD_DIM,
    HIDDEN,
    INTER,
    LOCAL_EXPERTS,
    LOCAL_KV_HEADS,
    LOCAL_Q_HEADS,
    MOE_HIDDEN,
    POST_EPS,
    Q_K,
    QK_SCALE,
    QKVG_ROWS,
    RMS_EPS,
    ROUTE_EPS,
    ROUTE_SCALE,
    ROUTER_MULT,
    SOFTMAX_SCALE,
    TOP_K,
    WINDOW,
)
from sgl_amd_mono.muse_spark.muse_tlx import check
from sgl_amd_mono.muse_spark.muse_tlx import runner as R

TP = 8  # the launch is built for TP8 only
BF, F32, F64, FP8 = torch.bfloat16, torch.float32, torch.float64, torch.float8_e4m3fn
PAGE = 16  # the served cache: FP8 e4m3 in 16-key pages
KV_OFF, V_OFF, G_OFF = Q_K, Q_K + 128, Q_K + 256
SLOTS = 1 << 20  # slots of each kernel layer's K / V cache (65536 pages)
MAX_PAGES = (
    8192  # a request's page-table row (131072 keys); the runner's tables hold it
)
POSITIONS = 65536  # the RoPE table's positions
THETA = 500000.0
POISON_BITS = 0x7E  # +448, e4m3's largest value: a key or value no row may attend
# V at the attended range's edges: with ~1 / keys of the softmax mass, an edge key carries
# ~32 / keys of the output, against V's ~1.5 / sqrt(keys): dropping it moves z far
EDGE_V = 32.0
SLIDING, FULL = 1, 2  # the kernel layers: one of each kind
LAYERS = 4
# The router's spread: logits of std ~5.5, so 0.177 x logit has std ~1 and the top-8
# boundary sits where the sigmoid is steep (choices ~1e-2 apart), not where it saturates.
ROUTER_STD = 0.06
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def setup():
    """This rank's device and its CPU (gloo) group; NCCL is the default group, the
    expert slices' all-to-all."""
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    torch.backends.cuda.matmul.allow_tf32 = False
    return rank, torch.device("cuda", rank), dist.new_group(backend="gloo")


def finish(fails, dev):
    """Print this rank's failures, then exit nonzero on every rank if any failed."""
    if fails:
        print(f"rank {dist.get_rank()} FAILED:\n  " + "\n  ".join(fails), flush=True)
    bad = torch.tensor([int(bool(fails))], device=dev)
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if dist.get_rank() == 0:
        print("ALL PASS" if not bad.item() else "FAILED", flush=True)
    dist.destroy_process_group()
    if bad.item():
        sys.exit(1)


def gen(dev, seed):
    return torch.Generator(device=dev).manual_seed(seed)


def randn(g, *shape, scale=1.0, dtype=BF):
    return (torch.randn(*shape, generator=g, device=g.device) * scale).to(dtype)


def cos_sin(dev):
    """SGLang's RotaryEmbedding table (interleaved pairs): FP32 ``[positions, 64]``, cos | sin."""
    inv = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=F64) / HEAD_DIM))
    freqs = torch.arange(POSITIONS, dtype=F64)[:, None] * inv[None, :]
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(F32).to(dev)


# ---------------------------------------------------------------------------- the model
def expert_bytes(layer, e, dev):
    """Expert ``e`` of ``layer`` as SGLang stores Quark MXFP4 experts: packed E2M1 w13
    ``[2 INTER, MOE_HIDDEN / 2]`` (gate rows, then up rows; the low nibble the even k)
    and w2 ``[MOE_HIDDEN, INTER / 2]``, E8M0 scales a 32-value group. Scales 2^-9 .. 2^0,
    so the products stay finite in BF16. Drawn from its own seed: any rank makes any
    expert (the reference needs the picked ones, the runner a rank's 32)."""
    g = gen(dev, 1_000_000 * layer + e)

    def u8(*shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, generator=g, device=dev, dtype=torch.uint8)

    return (
        u8(2 * INTER, MOE_HIDDEN // 2),
        u8(2 * INTER, MOE_HIDDEN // 32, lo=118, hi=128),
        u8(MOE_HIDDEN, INTER // 2),
        u8(MOE_HIDDEN, INTER // 32, lo=118, hi=128),
    )


# ``sentinel``: a rank's last local expert's last w13 values and last w2 value (the highest offsets
# of the rank's BF16 expert tiles) large, so a launch that drops them misses by thousands of ULPs
SENTINEL13, SENTINEL2 = 1024.0, 64.0


def expert_bf16(layer, e, dev, sentinel=False):
    """Expert ``e`` of ``layer`` as SGLang stores an unquantized (BF16, layers 0 and 61)
    expert: w13 ``[2 INTER, MOE_HIDDEN]`` (gate rows, then up rows) and w2
    ``[MOE_HIDDEN, INTER]``, from its own seed (as ``expert_bytes``)."""
    g = gen(dev, 1_000_000 * layer + e)
    w13, w2 = randn(g, 2 * INTER, MOE_HIDDEN, scale=0.02), randn(g, MOE_HIDDEN, INTER, scale=0.02)
    if sentinel and e % LOCAL_EXPERTS == LOCAL_EXPERTS - 1:
        w13[-1, -2:] = SENTINEL13
        w2[-1, -1] = SENTINEL2
    return w13, w2


def ref_expert(w, layer, xn, e, dev):
    """SGLang's unquantized expert ``e`` on the BF16 pre-expert rows ``xn``: its BF16 SiLU(gate)
    up (``mid``, ``[rows, INTER]``) and down output (``y``, ``[rows, MOE_HIDDEN]``)."""
    w13, w2 = (t.to(F64) for t in expert_bf16(layer, e, dev, w.sentinel))
    gu = (xn.to(F64) @ w13.T).to(BF).float()
    g, u = gu[:, :INTER], gu[:, INTER:]
    mid = (g * torch.sigmoid(g) * u).to(BF)
    return mid, (mid.to(F64) @ w2.T).to(BF)


def ep_probe(runner, i, full, rows, q_len, step):
    """A BF16 EP launch's ``mid`` (this rank's experts' SiLU(gate) up, BF16 ``[rows, TOP_K,
    INTER]`` by pick slot, garbage where the pick is another rank's) and ``rr`` (the down
    outputs of this rank's pooled columns from every source rank, BF16 ``[rows, 8 ranks,
    TOP_K, 512]``, by source and pick slot)."""
    from sgl_amd_mono.muse_spark.muse_tlx.kernels.muse_spark import layer

    plan = layer.layer_plan(full, rows, q_len, True, False, True, layer.served_multi_req(full, rows, q_len))  # fmt: skip
    s = runner.scratch
    r = torch.arange(rows, device=s.device)[:, None]
    words = s.view(torch.int32)
    at = 2 * (r * plan.row_pairs + plan.offset("mid")) + torch.arange(TOP_K * INTER // 2, device=s.device)[None, :]
    mid = words[at].contiguous().view(BF).reshape(rows, TOP_K, INTER)
    # rr is a peer region: the launch writes its copy by layer parity (``mailbox.Peers``)
    rr = plan.offset("rr") + (i & 1) * plan.peer_copy("rr")
    at = r * plan.row_pairs + rr + torch.arange(TP * TOP_K * R.OWNED // 2 // 2, device=s.device)[None, :]  # fmt: skip
    rr = (s[at] & 0xFFFFFFFF).to(torch.int32).contiguous().view(BF).reshape(rows, TP, TOP_K, R.OWNED // 2)  # fmt: skip
    return dict(mid=mid, rr=rr)


def dequant(packed, scales):
    """Packed E2M1 ``[N, K / 2]`` with E8M0 scales ``[N, K / 32]``: FP64 ``[N, K]``."""
    n = packed.shape[0]
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(n, -1)
    mag = torch.tensor(E2M1, dtype=F64, device=packed.device)[(codes & 7).long()]
    val = torch.where(codes & 8 != 0, -mag, mag)
    s = torch.ldexp(torch.ones(1, dtype=F64, device=packed.device), scales.to(torch.int32) - 127)  # fmt: skip
    return (val.reshape(n, -1, 32) * s[..., None]).reshape(n, -1)


def _param(t):
    return torch.nn.Parameter(t, requires_grad=False)


def _norm(t):
    """A MuseSpark1xRMSNorm's cached effective weight (``weight + gain_center``, BF16)."""
    return SimpleNamespace(_effective_weight_cache=t)


class FinalNorm:
    """The model's final norm as ``MuseSpark1xRMSNorm``: its cached effective weight (the
    pack reads it) and its forward, ``F.rms_norm`` with that weight (the runner's final norm
    after the last kernel layer, ``MuseTlxRunner._final_norm``)."""

    def __init__(self, t):
        self._effective_weight_cache = t

    def __call__(self, x):
        return F.rms_norm(x, (HIDDEN,), self._effective_weight_cache, RMS_EPS).to(x.dtype)


@dataclasses.dataclass
class Weights:
    """One kernel layer's weights for the reference: this rank's q | k | v | gate and
    o_proj shards, the replicated rest (norm gains as their effective BF16 weights)."""

    full: bool
    qkvg: torch.Tensor  # BF16 [2304, HIDDEN], q | k | v | gate of the rank's heads
    o: torch.Tensor  # BF16 [HIDDEN, 1024]
    router: torch.Tensor  # FP32 [HIDDEN, EXPERTS]
    bias: torch.Tensor  # FP32 [EXPERTS]
    pool: torch.Tensor  # BF16 [MOE_HIDDEN, HIDDEN]
    post: torch.Tensor  # BF16 [HIDDEN, MOE_HIDDEN]
    pre_ffn: torch.Tensor
    pre_exp: torch.Tensor
    pen: torch.Tensor
    post_ffn: torch.Tensor
    next_in: torch.Tensor  # the next layer's input norm
    alpha1: torch.Tensor
    beta1: torch.Tensor
    alpha2: torch.Tensor
    beta2: torch.Tensor
    cos_sin: torch.Tensor
    bf16_experts: bool = False  # BF16 experts, expert-parallel (as layers 0 and 61)
    sentinel: bool = False  # their last local experts' sentinels (``expert_bf16``)


# Opt-in ``MUSE_BENCH_ROUTING_PERSIST=1`` (unset: unchanged): residual gates alpha 1 and beta / PERSIST_BETA_DIV, so
# each layer's branches move the residual only a little and every layer of a chain routes rows as correlated as layer
# 1's (``MUSE_BENCH_ROUTING`` shapes layer 1's rows; the default gates decorrelate them within a layer or two).
PERSIST_BETA_DIV = 64.0


class Model:
    """Rank ``rank``'s four decoder layers as SGLang's modules (the runner reads these
    attributes), and the kernel layers' ``Weights``. ``bf16_experts``: the kernel layers'
    experts BF16 (as SGLang's layers 0 and 61), the launch's EP path (``moe_ep``).
    ``top_experts``: the router's bias +1 on every rank's last local expert (ids 31, 63, .., 255),
    so every row picks those 8 (the highest expert offsets of every rank's weights).
    ``ends``: every layer a kernel layer, as served: layer 0 full and layer 3 sliding with BF16
    EP experts (SGLang's layers 0 and 61), 1 sliding and 2 full MXFP4 between them, and the
    final norm after layer 3 (``final_norm``, the runner's FFN boundary of its last layer)."""

    def __init__(self, rank, dev, bf16_experts=False, top_experts=False, sentinel=False, ends=False):
        self.rank, self.dev, self.ends = rank, dev, ends
        table = cos_sin(dev)
        self.weights = {}
        self.modules = []
        self.full_layers = {0, FULL} if ends else {FULL, LAYERS - 1}
        kernel = range(LAYERS) if ends else (SLIDING, FULL)
        for i in range(LAYERS):
            full = i in self.full_layers
            bf = bf16_experts or (ends and i in (0, LAYERS - 1))  # this layer's experts BF16 EP
            gc = gen(dev, 1000 * i)  # replicated across the ranks
            gr = gen(dev, 1000 * i + 100 + rank)  # this rank's TP shard
            attn = SimpleNamespace(
                attn=SimpleNamespace(
                    layer_id=i, sliding_window_size=-1 if full else WINDOW
                ),
                rotary_emb=None if full else SimpleNamespace(cos_sin_cache=table),
                pre_attn_norm=_norm(
                    (1 + randn(gc, HIDDEN, scale=0.1, dtype=F32)).to(BF)
                ),
            )
            m = SimpleNamespace(self_attn=attn)
            self.modules.append(m)
            if i not in kernel:
                continue
            w = Weights(
                full=full,
                qkvg=randn(gr, QKVG_ROWS, HIDDEN, scale=0.02),
                o=randn(gr, HIDDEN, Q_K, scale=0.02),
                router=randn(gc, HIDDEN, EXPERTS, scale=ROUTER_STD, dtype=F32),
                bias=randn(gc, EXPERTS, scale=0.01, dtype=F32),
                pool=randn(gc, MOE_HIDDEN, HIDDEN, scale=0.02),
                post=randn(gc, HIDDEN, MOE_HIDDEN, scale=0.02),
                pre_ffn=(1 + randn(gc, HIDDEN, scale=0.1, dtype=F32)).to(BF),
                pre_exp=(1 + randn(gc, MOE_HIDDEN, scale=0.1, dtype=F32)).to(BF),
                pen=(1 + randn(gc, MOE_HIDDEN, scale=0.1, dtype=F32)).to(BF),
                post_ffn=(1 + randn(gc, HIDDEN, scale=0.1, dtype=F32)).to(BF),
                next_in=None,
                alpha1=torch.rand(HIDDEN, generator=gc, device=dev) * 0.5 + 0.5,
                beta1=torch.rand(HIDDEN, generator=gc, device=dev) * 0.5,
                alpha2=torch.rand(HIDDEN, generator=gc, device=dev) * 0.5 + 0.5,
                beta2=torch.rand(HIDDEN, generator=gc, device=dev) * 0.5,
                cos_sin=table,
                bf16_experts=bf,
                sentinel=sentinel,
            )
            if os.environ.get("MUSE_BENCH_ROUTING_PERSIST", "") == "1":
                # after the draws above: every other weight as without the knob
                for k in ("alpha1", "alpha2"):
                    setattr(w, k, torch.ones_like(getattr(w, k)))
                for k in ("beta1", "beta2"):
                    setattr(w, k, getattr(w, k) / PERSIST_BETA_DIV)
            fs = os.environ.get("MUSE_BENCH_FULL_ROUTER_SCALE", "")
            if fs and full:
                # Opt-in (unset: unchanged), test only: the full layers' router weights times this scale, after
                # the draws above. MUSE_BENCH_ROUTING calibrates its rho on the SLIDING router only, so at 1x8 the full
                # router on the same rows reached 45 distinct experts where served full layers route ~38 (p50 38, mean
                # 37.7, a served DFlash2 routing dump); a calibrated scale brings the full layers to ~38.
                w.router = w.router * float(fs)
            if top_experts:
                w.bias[LOCAL_EXPERTS - 1 :: LOCAL_EXPERTS] += 1.0
            self.weights[i] = w
            attn.qkv_proj = SimpleNamespace(weight=w.qkvg)
            attn.o_proj = SimpleNamespace(weight=w.o)
            if bf:
                w13 = torch.empty(LOCAL_EXPERTS, 2 * INTER, MOE_HIDDEN, dtype=BF, device=dev)  # fmt: skip
                w2 = torch.empty(LOCAL_EXPERTS, MOE_HIDDEN, INTER, dtype=BF, device=dev)
                for k in range(LOCAL_EXPERTS):
                    w13[k], w2[k] = expert_bf16(i, LOCAL_EXPERTS * rank + k, dev, sentinel)
                experts = SimpleNamespace(native_dropped=True, w13_weight=_param(w13), w2_weight=_param(w2))  # fmt: skip
                local = []
            else:
                local = [expert_bytes(i, e, dev) for e in range(LOCAL_EXPERTS * rank, LOCAL_EXPERTS * (rank + 1))]  # fmt: skip
            experts = experts if bf else SimpleNamespace(
                native_dropped=False,
                **{
                    n: _param(torch.stack([x[k] for x in local]))
                    for k, n in enumerate(("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"))
                },
            )  # fmt: skip
            del local
            m.mlp = SimpleNamespace(
                router=SimpleNamespace(weight=w.router),
                expert_bias=w.bias,
                pre_expert_proj=SimpleNamespace(weight=w.pool),
                post_expert_proj=SimpleNamespace(weight=w.post),
                pre_expert_norm=_norm(w.pre_exp),
                post_expert_norm=_norm(w.pen),
                experts=experts,
                local_expert_start=LOCAL_EXPERTS * rank,
            )
            m.pre_feedforward_layernorm = _norm(w.pre_ffn)
            m.post_feedforward_layernorm = _norm(w.post_ffn)
            m.post_attention_residual_gate = SimpleNamespace(
                _alpha=w.alpha1, _beta=w.beta1
            )
            m.post_feedforward_residual_gate = SimpleNamespace(
                _alpha=w.alpha2, _beta=w.beta2
            )
        self.final_norm = FinalNorm((1 + randn(gen(dev, 999_999), HIDDEN, scale=0.1, dtype=F32)).to(BF))  # fmt: skip
        for i, w in self.weights.items():
            w.next_in = (
                self.modules[i + 1].self_attn.pre_attn_norm
                if i + 1 < LAYERS
                else self.final_norm
            )._effective_weight_cache
        # each layer's K / V caches; the kernel layers' are the size of a server's
        self.caches = {
            i: tuple(
                torch.zeros(
                    SLOTS if i in self.weights else 16,
                    LOCAL_KV_HEADS,
                    HEAD_DIM,
                    dtype=FP8,
                    device=dev,
                )
                for _ in range(2)
            )  # fmt: skip
            for i in range(LAYERS)
        }
        self.full_to_swa = torch.zeros(SLOTS, dtype=torch.int64, device=dev)

    def runner(self, cpu_group, kv=None):
        """A ``MuseTlxRunner`` over these modules (FP8 e4m3 caches in 16-key pages): kernel
        layers 1 and 2 (``BF16_MONO`` off), or with ``ends`` all four, the last one's FFN
        boundary giving the final norm."""
        last = SimpleNamespace(_pre_norm=self.final_norm) if self.ends else None
        with mock.patch.object(R, "BF16_MONO", self.ends):
            return R.MuseTlxRunner(
                modules=self.modules, boundaries=[None] * (LAYERS - 1) + [last], rank=self.rank,
                npes=TP, cpu_group=cpu_group, device=self.dev, device_group=dist.group.WORLD,
                kv=kv or R.kv_format("fp8_e4m3", PAGE),
            )  # fmt: skip

    def pool(self):
        """SGLang's SWAKVPool as the runner's ``bind`` reads it."""
        return SimpleNamespace(
            layers_mapping={
                i: (i, i not in self.full_layers) for i in range(LAYERS)
            },
            get_kv_buffer=lambda lid: self.caches[lid],
            full_to_swa_index_mapping=self.full_to_swa,
        )


# ---------------------------------------------------------------------------- a step
@dataclasses.dataclass
class Case:
    """One step's requests: ``lens`` keys a request after the step (its rows included),
    ``q_len`` rows a request (1: decode; 8: a DFlash2 verify)."""

    name: str
    lens: list
    q_len: int
    kv_indices: torch.Tensor = None  # int32 [requests, MAX_PAGES], full-pool pages
    swa_table: torch.Tensor = None  # int32 [requests, MAX_PAGES], SWA-pool pages
    out_cache_loc: torch.Tensor = None  # int64 [rows], full-pool slots
    page: int = PAGE  # keys a page

    @property
    def requests(self):
        return len(self.lens)

    @property
    def rows(self):
        return self.requests * self.q_len

    @property
    def verify(self):
        return self.q_len > 1

    @property
    def seq_lens(self):
        """SGLang's ``seq_lens``: a decode step's include its row; a verify's exclude its rows."""
        n = torch.tensor(self.lens, dtype=torch.int64, device=self.kv_indices.device)
        return n - self.q_len if self.verify else n

    def positions(self):
        """Every row's position (its own key's)."""
        return torch.tensor([n - self.q_len + t for n in self.lens for t in range(self.q_len)], dtype=torch.int64)  # fmt: skip

    def batch(self):
        verify = self.verify
        return SimpleNamespace(
            seq_lens=self.seq_lens,
            out_cache_loc=self.out_cache_loc,
            forward_mode=SimpleNamespace(is_target_verify=lambda: verify),
        )

    def meta(self):
        return SimpleNamespace(
            kv_indices=self.kv_indices, swa_page_table=self.swa_table
        )

    def alone(self, r):
        """Request ``r`` as a step of its own (its table rows, slots and length)."""
        q = self.q_len
        return Case(
            f"{self.name}[{r}]", [self.lens[r]], q, self.kv_indices[r : r + 1], self.swa_table[r : r + 1],
            self.out_cache_loc[r * q : (r + 1) * q], self.page,
        )  # fmt: skip


def place(case, seed, dev):
    """The requests' pages: distinct random pages of each pool (page 0 unused), and the
    rows' slots (``out_cache_loc``). The same on every rank (SGLang's tables are)."""
    g = torch.Generator().manual_seed(seed)
    page = case.page
    n = [-(-length // page) for length in case.lens]
    assert max(n) <= MAX_PAGES
    full = (torch.randperm(SLOTS // page - 1, generator=g)[: sum(n)] + 1).to(
        torch.int32
    )
    swa = (torch.randperm(SLOTS // page - 1, generator=g)[: sum(n)] + 1).to(torch.int32)
    case.kv_indices = torch.zeros(case.requests, MAX_PAGES, dtype=torch.int32)
    case.swa_table = torch.zeros(case.requests, MAX_PAGES, dtype=torch.int32)
    at, loc = 0, []
    for r, k in enumerate(n):
        case.kv_indices[r, :k] = full[at : at + k]
        case.swa_table[r, :k] = swa[at : at + k]
        at += k
        loc += [int(case.kv_indices[r, p // page]) * page + p % page for p in range(case.lens[r] - case.q_len, case.lens[r])]  # fmt: skip
    case.kv_indices, case.swa_table = case.kv_indices.to(dev), case.swa_table.to(dev)
    case.out_cache_loc = torch.tensor(loc, dtype=torch.int64, device=dev)
    return case


def rows_of(cache, slots):
    """An FP8 cache's rows at ``slots`` (gathered as bytes: torch indexes no FP8)."""
    return cache.view(torch.uint8)[slots].view(FP8)


def key_slots(case, r, swa):
    """Request ``r``'s slot of every key position ``0 .. lens[r]`` in a pool."""
    table = (case.swa_table if swa else case.kv_indices)[r].long()
    p = torch.arange(case.lens[r], device=table.device)
    return table[p // case.page] * case.page + p % case.page


def swa_map(case, out):
    """SGLang's ``full_to_swa_index_mapping`` of every key of the requests, into ``out``."""
    for r in range(case.requests):
        out[key_slots(case, r, False)] = key_slots(case, r, True)


def fill(model, case, seed):
    """The caches as a server holds them before the step: each request's keys before its
    rows random (K ~ N(0, 1), the norm's scale; V ~ N(0, 1.5^2)), in FP8; everything a
    row may not attend +448: the full pool's slots of the rows and past them, the SWA
    pool's keys before every row's window (SGLang may have reused those slots); the first
    and last attended cached key's V +-``EDGE_V``. The SWA map of every key. Random per
    rank: each holds its own two KV heads."""
    global _ROUTING_MODEL
    _ROUTING_MODEL = model  # (the opt-in served-like routing of ``inputs`` calibrates on its router)
    g = gen(model.dev, seed + 7919 * model.rank)
    # the kernel layers, full ones first (without ``ends``: FULL, SLIDING, the draws' order)
    layers = sorted(model.weights, key=lambda i: (not model.weights[i].full, i))
    for i in layers:
        for c in model.caches[i]:
            c.view(torch.uint8).fill_(POISON_BITS)
    swa_map(case, model.full_to_swa)
    for r, length in enumerate(case.lens):
        first_row = length - case.q_len  # the step's first row's position
        fs, ss = key_slots(case, r, False), key_slots(case, r, True)
        for i in layers:
            full = model.weights[i].full
            slots = fs if full else ss
            lo = 0 if full else max(0, first_row - (WINDOW - 1))
            k, v = (c.view(torch.uint8) for c in model.caches[i])
            k[slots[lo:first_row]] = randn(g, first_row - lo, LOCAL_KV_HEADS, HEAD_DIM, dtype=F32).to(FP8).view(torch.uint8)  # fmt: skip
            v[slots[lo:first_row]] = randn(g, first_row - lo, LOCAL_KV_HEADS, HEAD_DIM, scale=1.5, dtype=F32).to(FP8).view(torch.uint8)  # fmt: skip
            # the attended range's edges: V of +-EDGE_V, so a row that drops an edge key
            # (or attends the first row's window edge past its own) is far off
            edges = sorted({lo, first_row - 1}) if first_row > lo else []
            for e in edges:
                sign = torch.randint(0, 2, (LOCAL_KV_HEADS, HEAD_DIM), generator=g, device=model.dev) * 2 - 1  # fmt: skip
                v[slots[e]] = (sign * EDGE_V).float().to(FP8).view(torch.uint8)


def inputs(case, seed, dev):
    """The step's residual rows (FP32) and attention input (BF16), the same on every rank.

    Opt-in ``MUSE_BENCH_ROUTING`` (unset: unchanged): served-like routing, see :func:`served_like_rows`."""
    g = gen(dev, seed)
    h, a = randn(g, case.rows, HIDDEN, dtype=F32), randn(g, case.rows, HIDDEN)
    mode = os.environ.get("MUSE_BENCH_ROUTING", "")
    return served_like_rows(case, h, a, mode) if mode else (h, a)


# ---------------------------------------------------------------------------- served-like routing (opt-in)
# The default rows are independent N(0, 1), so a verify's 8 rows route like 8 unrelated tokens: 16 rows x top-8 of
# 256 reach ~103 distinct experts. A served verify's draft rows are consecutive tokens of one sequence and share
# experts, so served launches carry less expert work than the bench. ``MUSE_BENCH_ROUTING`` mixes each request's rows
# toward one shared base row, h_r = sqrt(rho) base + sqrt(1 - rho) h_r (a the same way; the router reads the residual
# after attention, which the residual dominates):
#   corr:RHO                   that rho for every case;
#   distinct:8=N8,16=N16       per row count (verify rows of the launch), the rho whose layer-SLIDING router on
#                              the mixed rows reaches ~N distinct experts (bisection; needs ``fill`` first);
#   served:PATH                the same from a JSON {"8": N8, "16": N16} (distinct experts counted in a served dump).
# Decode cases (one row a request) are unchanged: their rows are separate requests.
_ROUTING_MODEL = None


def _mix(case, t, rho):
    q = case.q_len
    rows = t.float().view(case.requests, q, -1)
    base = rows[:, :1, :]
    out = (rho ** 0.5) * base + ((1.0 - rho) ** 0.5) * rows
    return out.view(case.rows, -1).to(t.dtype)


def _distinct(case, h, layer):
    w = _ROUTING_MODEL.weights[layer]
    ids, _, _ = ref_route(w, ffn_input(w, h))
    return int(torch.unique(ids).numel())


def served_like_rows(case, h, a, mode):
    if case.q_len == 1:
        return h, a
    kind, _, arg = mode.partition(":")
    if kind == "corr":
        rho = float(arg)
    else:
        if kind == "served":
            import json

            with open(arg) as f:
                targets = {int(k): float(v) for k, v in json.load(f).items()}
        elif kind == "distinct":
            targets = {int(k): float(v) for k, v in (kv.split("=") for kv in arg.split(","))}
        else:
            raise ValueError(f"MUSE_BENCH_ROUTING: unknown mode {mode!r}")
        if _ROUTING_MODEL is None:
            raise RuntimeError("MUSE_BENCH_ROUTING=distinct/served needs fill(model, ...) before inputs()")
        target = targets[case.rows]
        lo, hi = 0.0, 1.0  # distinct falls as rho rises
        for _ in range(20):
            mid = (lo + hi) / 2
            if _distinct(case, _mix(case, h, mid), SLIDING) > target:
                lo = mid
            else:
                hi = mid
        rho = (lo + hi) / 2
    h2, a2 = _mix(case, h, rho), _mix(case, a, rho)
    if _ROUTING_MODEL is not None and (not dist.is_initialized() or dist.get_rank() == 0):
        print(f"[routing] {mode} rows={case.rows} rho={rho:.4f} layer-{SLIDING} distinct experts "
              f"{_distinct(case, h2, SLIDING)} (default rows {_distinct(case, h, SLIDING)})", flush=True)
    return h2, a2


# ---------------------------------------------------------------------------- reference
def _bf(t):
    return t.to(BF).to(F64)


def _bf_once(t):
    """FP64 ``t`` rounded once to the nearest-even BF16, as FP64. torch's FP64 to BF16
    cast rounds through FP32 (twice) in some builds and on some devices, and a value the
    two roundings part changes an e4m3 K element by up to 2 ULPs."""
    mag = t.abs()
    assert ((mag == 0) | ((mag >= 2.0**-126) & (mag < 2.0**128))).all(), (
        "not a BF16 normal"
    )
    b = t.view(torch.int64)  # 45 of FP64's 52 mantissa bits past BF16's 7
    b = (b + ((1 << 44) - 1) + ((b >> 45) & 1)) & ~((1 << 45) - 1)
    return b.view(F64)


def _rms(x, eps, w=None):
    """RMSNorm over the last dim (FP64), the weight after the scale; unrounded."""
    x = x.to(F64)
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w.to(F64)


def mx_dequant(x):
    """``x`` (``[..., N]``) through aiter's ``_mxfp4_quant_op`` (32-value blocks, the
    E8M0 scale from the max rounded at mantissa bit 21, E2M1 half to even, saturating)
    and back: the values SGLang's scaled FP4 MFMA multiplies (``test_muse_spark_k3``)."""
    shape = x.shape
    xb = x.to(F32).reshape(*shape[:-1], -1, 32)
    amax = xb.abs().amax(-1, keepdim=True)
    bits = (amax.view(torch.int32) + 0x200000) & -0x800000
    unb = (((bits >> 23) & 0xFF) - 129).clamp(min=-127)
    qx = xb * torch.ldexp(torch.ones_like(amax), -unb)
    a = qx.abs()
    ab = a.view(torch.int32)
    den = ((a + 4194304.0).view(torch.int32) - (149 << 23)) & 0xFF
    nrm = ((ab + ((-126 << 23) + 0x1FFFFF) + ((ab >> 22) & 1)) >> 22) & 0xFF
    code = torch.where(
        a >= 6.0, torch.full_like(den, 7), torch.where(a < 1.0, den, nrm)
    )
    mag = torch.tensor(E2M1, device=x.device)[code.long()]
    val = torch.where(qx < 0, -mag, mag)
    return (val * torch.ldexp(torch.ones_like(amax), unb)).reshape(shape).to(F64)


def fp8_row(t):
    """SGLang's FP8 K / V write of BF16 ``t``: saturated to +-448, rounded to e4m3."""
    return t.to(BF).float().clamp(-448.0, 448.0).to(FP8)


def ref_qkv(w, a, positions):
    """``qkv_proj`` (one rounding of the FP32 sum) and SGLang's fused q / k norm + RoPE
    (``muse_qk_norm._qk_norm_kernel``: the normed values rounded, q scaled, BF16 cos / sin
    and each RoPE product rounded): BF16 q ``[rows, 16, 64]``, k, v ``[rows, 2, 64]``, gate."""
    rows = a.shape[0]
    y = (a.to(F64) @ w.qkvg.to(F64).T).to(BF)
    q = y[:, :KV_OFF].reshape(rows, LOCAL_Q_HEADS, HEAD_DIM)
    k = y[:, KV_OFF:V_OFF].reshape(rows, LOCAL_KV_HEADS, HEAD_DIM)
    v = y[:, V_OFF:G_OFF].reshape(rows, LOCAL_KV_HEADS, HEAD_DIM)
    gate = y[:, G_OFF:]

    def norm(t):
        tf = t.float()
        return (
            (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + RMS_EPS))
            .to(BF)
            .float()
        )

    def rotate(x):  # x: FP32 values (rounded to BF16 here, as _rope_pairs loads them)
        x = x.to(BF).float()
        if w.full:
            return x.to(BF)
        cs = w.cos_sin[positions.to(w.cos_sin.device)]
        c = cs[:, None, : HEAD_DIM // 2].to(BF).float()
        s = cs[:, None, HEAD_DIM // 2 :].to(BF).float()
        ev, od = x[..., 0::2], x[..., 1::2]
        re = (ev * c).to(BF).float() - (od * s).to(BF).float()
        ro = (od * c).to(BF).float() + (ev * s).to(BF).float()
        return torch.stack([re, ro], dim=-1).reshape(x.shape).to(BF)

    return rotate(norm(q) * QK_SCALE), rotate(norm(k)), v, gate


def exact_kv(w, a, positions):
    """k and v with no rounding past the projection's to BF16 (FP64 norm and RoPE from
    the FP32 table): the values SGLang's and the launch's BF16 k / v round, each its own
    way (the bound on their difference, ``kv_tolerance``)."""
    rows = a.shape[0]
    y = _bf_once(
        a.to(F64) @ w.qkvg.to(F64).T
    )  # the projection's one rounding, both round it
    k = y[:, KV_OFF:V_OFF].reshape(rows, LOCAL_KV_HEADS, HEAD_DIM)
    v = y[:, V_OFF:G_OFF].reshape(rows, LOCAL_KV_HEADS, HEAD_DIM)
    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    if not w.full:
        cs = w.cos_sin[positions.to(w.cos_sin.device)].to(F64)
        c, s = cs[:, None, : HEAD_DIM // 2], cs[:, None, HEAD_DIM // 2 :]
        ev, od = k[..., 0::2], k[..., 1::2]
        k = torch.stack([ev * c - od * s, od * c + ev * s], dim=-1).reshape(k.shape)
    return k, v


def kv_tolerance(exact, sglang, got, ref8):
    """Per element, how far the launch's FP8 K / V may be from SGLang's: SGLang's BF16
    value is ``|sglang - exact|`` off the exact one, the launch's at most a BF16 ULP of it
    (FP32 math, one rounding), and each FP8 write rounds by half an e4m3 ULP at the value:
    ``|sglang - exact| + ulp_bf16(exact) + ulp_e4m3(max(|got|, |ref8|))``."""
    big = torch.maximum(got.double().abs(), ref8.double().abs())
    return (sglang.double() - exact).abs() + _ulp(exact.abs(), BF) + _ulp(big, FP8)


def ref_attention(w, case, q, k8, v8, cache):
    """Each row's attention over the cached keys it attends (the window on a sliding
    layer) and its request's rows up to its own (``k8`` / ``v8``: SGLang's FP8 rows):
    FP64 scores and softmax, P rounded to BF16 (``test_muse_spark_kattn``), BF16 output
    ``[rows, 16, 64]``."""
    kc, vc = cache
    out = torch.empty(case.rows, LOCAL_Q_HEADS, HEAD_DIM, dtype=F64, device=q.device)
    ql = case.q_len
    for r, length in enumerate(case.lens):
        slots = key_slots(case, r, not w.full)
        start = length - ql
        for t in range(ql):
            row, pos = r * ql + t, start + t
            lo = 0 if w.full else max(0, pos - (WINDOW - 1))
            K = torch.cat(
                [rows_of(kc, slots[lo:start]).to(F64), k8[r * ql : row + 1].to(F64)]
            )  # [keys, 2, 64]
            V = torch.cat(
                [rows_of(vc, slots[lo:start]).to(F64), v8[r * ql : row + 1].to(F64)]
            )
            for g in range(LOCAL_KV_HEADS):
                qh = q[row, g * 8 : (g + 1) * 8].to(F64)  # [8, 64]
                p = (
                    torch.softmax(SOFTMAX_SCALE * (qh @ K[:, g].T), dim=-1)
                    .to(BF)
                    .to(F64)
                )
                out[row, g * 8 : (g + 1) * 8] = p @ V[:, g]
    return out.to(BF)


def ref_attention_half(w, case, a, h, cache):
    """The attention half on this rank, then o_proj's all-reduce (the ranks' BF16
    partials summed in rank order in FP32, rounded once) and the attention boundary
    (``_fused_norm_residual``: weightless post norm rounded, the residual gate in FP32,
    the pre-FFN norm rounded). Collective."""
    pos = case.positions()
    q, k, v, gate = ref_qkv(w, a, pos)
    k8, v8 = fp8_row(k), fp8_row(v)
    k_exact, v_exact = exact_kv(w, a, pos)
    o = ref_attention(w, case, q, k8, v8, cache)
    of = o.to(F64)
    g = gate.to(F64).reshape(case.rows, LOCAL_Q_HEADS, HEAD_DIM)
    z = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + RMS_EPS) * torch.sigmoid(g)).to(BF)  # fmt: skip
    z = z.reshape(case.rows, Q_K)
    partial = (z.to(F64) @ w.o.to(F64).T).to(BF)
    parts = [torch.empty_like(partial) for _ in range(TP)]
    dist.all_gather(parts, partial)
    ao = torch.zeros_like(partial, dtype=F32)
    for p in parts:  # rank order
        ao = ao + p.float()
    ao = ao.to(BF)
    nb = _bf(_rms(ao, POST_EPS))
    new = (w.alpha1.to(F64) * h.to(F64) + w.beta1.to(F64) * nb).to(F32)
    x = _rms(new, RMS_EPS, w.pre_ffn).to(BF)
    return dict(
        k8=k8, v8=v8, k=k, v=v, k_exact=k_exact, v_exact=v_exact, z=z, hp=new, x=x
    )


def ffn_input(w, new):
    """The FFN's input row from the residual after attention (``new``, FP32): the pre-FFN
    norm, unrounded (FP64; SGLang rounds it to BF16, the launch routes on it as is)."""
    return _rms(new, RMS_EPS, w.pre_ffn)


def ref_route(w, x):
    """The router (x, BF16 or unrounded, in FP64 then FP32; the FP32 router), sigmoid
    scores plus bias, the top-8 (a tie to the lower id) (``FusedMuseSparkRouting``)."""
    logits = (x.to(F64) @ w.router.to(F64)).to(F32)
    sc = torch.sigmoid(logits * ROUTER_MULT)
    biased = sc + w.bias
    ids = torch.argsort(biased, dim=-1, descending=True, stable=True)[:, :TOP_K]
    return ids, sc, biased


def route_weights(sc, ids):
    picks = sc.gather(1, ids.long())
    return picks / (picks.sum(-1, keepdim=True) + ROUTE_EPS) * ROUTE_SCALE


def ref_ffn(w, layer, x, new, ids, weights, dev):
    """The pooler and pre-expert norm, SGLang's A4W4 experts of the picks ``ids`` with
    ``weights`` (the input and SiLU(gate) up MXFP4-quantized, the down sum rounded, the
    per-expert post norm with its input scale, the weighted sum rounded), the unpooler
    and the FFN boundary (post norm rounded, residual gate, the next input norm): FP32
    residual and BF16 next attention input (``test_muse_spark_k3``)."""
    rows = x.shape[0]
    pooled = (x.to(F64) @ w.pool.to(F64).T).to(BF)
    xn = _rms(pooled, RMS_EPS, w.pre_exp).to(BF)
    xq = mx_dequant(xn.float())
    out = torch.zeros(rows, MOE_HIDDEN, dtype=F32, device=dev)
    for e in sorted(set(ids.flatten().tolist())) if w.bf16_experts else ():
        # SGLang's unquantized fused MoE: gate | up, SiLU(gate) up and the down sum each
        # rounded to BF16
        w13, w2 = (t.to(F64) for t in expert_bf16(layer, e, dev, w.sentinel))
        for t, s in (ids == e).nonzero().tolist():
            gu = (xn[t].to(F64) @ w13.T).to(BF).float()
            g, u = gu[:INTER], gu[INTER:]
            mid = (g * torch.sigmoid(g) * u).to(BF).to(F64)
            y = (mid @ w2.T).to(BF)
            v = (y.float() * w.pen.float()).to(BF).float()
            out[t] += float(weights[t, s]) / torch.sqrt(v.pow(2).mean() + POST_EPS) * v
    for e in () if w.bf16_experts else sorted(set(ids.flatten().tolist())):
        w13, s13, w2, s2 = expert_bytes(layer, e, dev)
        d13, d2 = dequant(w13, s13), dequant(w2, s2)
        for t, s in (ids == e).nonzero().tolist():
            gu = (xq[t] @ d13.T).to(F32)
            g, u = gu[:INTER], gu[INTER:]
            mid = mx_dequant((g * torch.sigmoid(g) * u).to(BF).float())
            y = (mid @ d2.T).to(BF)
            v = (y.float() * w.pen.float()).to(BF).float()
            out[t] += float(weights[t, s]) / torch.sqrt(v.pow(2).mean() + POST_EPS) * v
    part = out.to(BF)
    branch = (part.to(F64) @ w.post.to(F64).T).to(BF)
    post_in = (branch.float() * w.post_ffn.float()).to(BF)
    nb = _bf(_rms(post_in, POST_EPS))
    new2 = (w.alpha2.to(F64) * new.to(F64) + w.beta2.to(F64) * nb).to(F32)
    return new2, _rms(new2, RMS_EPS, w.next_in).to(BF)


# ---------------------------------------------------------------------------- the launch's mailboxes
def mailbox(runner, i, full, rows, q_len, step):
    """This rank's mailbox values of the launch of layer ``i`` at ``step`` (call before
    the next launch reuses the scratch): ``z`` (the gated head-norm attention output, BF16
    ``[rows, 1024]``), ``hp`` (the owned residual after attention, FP32 ``[rows, 1024]``),
    the routes (int32 ids ``[rows, 8]``) and their weights (FP32). Every pair's tag must
    be the launch's."""
    from sgl_amd_mono.muse_spark.muse_tlx.kernels.muse_spark import layer
    from sgl_amd_mono.muse_spark.muse_tlx.kernels.plan import launch_tag

    plan = layer.layer_plan(full, rows, q_len, True, False, i in runner.bf16_layers, layer.served_multi_req(full, rows, q_len))  # fmt: skip
    tag = launch_tag(step, i)
    s = runner.scratch

    def pairs(region, n):
        at = torch.arange(rows, device=s.device)[:, None] * plan.row_pairs + plan.offset(region)  # fmt: skip
        got = s[at + torch.arange(n, device=s.device)[None, :]]
        tags = (got >> 32) & 0xFFFFFFFF
        if not bool((tags == tag).all()):
            raise AssertionError(f"layer {i} {region}: tags {sorted(set(tags.flatten().tolist()))[:4]}, the launch's {tag}")  # fmt: skip
        low = got & 0xFFFFFFFF
        return (low - ((low >> 31) << 32)).to(
            torch.int32
        )  # the payload's bits as int32

    route = pairs("route", 2 * TOP_K)
    return dict(
        z=pairs("z", Q_K // 2).contiguous().view(BF),
        hp=pairs("hp", R.OWNED).contiguous().view(F32),
        ids=route[:, :TOP_K],
        weights=route[:, TOP_K:].contiguous().view(F32),
    )


def jit_entries(runner):
    """``runner.jit_entries()``, or None on a Triton whose JIT cache it cannot read."""
    try:
        return runner.jit_entries()
    except Exception:  # another compiler's runtime: no compile watch
        return None


# ---------------------------------------------------------------------------- stats
# (mantissa bits, least normal exponent) of the dtypes the stats count ULPs in
_ULP_FORMAT = {BF: (7, -126), F32: (23, -126), FP8: (3, -6)}


def _ulp(x, dtype):
    """The ULP of ``dtype`` at magnitude ``x`` (FP64)."""
    m, emin = _ULP_FORMAT[dtype]
    e = torch.floor(torch.log2(x.double().clamp_min(2.0**emin))).clamp_min(emin)
    return torch.ldexp(torch.ones_like(e), (e - m).to(torch.int32))


def scaled_ulps(got, ref, dtype, group):
    """Elementwise ``|got - ref|`` in ULPs of ``dtype`` at the largest ``|ref|`` of each
    ``group`` consecutive elements (a head, a row): the scale an FP32 sum's rounding
    error is relative to, where an element's own ULP blows it up on the small ones."""
    g, r = got.double().reshape(-1, group), ref.double().reshape(-1, group)
    return (g - r).abs() / _ulp(r.abs().amax(-1, keepdim=True), dtype)


def mag_ulps(got, ref, dtype):
    """Elementwise ``|got - ref|`` in ULPs of ``dtype`` at the larger magnitude of the two
    (FP64): a rounding difference is one, whatever the sign, where an ordered-integer
    distance counts every value between them (thousands for two tiny values of opposite
    sign)."""
    g, r = got.double(), ref.double()
    return (g - r).abs() / _ulp(torch.maximum(g.abs(), r.abs()), dtype)


def codes(got, ref):
    """Elementwise distance of two FP8 e4m3 tensors in codes (ordered bit patterns)."""
    return check.ulp_diff(got.float(), ref.float(), FP8)


def stats(got, ref, dtype=None):
    """``got`` against ``ref`` over rows: the least row cosine, the largest difference
    over the largest reference value, the exact share, and the max / p99 ``mag_ulps`` in
    ``dtype`` (the output's); FP8 also the max code distance."""
    g, r = (
        got.double().reshape(got.shape[0], -1),
        ref.double().reshape(ref.shape[0], -1),
    )
    out = dict(
        nonfinite=int((~torch.isfinite(g)).sum()),
        cos=F.cosine_similarity(g, r, dim=-1).min().item(),
        rel=((g - r).abs().amax() / r.abs().amax().clamp_min(1e-30)).item(),
        exact=(g == r).double().mean().item(),
    )
    if dtype is not None:
        u = mag_ulps(g.reshape(-1), r.reshape(-1), dtype)
        out["ulp"] = u.max().item() if u.numel() else 0.0
        out["p99"] = torch.quantile(u[: 1 << 24], 0.99).item() if u.numel() else 0.0
    if dtype == FP8:
        out["codes"] = int(codes(g.reshape(-1), r.reshape(-1)).max())
    return out


def fmt(s):
    return " ".join(
        f"{k} {v:.6g}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()
    )


def worst(s, dev):
    """``s`` (a stats dict) over every rank: the largest of each figure, the least cosine."""
    keys = sorted(s)
    t = torch.tensor(
        [-s[k] if k == "cos" else s[k] for k in keys], dtype=F64, device=dev
    )
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return {k: (-v if k == "cos" else (int(v) if isinstance(s[k], int) else v)) for k, v in zip(keys, t.tolist())}  # fmt: skip
