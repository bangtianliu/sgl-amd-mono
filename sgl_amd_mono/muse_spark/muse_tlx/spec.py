# SPDX-License-Identifier: Apache-2.0
"""Muse Spark on gfx950, TLX kernels: the opt-in alternative monokernel spec
(``--enable-amd-monokernel tlx``; the bare flag uses FlyDSL).

The forward is the FlyDSL spec's (``muse_spark.spec._Built``): the omni prologue, the
embedding and layer 0's norm in one launch, one runner launch per decoder layer,
check mode, and SGLang's logits processor. What differs is the runner
(``runner.MuseTlxRunner``) and what the spec accepts:

* widths: 1, 2, 4, 8 and 16 rows (up to 16 one-token decode requests, a batch between
  two widths replaying the next width's graph with padded rows); larger decode
  batches run the model's own forward;
* the KV caches: FP8 e4m3 in 16-key pages (the cookbook's) or bf16 in 64-key pages;
* TLX (``triton.language.extra.tlx``) instead of FlyDSL;
* no unread step metadata: layers 0 and 61 run SGLang's attention, which reads it.

The build packs the dense weights (``pack``), compiles every launch variant of the
served widths for the server's KV format, and agrees on the outcome across ranks;
the first bind builds the expert slices (``experts``).
"""

from __future__ import annotations

import importlib

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.muse_spark import HF_CONFIG, TP
from sgl_amd_mono.muse_spark.muse_tlx import check
from sgl_amd_mono.muse_spark.muse_tlx.runner import (
    MAX_REQUESTS,
    WINDOW,
    MuseTlxRunner,
    kv_format,
)
from sgl_amd_mono.muse_spark.muse_tlx.setup import setup_phase
from sgl_amd_mono.muse_spark.spec import (
    NUMERICS,
    _Built,
    _kv_layout,
)
from sgl_amd_mono.muse_spark.spec import (
    _model_disable_reasons as _flydsl_model_disable_reasons,
)
from sgl_amd_mono.muse_spark.spec import (
    _same,
    _text,
)
from sgl_amd_mono.muse_spark.weights import expert_kind

# The SGLang names this glue reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Requirements",
        "batch_size",
    ),
    "srt/arg_groups/fields/*.py": (
        "kv_cache_dtype",
        "page_size",
        "ep_size",
        "speculative_algorithm",
        "expert_distribution_recorder_mode",
    ),
    "srt/environ.py": (
        "SGLANG_USE_AITER",
        "SGLANG_SIMULATE_UNIFORM_EXPERTS",
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
    ),
    "srt/runtime_context.py": (
        "get_model",
        "get_parallel",
        "get_schedule",
        '"tp_size"',
        '"tp_rank"',
        '"tp_group"',
    ),
}

# The one-token decode widths compiled before serving.
WIDTHS = (1, 2, 4, 8, 16)

# The KV caches the kernels read, (--kv-cache-dtype, --page-size, SGLANG_AITER_KV_CACHE_LAYOUT)
_TLX_KV = frozenset(
    {
        (
            "fp8_e4m3",
            16,
            "nhd",
        ),  # the cookbook's caches: the FP8 / 16-key-page attention
        ("bf16", 64, "nhd"),  # bf16 in 64-key pages
        ("bfloat16", 64, "nhd"),
    }
)


def _has_tlx() -> bool:
    """Whether ``triton.language.extra.tlx`` imports. fbtriton ships it as a module; uTLX
    (triton-ext) adds it at import through Triton's extension hook, so ``find_spec``
    finds nothing there and only an import tells."""
    try:
        importlib.import_module("triton.language.extra.tlx")
    except ImportError:
        return False
    return True


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    """What ``SPEC.requires`` cannot state: the nested text config, the layer kinds,
    TLX, and the cache format as a whole."""
    t = _text(hf_config)
    reasons = [
        f"config {k}={getattr(t, k, None)!r}, the kernels are built for {v!r}"
        for k, v in HF_CONFIG.items()
        if not _same(getattr(t, k, None), v)
    ]
    if set(getattr(t, "mlp_layer_types", None) or ()) != {"sparse"}:
        reasons.append("mlp_layer_types: the kernels run routed experts in every layer")
    if not set(getattr(t, "layer_types", None) or ()) <= {
        "sliding_attention",
        "full_attention",
    }:
        reasons.append(f"layer_types {sorted(set(t.layer_types))}")
    if cfg.speculative_algorithm is not None:
        reasons.append(
            "the TLX Muse Spark monokernel serves plain decode; "
            "use the default FlyDSL implementation for DFlash2"
        )
    if not _has_tlx():
        reasons.append("needs TLX (triton.language.extra.tlx: fbtriton or uTLX)")
    kv = (cfg.kv_cache_dtype, cfg.page_size, _kv_layout())
    if kv not in _TLX_KV:
        reasons.append(
            f"KV cache {kv[0]}, page size {kv[1]}, layout {kv[2]}: the TLX kernels read "
            f"{' or '.join(' / '.join(map(str, k)) for k in sorted(_TLX_KV))}"
        )
    return reasons


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    reasons = _flydsl_model_disable_reasons(model, hf_config, copies)
    if reasons:
        return reasons
    layers = model.model.language_model.layers
    return [
        f"layer {i}: the TLX kernel requires MXFP4 experts, got native BF16 experts"
        for i, layer in enumerate(layers[1:-1], start=1)
        if expert_kind(layer) == "bf16"
    ]


class _TlxBuilt(_Built):
    """The FlyDSL spec's forward over the TLX runner."""

    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        *args,
        **kwargs,
    ):
        if (
            plan.key.forward_mode != "decode"
            or plan.key.tokens_per_request != 1
            or plan.key.batch_size > MAX_REQUESTS
        ):
            return self.original(
                input_ids, positions, forward_batch, input_embeds=input_embeds
            )
        return super().forward(
            plan, input_ids, positions, forward_batch, input_embeds, *args, **kwargs
        )

    def _log_check(self, i, live, got, ref):
        check.log_check(i, live, got, ref)

    def _log_kv_check(self, i, live, got, ref):
        # the K / V rows come as fp32; their ULPs count in the cache's dtype
        check.log_kv_check(i, live, got, ref, self.runner.kv[0] if self.runner.kv else None)  # fmt: skip

    def _attn_check(self, i, rows, q_len, forward_batch, q_i):
        """Check mode's attention isolation reads the runner's q / o: the TLX launch
        keeps them in its mailboxes (not exposed yet), so only the layer checks run."""


def _build(model, hf_config, ctx) -> _TlxBuilt:
    from sglang.srt.runtime_context import (
        get_model,
        get_parallel,
        get_schedule,
    )

    lm = model.model.language_model
    p = get_parallel()
    copies = {}
    # the launches' KV format: the server's cache, SGLang's sliding window (compiled in)
    kv = kv_format(get_model().kv_cache_dtype, get_schedule().page_size, WINDOW)
    # the peer handshake is collective: every rank gets here (attach agreed first)
    runner = MuseTlxRunner(
        modules=list(lm.layers),
        boundaries=lm._ffn_boundaries,
        rank=p.tp_rank,
        npes=p.tp_size,
        cpu_group=p.tp_group.cpu_group,
        device=lm.norm.weight.device,
        device_group=p.tp_group.device_group,
        kv=kv,
        copies=copies,
    )
    # A launch's first wait must not time out on a rank still compiling.
    with setup_phase(p.tp_group.cpu_group, p.tp_size, "precompile"):
        # the build's log counts the copies: SGLang-side norm / gate copies and the packs
        ctx.copies.update(copies)
        for i, w in (runner.layers or {}).items():
            for name, t in w.tensors().items():
                ctx.copies[("tlx dense pack", i, name)] = t
        runner.set_deadline(ctx.deadline_s)
        for rows in ctx.widths:
            runner.precompile(rows)
    # the class's forward, bound now: attach replaces the instance's afterwards
    original = type(model).forward.__get__(model, type(model))
    return _TlxBuilt(model, runner, original)


SPEC = MonoSpec(
    name="muse_spark_tlx",
    devices={
        "gfx950": DeviceLimits(widths=WIDTHS, tp_sizes=(TP,), resident_blocks=BLOCKS)
    },
    features=frozenset({Feature.EXPERT_PARALLEL}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"aiter"}),
        server_args={
            # (the pairs of ``_TLX_KV``, checked together in ``_config_disable_reasons``)
            "kv_cache_dtype": frozenset({"fp8_e4m3", "bf16", "bfloat16"}),
            "page_size": frozenset({16, 64}),
            "ep_size": frozenset({TP}),
            # the launches record no expert distribution
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        hf_config={"model_type": "muse_spark"},
        env={
            "SGLANG_USE_AITER": True,
            # benchmark routing overrides: the kernels route with the model's own router
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    # At width 16 the full-attention task split depends on the batch. Its FP32
    # reduction order can move a near-tied expert across the top-eight cutoff.
    numerics=NUMERICS,
    # the FlyDSL spec's: the ROCm model, the fused FFN boundary, Quark MXFP4 experts,
    # attention TP / MoE TP / EP = 8 / 1 / 8, every layer's names, dtypes and shapes
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
    # layers 0 and 61 run SGLang's attention, which reads every step metadata
    unread_metadata=frozenset(),
)
