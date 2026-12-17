# SPDX-License-Identifier: Apache-2.0
"""Muse Spark on gfx950, TLX kernels: the opt-in alternative monokernel spec
(``SGLANG_AMD_MONO_MUSE_IMPL=tlx``; unset, FlyDSL's ``muse_spark/spec.py`` registers).

The forward is the FlyDSL spec's (``muse_spark.spec._Built``): the omni prologue, the
embedding and layer 0's norm in one launch, a runner launch a decoder layer, the DFlash
aux, check mode, SGLang's logits processor. What differs is the runner
(``runner.MuseTlxRunner``) and what the spec accepts:

* widths: 1, 2, 4, 8 and 16 rows (up to 16 one-token decode requests, a batch between
  two widths replaying the next width's graph with padded rows; or up to two DFlash2
  verifies of 8, 8 or 16 rows);
  a routed step of more requests than a launch takes (``runner.max_requests``) runs the
  model's own forward;
* the KV caches: FP8 e4m3 in 16-key pages (the cookbook's) or bf16 in 64-key pages;
* TLX (``triton.language.extra.tlx``) instead of FlyDSL;
* no unread step metadata: SGLang's attention reads it (steps the launches do not take).

The build packs the dense weights (``pack``), compiles every launch variant of the
served widths for the server's KV format, and puts the ranks through one CPU barrier;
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
from sgl_amd_mono.muse_spark import DRAFT_TOKENS, HF_CONFIG, TP
from sgl_amd_mono.muse_spark.muse_tlx import check
from sgl_amd_mono.muse_spark.muse_tlx.runner import (
    WINDOW,
    MuseTlxRunner,
    kv_format,
    max_requests,
)
from sgl_amd_mono.muse_spark.spec import (
    NUMERICS,
    _Built,
    _kv_layout,
    _model_disable_reasons,
    _same,
    _text,
)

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
        "speculative_num_draft_tokens",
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
        "get_spec",
        '"tp_size"',
        '"tp_rank"',
        '"tp_group"',
    ),
}

# The rows a launch serves: up to 16 one-token requests or two verifies of 8
# (``runner.max_requests``). Every width's launches compile at the build, so a served
# step never compiles.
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
    the draft block, TLX, the cache format as a whole."""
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
    if (
        cfg.speculative_algorithm is not None
        and cfg.speculative_num_draft_tokens != DRAFT_TOKENS
    ):
        reasons.append(f"{cfg.speculative_num_draft_tokens} draft tokens; the verify launch takes {DRAFT_TOKENS} rows a request")  # fmt: skip
    if not _has_tlx():
        reasons.append("needs TLX (triton.language.extra.tlx: fbtriton or uTLX)")
    kv = (cfg.kv_cache_dtype, cfg.page_size, _kv_layout())
    if kv not in _TLX_KV:
        reasons.append(
            f"KV cache {kv[0]}, page size {kv[1]}, layout {kv[2]}: the TLX kernels read "
            f"{' or '.join(' / '.join(map(str, k)) for k in sorted(_TLX_KV))}"
        )
    return reasons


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
        if plan.key.batch_size > max_requests(plan.key.tokens_per_request):
            # more requests than a launch takes (verify: two; decode: 16): the model's
            # own forward, the same on every rank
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
    import torch.distributed as dist
    from sglang.srt.runtime_context import (
        get_model,
        get_parallel,
        get_schedule,
        get_spec,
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
    # the build's log counts the copies: SGLang-side norm / gate copies and the packs
    ctx.copies.update(copies)
    for i, w in (runner.layers or {}).items():
        for name, t in w.tensors().items():
            ctx.copies[("tlx dense pack", i, name)] = t
    runner.set_deadline(ctx.deadline_s)
    spec_config = get_spec()
    q_len = (
        int(spec_config.speculative_num_draft_tokens or 1)
        if spec_config.speculative_algorithm is not None
        else 1
    )
    for rows in ctx.widths:
        runner.precompile(rows, q_len)
    # a launch's first wait must not time out on a rank still compiling: every rank
    # compiles every launch here, then the ranks meet
    if p.tp_size > 1:
        dist.barrier(group=p.tp_group.cpu_group)
    # the class's forward, bound now: attach replaces the instance's afterwards
    original = type(model).forward.__get__(model, type(model))
    return _TlxBuilt(model, runner, original)


SPEC = MonoSpec(
    name="muse_spark_tlx",
    devices={
        "gfx950": DeviceLimits(widths=WIDTHS, tp_sizes=(TP,), resident_blocks=BLOCKS)
    },
    features=frozenset({Feature.SPECULATIVE_DECODING, Feature.EXPERT_PARALLEL}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"aiter"}),
        server_args={
            # (the pairs of ``_TLX_KV``, checked together in ``_config_disable_reasons``)
            "kv_cache_dtype": frozenset({"fp8_e4m3", "bf16", "bfloat16"}),
            "page_size": frozenset({16, 64}),
            "ep_size": frozenset({TP}),
            "speculative_algorithm": frozenset({None, "DFLASH"}),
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
    numerics=NUMERICS,
    # the FlyDSL spec's: the ROCm model, the fused FFN boundary, Quark MXFP4 experts,
    # attention TP / MoE TP / EP = 8 / 1 / 8, every layer's names, dtypes and shapes
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
    # SGLang's attention (steps the launches do not take; layers 0 and 61 under
    # SGLANG_AMD_MONO_MUSE_BF16_MONO=0) reads every step metadata
    unread_metadata=frozenset(),
)
