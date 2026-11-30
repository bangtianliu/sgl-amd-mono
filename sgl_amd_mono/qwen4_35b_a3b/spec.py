# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (SGLang's Qwen4-Exp, BF16 checkpoint) on gfx950: the monokernel spec
and its forward (RFC #43949).

SGLang's runtime switches the model's forward at attach: a routed EAGLE verify step
(1 to 8 requests x 4 tokens, one draft chain of the checkpoint's MTP layer) runs
``_Built.forward`` here, which takes and returns what
``Qwen4ExpForConditionalGeneration.forward`` does. The forward runs SGLang's own
layers; the gfx950 kernels that replace them land one at a time behind check mode,
so every routed step keeps SGLang's numerics until a kernel is measured against
them. The whole model runs on one GPU (TP 1): 105 GB of BF16 weights.

The draft (``Qwen4ExpForCausalLMMTP``) keeps SGLang's forward: the draft spec of the
architecture is Flash-Next's, which requires Flash-Next's shape.
"""

from __future__ import annotations

import logging

import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.qwen4_35b_a3b import HF_CONFIG, INDEXER_CONFIG, LAYER_PATTERN

logger = logging.getLogger(__name__)

MAX_R = 8  # requests a routed verify step takes at most
TOKENS = 4  # rows a request: EAGLE's 3 draft steps + 1
TP = 1
# the verify widths: whole requests of 4 rows, up to 8 (32 rows)
WIDTHS = tuple(range(TOKENS, MAX_R * TOKENS + 1, TOKENS))
# the GDN SSM state dtypes the forward takes
SSM_DTYPES = (torch.float32, torch.bfloat16)

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "MONOKERNEL_API_VERSION",
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "forward_mode",
        "tokens_per_request",
        "batch_size",
        "widths",
    ),
    "srt/kernel_plugins/amd/binding.py|srt/monokernels/runtime.py": (
        '"target_verify"',
    ),
    "srt/arg_groups/fields/*.py": (
        "speculative_algorithm",
        "speculative_eagle_topk",
        "speculative_num_steps",
        "speculative_num_draft_tokens",
        "enable_linear_replayssm",
        "enable_linear_replayssm_spec",
        "moe_runner_backend",
        "kv_cache_dtype",
        "enable_hisparse",
    ),
    # NEXTN resolves to EAGLE
    "srt/arg_groups/speculative_hook.py": ('"EAGLE"', '"NEXTN"'),
    "srt/configs/qwen4_exp.py": (
        "text_config",
        "hc_count",
        "hc_lowrank",
        "layer_types",
        "ple_layer_ids",
        "ple_embed_dim",
        "ple_conv_kernel_size",
        "ngram_size",
        "heads_per_ngram",
    ),
    "srt/configs/qwen3_next.py": (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "partial_rotary_factor",
        "rms_norm_eps",
        "hidden_act",
        "output_gate_type",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    ),
    "srt/configs/mamba_utils.py": ("mamba2_state_dtype", "conv", "temporal"),
    "srt/environ.py": ("SGLANG_USE_AITER", "SGLANG_ENABLE_PP_SPEC"),
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_size"',
        '"pp_size"',
        '"attn_cp_size"',
        '"moe_ep_size"',
    ),
    "srt/layers/vocab_parallel_embedding.py": ("weight",),
    "srt/models/qwen3_5.py": (
        "layers",
        "embed_tokens",
        "linear_attn",
        "start_layer",
        "end_layer",
    ),
    "srt/models/qwen3_vl.py": (
        "model",
        "capture_aux_hidden_states",
        "forward(get_embedding)",
        "forward(pp_proxy_tensors)",
    ),
    "srt/models/qwen4_exp.py": ("Qwen4ExpForConditionalGeneration", "ple", "is_qsa"),
}

# The routed forward against SGLang's forward of the same eager verify step (check
# mode), on the step's worst row: SGLang's own run-to-run spread on this model,
# until each kernel's measured bounds replace them.
NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        "verify.logits.cosine": 0.1,
        "verify.logits.rel": 2.5,
        "verify.hidden.cosine": 0.3,
        "verify.hidden.rel": 4.0,
    },
)


def _text(hf_config):
    """The text model's config: the VL checkpoint nests it."""
    return getattr(hf_config, "text_config", None) or hf_config


def is_35b_a3b(hf_config) -> bool:
    """Whether a Qwen4-Exp config is Qwen4-35B-A3B's shape (the dispatchers' key). The
    MTP draft's config has its own layer count, so the layers are not part of it."""
    t = _text(hf_config)
    return all(
        getattr(t, k, None) == HF_CONFIG[k]
        for k in ("hidden_size", "num_experts", "num_experts_per_tok")
    )


def _kinds(text) -> list[str]:
    """The layer kinds: ``gdn`` (linear attention) or ``qsa``."""
    return ["qsa" if t == "full_attention" else "gdn" for t in text.layer_types]


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    """What ``SPEC.requires`` cannot state: the nested text config (its shapes and
    layer pattern), the checkpoint's dtype and the GDN state dtypes."""
    from sglang.srt.configs.mamba_utils import mamba2_state_dtype

    t = _text(hf_config)
    want = {**HF_CONFIG, **INDEXER_CONFIG}
    reasons = [
        f"config {k}={getattr(t, k, None)!r}, the forward is built for {v!r}"
        for k, v in want.items()
        if getattr(t, k, None) != v
    ]
    layer_types = list(getattr(t, "layer_types", None) or ())
    pattern = list(LAYER_PATTERN) * (HF_CONFIG["num_hidden_layers"] // 4)
    if layer_types != pattern:
        reasons.append(
            "layer_types: the forward runs 3 linear-attention layers, then a "
            "full-attention one, over 40 layers"
        )
    quant = getattr(hf_config, "quantization_config", None) or {}
    if quant:
        reasons.append(
            f"needs the BF16 checkpoint, got quant_method {quant.get('quant_method')!r}"
        )
    dtypes = mamba2_state_dtype(hf_config)
    if dtypes.conv != torch.bfloat16 or dtypes.temporal not in SSM_DTYPES:
        reasons.append(
            f"GDN states conv {dtypes.conv}, SSM {dtypes.temporal}: the forward "
            "reads a bf16 conv state and an f32 or bf16 SSM state"
        )
    return reasons


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.runtime_context import get_parallel

    m, p = model.model, get_parallel()
    reasons = []
    widths = (p.tp_size, p.pp_size, p.attn_cp_size, p.moe_ep_size)
    if widths != (1, 1, 1, 1):
        reasons.append(
            f"TP {p.tp_size} / PP {p.pp_size} / CP {p.attn_cp_size} / EP "
            f"{p.moe_ep_size}: the forward runs the whole model on one GPU"
        )
    if getattr(model, "capture_aux_hidden_states", False):
        reasons.append("auxiliary hidden states (EAGLE3 / DFLASH): none are captured")
    kinds = _kinds(_text(hf_config))
    if m.start_layer != 0 or m.end_layer != len(m.layers) or len(m.layers) != len(kinds):  # fmt: skip
        reasons.append(f"layers {m.start_layer}..{m.end_layer} of {len(m.layers)}")
        return reasons
    for i, (layer, kind) in enumerate(zip(m.layers, kinds)):
        is_gdn = getattr(layer, "linear_attn", None) is not None
        if is_gdn != (kind == "gdn") or (kind == "qsa" and not getattr(layer, "is_qsa", False)):  # fmt: skip
            reasons.append(f"layer {i}: not the {kind} layer the config declares")
            continue
        if (getattr(layer, "ple", None) is not None) != (i == 1):
            reasons.append(f"layer {i}: the forward runs PLE on layer 1 only")
    emb = getattr(getattr(m, "embed_tokens", None), "weight", None)
    if (
        not isinstance(emb, torch.Tensor)
        or emb.dtype != torch.bfloat16
        or emb.dim() != 2
        or emb.shape[1] != HF_CONFIG["hidden_size"]
    ):
        reasons.append("the token embedding must be a bf16 table of the hidden size")
    return reasons


class _Built:
    """The routed forward of a verify step."""

    def __init__(self, lm):
        self.lm = lm

    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        get_embedding=False,
        pp_proxy_tensors=None,
        *_,
        **__,
    ):
        """``Qwen4ExpForConditionalGeneration.forward`` for a routed verify step."""
        lm = self.lm
        return type(lm).forward(
            lm, input_ids, positions, forward_batch, get_embedding, pp_proxy_tensors
        )


def _build(model, hf_config, ctx) -> _Built:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Qwen4-35B-A3B monokernel: build inside a capture")
    logger.info(
        "Qwen4-35B-A3B monokernel: verify steps of %s requests x %d tokens run "
        "SGLang's layers",
        sorted(w // TOKENS for w in ctx.widths),
        TOKENS,
    )
    return _Built(model)


SPEC = MonoSpec(
    name="qwen4_35b_a3b",
    devices={
        "gfx950": DeviceLimits(widths=WIDTHS, tp_sizes=(TP,), resident_blocks=BLOCKS)
    },
    # the forward serves EAGLE target verify steps only
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"triton", "aiter"}),
        server_args={
            # the checkpoint's MTP layer (NEXTN resolves to EAGLE): verify steps of
            # one draft chain of 3 steps, 4 rows a request
            "speculative_algorithm": frozenset({"EAGLE"}),
            "speculative_eagle_topk": frozenset({1}),
            "speculative_num_steps": frozenset({3}),
            "speculative_num_draft_tokens": frozenset({4}),
            # the verify writes every draft token's GDN state to the verify
            # scratch; ReplaySSM keeps none
            "enable_linear_replayssm": frozenset({False}),
            "enable_linear_replayssm_spec": frozenset({False}),
            # the experts in AITER's fused MoE layout
            "moe_runner_backend": frozenset({"auto", "aiter"}),
            # bf16 K / V
            "kv_cache_dtype": frozenset({"auto", "bfloat16"}),
            # HiSparse maps the logical KV slots to device rows
            "enable_hisparse": frozenset({False}),
        },
        env={
            "SGLANG_USE_AITER": True,
            # PP spec remaps verify scratch rows; request r's rows are row r
            "SGLANG_ENABLE_PP_SPEC": False,
        },
    ),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
)
