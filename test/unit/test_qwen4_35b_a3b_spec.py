"""The Qwen4-35B-A3B gfx950 monokernel spec on CPU (RFC #43949): the Qwen4-Exp family
spec that selects it over Qwen3.8-Flash-Next, the MTP draft that keeps SGLang's
forward, the configurations and models it refuses, the verify widths it serves and
its routed forward. SGLang checks the declared requirements, the same way for every
spec."""

import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

import sgl_amd_mono
from sgl_amd_mono.qwen4_35b_a3b import HF_CONFIG, INDEXER_CONFIG, LAYER_PATTERN
from sgl_amd_mono.qwen4_35b_a3b import spec as a3b
from sgl_amd_mono.qwen4_exp import spec as family
from sgl_amd_mono.qwen38_flash_next import HF_CONFIG as Q38_CONFIG
from sgl_amd_mono.qwen38_flash_next import INDEXER_CONFIG as Q38_INDEXER
from sgl_amd_mono.qwen38_flash_next import draft as q38_draft
from sgl_amd_mono.qwen38_flash_next import spec as q38

TARGET, DRAFT = "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"
# Qwen/Qwen4-35B-A3B-1118 config.json, text_config
TEXT = SimpleNamespace(
    **HF_CONFIG,
    **INDEXER_CONFIG,
    layer_types=list(LAYER_PATTERN) * 10,
    mamba_ssm_dtype="float32",
    max_position_embeddings=1048576,
    eos_token_id=248044,
)
VL = SimpleNamespace(text_config=TEXT, architectures=[TARGET])
FLASH_NEXT = SimpleNamespace(
    text_config=SimpleNamespace(**Q38_CONFIG, **Q38_INDEXER),
    architectures=[TARGET],
    quantization_config={"quant_method": "quark"},
)
CFG = SimpleNamespace(context_length=None)


def _replace(ns, **changes):
    return SimpleNamespace(**{**vars(ns), **changes})


class _Lm:
    """A model whose forward records its arguments."""

    def __init__(self):
        self.ran = []

    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        get_embedding=False,
        pp_proxy_tensors=None,
    ):
        self.ran.append(
            (input_ids, positions, forward_batch, get_embedding, pp_proxy_tensors)
        )
        return "the model's forward"


# ------------------------------------------------------------------ registry
def test_the_plugin_registers_the_qwen4_exp_family_spec():
    # what SGLang's load_plugins() runs, from the sglang.srt.plugins entry point
    sgl_amd_mono.register_specs()
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=[TARGET], isa="gfx950"
    )
    assert found is family.SPEC, why


def test_each_checkpoint_selects_its_own_spec():
    assert family.model_spec(VL) is a3b
    assert family.model_spec(FLASH_NEXT) is q38
    # SGLang loads the MTP draft with the draft's own layer count
    draft = _replace(VL, text_config=_replace(TEXT, num_hidden_layers=1))
    assert a3b.is_35b_a3b(draft)
    flash_next_draft = _replace(
        FLASH_NEXT,
        text_config=_replace(FLASH_NEXT.text_config, num_hidden_layers=1),
    )
    assert not a3b.is_35b_a3b(flash_next_draft)


def test_sglang_routes_both_models_by_the_same_limits():
    # SGLang reads the widths, TP sizes and grid of the registered family spec
    assert family.SPEC.devices == a3b.SPEC.devices
    assert a3b.SPEC.widths("gfx950") == (4, 8, 12, 16, 20, 24, 28, 32)
    assert a3b.SPEC.api_version == registry.MONOKERNEL_API_VERSION
    assert registry.Feature.SPECULATIVE_DECODING in family.SPEC.features


# ------------------------------------------------------------------- configs
def test_the_35b_a3b_config_is_accepted():
    assert a3b._config_disable_reasons(CFG, VL) == []


@pytest.mark.parametrize(
    "hf_config",
    [
        _replace(VL, text_config=_replace(TEXT, num_experts_per_tok=10)),
        _replace(VL, text_config=_replace(TEXT, linear_num_value_heads=48)),
        _replace(VL, text_config=_replace(TEXT, indexer_budget=4096)),
        _replace(VL, text_config=_replace(TEXT, layer_types=["linear_attention"] * 40)),
        _replace(VL, quantization_config={"quant_method": "fp8"}),
        _replace(VL, text_config=_replace(TEXT, mamba_ssm_dtype="float16")),
    ],
    ids=[
        "top-k",
        "value heads",
        "index budget",
        "layer pattern",
        "quantized",
        "ssm dtype",
    ],
)
def test_each_unsupported_config_is_one_reason(hf_config):
    assert len(a3b._config_disable_reasons(CFG, hf_config)) == 1


def _server_args(**changes):
    args = {arg: next(iter(ok)) for arg, ok in a3b.SPEC.requires.server_args.items()}
    return SimpleNamespace(**{**args, "context_length": None, **changes})


def _family_reasons(cfg):
    try:
        import sglang.srt.arg_groups.model_override_base as overrides
        import sglang.srt.kernel_plugins.amd.binding as binding
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        import sglang.srt.arg_groups.overrides as overrides
        import sglang.srt.monokernels.guards as binding
    with (
        mock.patch.object(binding, "features_in_use", return_value=set()),
        mock.patch.object(
            overrides, "attention_backends_of", return_value=("aiter", "aiter")
        ),
        mock.patch.dict(os.environ, {"SGLANG_USE_AITER": "1"}),
    ):
        return family._config_disable_reasons(cfg, VL)


def test_the_dispatcher_checks_the_selected_specs_requirements():
    assert _family_reasons(_server_args()) == []
    assert len(_family_reasons(_server_args(speculative_num_steps=2))) == 1
    assert len(_family_reasons(_server_args(kv_cache_dtype="fp8_e4m3"))) == 1


# -------------------------------------------------------------------- models
def _layer(kind, ple=False):
    layer = SimpleNamespace(ple=SimpleNamespace() if ple else None)
    if kind == "gdn":
        layer.linear_attn = SimpleNamespace()
    else:
        layer.linear_attn, layer.is_qsa = None, True
    return layer


def _model(**changes):
    kinds = ["qsa" if t == "full_attention" else "gdn" for t in TEXT.layer_types]
    layers = [_layer(k, ple=i == 1) for i, k in enumerate(kinds)]
    emb = torch.empty(248320, 2048, dtype=torch.bfloat16, device="meta")
    m = SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        embed_tokens=SimpleNamespace(weight=emb),
    )
    lm = SimpleNamespace(model=m, capture_aux_hidden_states=False)
    for name, value in changes.items():
        setattr(lm, name, value)
    return lm


def _model_reasons(lm, tp=1):
    parallel = SimpleNamespace(tp_size=tp, pp_size=1, attn_cp_size=1, moe_ep_size=1)
    with mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
        return a3b._model_disable_reasons(lm, VL, {})


def test_the_model_is_accepted():
    assert _model_reasons(_model()) == []


def test_each_unsupported_model_is_one_reason():
    assert len(_model_reasons(_model(), tp=2)) == 1
    assert len(_model_reasons(_model(capture_aux_hidden_states=True))) == 1
    lm = _model()
    lm.model.layers[5].ple = SimpleNamespace()
    assert len(_model_reasons(lm)) == 1
    lm = _model()
    lm.model.layers[3].is_qsa = False
    assert len(_model_reasons(lm)) == 1
    lm = _model()
    lm.model.embed_tokens.weight = torch.empty(
        248320, 2048, dtype=torch.float16, device="meta"
    )
    assert len(_model_reasons(lm)) == 1
    lm = _model()
    lm.model.end_layer = 20  # pipeline stage
    assert len(_model_reasons(lm)) == 1


# ------------------------------------------------------------------- forward
def test_a_routed_verify_returns_the_models_forward():
    lm = _Lm()
    key = registry.ShapeKey("target_verify", batch_size=8, tokens_per_request=4)
    out = a3b._Built(lm).forward(registry.Plan(key=key), "ids", "positions", "batch")
    assert out == "the model's forward"
    assert lm.ran == [("ids", "positions", "batch", False, None)]


def _draft_mismatch(text) -> list[str]:
    """SGLang's check of a found draft spec (install_monokernel_forward): its
    hf_config requirements on the draft's config, whose text fields SGLang flattens
    onto the top level; any mismatch keeps the draft's forward."""
    flat = SimpleNamespace(**vars(text), architectures=[DRAFT])
    return [
        key
        for key, want in q38_draft.SPEC.requires.hf_config.items()
        if getattr(flat, key, None) != want
    ]


def test_the_35b_a3b_draft_keeps_sglangs_forward():
    sgl_amd_mono.register_specs()
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=[DRAFT], isa="gfx950"
    )
    assert found is q38_draft.SPEC, why
    assert _draft_mismatch(_replace(TEXT, num_hidden_layers=1))
    assert not _draft_mismatch(_replace(FLASH_NEXT.text_config, num_hidden_layers=1))
