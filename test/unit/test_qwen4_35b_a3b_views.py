"""The Qwen4-35B-A3B launches' layer views on CPU: what the kernel assumes of
SGLang's post-load params of the BF16 checkpoint (meta tensors of the real shapes)
and the reason it gives for each param in another layout: a weight in another
layout would not fault, it would produce plausible garbage."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.qwen4_35b_a3b.gfx950 import weights


def _meta(*shape, dtype=torch.bfloat16, **attrs):
    t = torch.empty(*shape, dtype=dtype, device="meta")
    for k, v in attrs.items():
        setattr(t, k, v)
    return t


def _w(*shape, dtype=torch.bfloat16):
    return SimpleNamespace(weight=_meta(*shape, dtype=dtype))


def _linear(n, k, dtype=torch.bfloat16, bias=None):
    """An UnquantizedLinearMethod linear as SGLang keeps it: row-major [N, K]."""
    return SimpleNamespace(weight=_meta(n, k, dtype=dtype), bias=bias)


def _hc():
    return SimpleNamespace(
        hc_norm=_w(8192),
        input_mix_weight_down=_w(256, 8192),
        input_mix_weight_up=_w(8192, 256),
        block_inject_weight=_w(4, 8192),
    )


def _experts(**changes):
    """UnquantizedFusedMoEMethod's params for AITER: the 256 routed experts and the
    fused shared expert, (16, 16)-shuffled."""
    E = 257
    experts = SimpleNamespace(
        num_fused_shared_experts=1,
        moe_runner_config=SimpleNamespace(activation="silu"),
        quant_method=SimpleNamespace(w13_swiglu_interleaved=False),
        w13_weight=_meta(E, 1024, 2048, is_shuffled=True),
        w2_weight=_meta(E, 2048, 512, is_shuffled=True),
    )
    for k, v in changes.items():
        setattr(experts, k, v)
    return experts


def _ple():
    return SimpleNamespace(
        key_proj=_w(8192, 2048),
        value_proj=_w(2048, 2048),
        norm_key=_w(8192),
        norm_query=_w(8192),
        norm_conv=_w(8192),
        conv1d=_w(8192, 1, 4),
        ple_embedding=SimpleNamespace(
            ngram_embedding=SimpleNamespace(
                weight=_meta(1000, 128), weight_scale=_meta(1)
            )
        ),
    )


def _layer(kind, ple=False, **changes):
    """A decoder layer as SGLang builds it, its tensors on the meta device."""
    layer = SimpleNamespace(
        attn_hyper_connection=_hc(),
        mlp_hyper_connection=_hc(),
        mlp=SimpleNamespace(
            experts=_experts(), gate=_w(256, 2048), shared_expert_gate=_w(1, 2048)
        ),
        ple=_ple() if ple else None,
    )
    if kind == "gdn":
        layer.linear_attn = SimpleNamespace(
            in_proj_qkvz=_linear(12288, 2048),
            in_proj_ba=_linear(64, 2048),
            out_proj=_linear(2048, 4096),
            A_log=_meta(32, dtype=torch.float32),
            dt_bias=_meta(32),
            conv1d=_w(8192, 1, 4),
            norm=_w(128),
        )
    else:
        layer.is_qsa = True
        layer.qkv_proj = _linear(9216, 2048)
        layer.o_proj = _linear(2048, 4096)
        layer.q_norm, layer.k_norm = _w(256), _w(256)
        layer.indexer = SimpleNamespace(
            index_qk_proj=_linear(640, 2048), q_layernorm=_w(128), k_layernorm=_w(128)
        )
    for path, value in changes.items():
        owner, name = layer, path
        while "." in name:
            head, name = name.split(".", 1)
            owner = getattr(owner, head)
        setattr(owner, name, value)
    return layer


def test_the_views_accept_the_layers():
    assert weights.layer_reasons(_layer("gdn"), 0, "gdn") == []
    assert weights.layer_reasons(_layer("gdn", ple=True), 1, "gdn") == []
    assert weights.layer_reasons(_layer("qsa"), 3, "qsa") == []
    assert weights.ngram_reasons(_layer("gdn", ple=True).ple) == []
    assert weights.mixer_reasons(_hc()) == []


@pytest.mark.parametrize(
    "kind, changes",
    [
        ("gdn", {"mlp.experts.num_fused_shared_experts": 0}),
        ("gdn", {"mlp.experts.w13_weight": _meta(257, 1024, 2048, is_shuffled=False)}),
        (
            "gdn",
            {"mlp.experts.quant_method": SimpleNamespace(w13_swiglu_interleaved=True)},
        ),
        ("gdn", {"mlp.experts.moe_runner_config": SimpleNamespace(activation="gelu")}),
        (
            "gdn",
            {
                "mlp.experts.w2_weight": _meta(
                    257, 2048, 256, dtype=torch.uint8, is_shuffled=True
                )
            },
        ),
        ("gdn", {"mlp.experts.w13_weight": _meta(256, 1024, 2048, is_shuffled=True)}),
        (
            "gdn",
            {"linear_attn.in_proj_qkvz": _linear(12288, 2048, torch.float8_e4m3fn)},
        ),
        ("gdn", {"linear_attn.out_proj": _linear(2048, 4096, bias=_meta(2048))}),
        ("gdn", {"linear_attn.in_proj_ba": _linear(128, 2048)}),
        ("gdn", {"linear_attn.conv1d": _w(8192, 4)}),
        ("gdn", {"attn_hyper_connection.hc_norm": _w(8192, dtype=torch.float32)}),
        ("qsa", {"indexer.index_qk_proj": _linear(640, 1024)}),
        ("qsa", {"qkv_proj": _linear(13312, 2048)}),
        ("qsa", {"q_norm": _w(128)}),
        ("qsa", {"mlp.gate": _w(512, 2048)}),
    ],
    ids=[
        "no fused shared expert",
        "unshuffled experts",
        "interleaved gate and up",
        "activation",
        "quantized experts",
        "no shared expert row",
        "fp8 projection",
        "projection bias",
        "wide b / a projection",
        "conv weight",
        "f32 norm",
        "index projection",
        "flash-next qkv projection",
        "q norm",
        "router",
    ],
)
def test_each_unsupported_view_is_refused(kind, changes):
    assert len(weights.layer_reasons(_layer(kind, **changes), 3, kind)) == 1


@pytest.mark.parametrize(
    "table, scale",
    [
        (_meta(1000, 128, dtype=torch.float8_e4m3fn), _meta(1)),
        (torch.empty(8, 128, dtype=torch.bfloat16), _meta(1)),
        (_meta(1000, 160), _meta(1)),
        (_meta(1000, 128), torch.full((1,), 0.5, dtype=torch.bfloat16)),
    ],
    ids=["fp8 table", "offloaded table", "flash-next head dim", "scaled table"],
)
def test_each_unsupported_ngram_table_is_refused(table, scale):
    ple = _layer("gdn", ple=True).ple
    ple.ple_embedding.ngram_embedding = SimpleNamespace(
        weight=table, weight_scale=scale
    )
    assert len(weights.ngram_reasons(ple)) == 1


def test_a_unit_ngram_scale_is_accepted():
    ple = _layer("gdn", ple=True).ple
    ple.ple_embedding.ngram_embedding.weight_scale = torch.ones(1, dtype=torch.bfloat16)
    assert weights.ngram_reasons(ple) == []


def test_the_mtp_draft_views_are_checked():
    lm = SimpleNamespace(
        model=SimpleNamespace(layers=[_layer("qsa")], hyper_connection_mixer=_hc()),
        pre_fc_norm_embedding=_w(2048),
        pre_fc_norm_hidden=_w(8192),
        fc_embedding=_w(2048, 2048),
        fc_hidden=_w(2048, 2048),
    )
    assert weights.mtp_reasons(lm) == []
    lm.fc_hidden = None
    assert len(weights.mtp_reasons(lm)) == 1
