"""The Muse Spark TLX spec on CPU: named registration, the configurations it accepts
and refuses before load, and the runner's host glue (the rows' key counts and write
slots, stage 0, the steps of several requests on the model's own forward)."""

import importlib.util
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
    from sglang.kernels.plugin_kernels.amd.spec import Plan, ShapeKey
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry
    from sglang.srt.monokernels.spec import Plan, ShapeKey

from test_muse_spark_spec import CFG, OMNI  # noqa: E402

import sgl_amd_mono
from sgl_amd_mono.muse_spark import spec as flydsl
from sgl_amd_mono.muse_spark.muse_tlx import runner as tlx_runner
from sgl_amd_mono.muse_spark.muse_tlx import spec as tlx

MUSE = ["MuseSparkForConditionalGeneration"]


def test_only_the_stock_end_layers_can_have_native_bf16_experts(monkeypatch):
    monkeypatch.setattr(tlx, "_model_mismatch_reasons", lambda model: [])
    bf16 = type("MuseSpark1xNativeExperts", (), {})
    mxfp4 = type("MuseSpark1xMxfp4Experts", (), {})
    layers = [
        SimpleNamespace(mlp=SimpleNamespace(experts=e()))
        for e in (bf16, mxfp4, mxfp4, bf16)
    ]
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers))
    )
    assert tlx.SPEC.model_disable_reasons(model, None, {}) == []
    layers[2].mlp.experts = bf16()
    assert tlx.SPEC.model_disable_reasons(model, None, {}) == [
        "layer 2: the TLX kernel requires MXFP4 experts, got native BF16 experts"
    ]


@pytest.mark.parametrize("rank", [0, 1])
def test_a_rank_precompile_error_stops_build_on_every_rank(monkeypatch, rank):
    from sglang.srt import runtime_context

    group = SimpleNamespace(cpu_group=object(), device_group=object())
    p = SimpleNamespace(tp_rank=rank, tp_size=2, tp_group=group)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: p)
    monkeypatch.setattr(
        runtime_context, "get_model", lambda: SimpleNamespace(kv_cache_dtype="bf16")
    )
    monkeypatch.setattr(
        runtime_context, "get_schedule", lambda: SimpleNamespace(page_size=64)
    )
    lm = SimpleNamespace(
        layers=[], _ffn_boundaries=[], norm=SimpleNamespace(weight=torch.zeros(1))
    )
    model = SimpleNamespace(model=SimpleNamespace(language_model=lm))
    runner = mock.Mock(layers={})
    error = "ValueError: cannot compile"
    if rank == 1:
        runner.precompile.side_effect = ValueError("cannot compile")
    monkeypatch.setattr(tlx, "MuseTlxRunner", lambda **kwargs: runner)

    def gather(status, local, *, group):
        assert local == (error if rank == 1 else None)
        status[:] = [None, error]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    ctx = SimpleNamespace(copies={}, deadline_s=4.0, widths=(1,))
    with pytest.raises(RuntimeError, match=f"precompile failed on rank 1: {error}"):
        tlx.SPEC.build(model, None, ctx)


@pytest.mark.parametrize("rank", [0, 1])
def test_a_rank_cache_validation_error_refuses_binding_everywhere(monkeypatch, rank):
    from sglang.srt import runtime_context
    from sglang.srt.model_executor import forward_context

    pool = object()
    backend = SimpleNamespace(token_to_kv_pool=pool)
    group = SimpleNamespace(world_size=2, cpu_group=object())
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)
    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(tp_group=group)
    )
    runner = mock.Mock()
    runner.cache_reasons.return_value = []
    if rank == 1:
        runner.cache_reasons.side_effect = KeyError(7)
    reasons = [[], ["cache validation failed: KeyError: 7"]]

    def gather(every, local, *, group):
        assert local == reasons[rank]
        every[:] = reasons

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    built = SimpleNamespace(runner=runner)
    with pytest.raises(
        ValueError, match="rank 1: cache validation failed: KeyError: 7"
    ):
        tlx._TlxBuilt._bind(built)

    runner.cache_reasons.assert_called_once_with(backend, pool)
    runner.bind.assert_not_called()


def test_muse_tlx_registers_as_a_named_implementation():
    with (
        mock.patch.dict(registry._REGISTRY, clear=True),
        mock.patch.dict(os.environ, {"SGLANG_AMD_MONO_MUSE_DRAFT": "1"}),
    ):
        sgl_amd_mono.register_specs()
        default, _ = registry.find_spec(
            backend=sgl_amd_mono.BACKEND, architectures=MUSE, isa="gfx950"
        )
        named = sgl_amd_mono.backend_of("tlx")
        target, _ = registry.find_spec(backend=named, architectures=MUSE, isa="gfx950")
        draft = ["DFlash2DraftModel"]
        assert registry.spec_registered(
            backend=sgl_amd_mono.BACKEND, architectures=draft
        )
        assert not registry.spec_registered(backend=named, architectures=draft)
    assert default is flydsl.SPEC
    assert target is tlx.SPEC


def _config_reasons(kv_cache_dtype, page_size, has_tlx=True, **changes):
    cfg = SimpleNamespace(
        **{
            **vars(CFG),
            "kv_cache_dtype": kv_cache_dtype,
            "page_size": page_size,
            "speculative_algorithm": None,
            **changes,
        }
    )
    with mock.patch.object(tlx, "_has_tlx", return_value=has_tlx):
        return tlx._config_disable_reasons(cfg, OMNI)


@pytest.mark.parametrize("kv", [("fp8_e4m3", 16), ("bf16", 64)])
def test_the_cookbook_and_bf16_caches_are_accepted(kv):
    assert _config_reasons(*kv) == []


@pytest.mark.parametrize("kv", [("fp8_e4m3", 64), ("bf16", 16)])
def test_other_caches_are_refused(kv):
    (why,) = _config_reasons(*kv)
    assert "KV cache" in why


def test_tlx_is_required():
    assert _config_reasons("fp8_e4m3", 16, has_tlx=False) == [
        "needs TLX (triton.language.extra.tlx: fbtriton or uTLX)"
    ]


@pytest.mark.parametrize(
    "spec",
    [object(), None],
    ids=["fbtriton: a module with a spec", "uTLX: added at import, no spec"],
)
def test_tlx_is_found_by_importing_it(spec):
    """fbtriton ships ``triton.language.extra.tlx`` as a module; uTLX (triton-ext) adds
    it through Triton's extension hook, so ``find_spec`` finds nothing there. Either way
    the import works, and that is what counts."""
    with (
        mock.patch.object(tlx.importlib, "import_module", return_value=object()),
        mock.patch.object(importlib.util, "find_spec", return_value=spec),
    ):
        assert tlx._has_tlx()


def test_no_tlx_without_the_import():
    with mock.patch.object(
        tlx.importlib, "import_module", side_effect=ModuleNotFoundError("tlx")
    ):
        assert not tlx._has_tlx()


@pytest.mark.parametrize("algorithm", ["DFLASH", "EAGLE"])
def test_speculative_decoding_is_refused(algorithm):
    (why,) = _config_reasons("fp8_e4m3", 16, speculative_algorithm=algorithm)
    assert "serves plain decode" in why
    assert tlx.Feature.SPECULATIVE_DECODING not in tlx.SPEC.features
    assert tlx.Feature.SPECULATIVE_DECODING in flydsl.SPEC.features


def test_the_spec_serves_up_to_sixteen_decode_requests_on_gfx950():
    # decode batches of 1, 2, 4, 8 and 16 (3, 5-7 and 9-15 replay the next graph,
    # padded)
    assert tlx.SPEC.widths("gfx950") == (1, 2, 4, 8, 16) and list(tlx.SPEC.devices) == [
        "gfx950"
    ]
    # layers 0 and 61 run SGLang's attention, which reads the side tables
    assert tlx.SPEC.unread_metadata == frozenset()


def test_verify_rows_count_their_drafts_before_them():
    # SGLang's verify seq_lens: the keys before the 8 draft rows
    lens = tlx_runner.row_lengths(torch.tensor([100]), 8, 8, verify=True)
    assert lens.tolist() == list(range(101, 109)) and lens.dtype == torch.int32
    # a decode step's seq_lens include its row
    assert tlx_runner.row_lengths(torch.tensor([100]), 1, 1, verify=False).tolist() == [
        100
    ]


def test_sliding_layers_write_their_swa_slots():
    loc = torch.tensor([5, 6, 0, 9])
    swa = torch.arange(10) * 10
    assert tlx_runner.write_slots(loc, 2, None).tolist() == [5, 6]
    assert tlx_runner.write_slots(loc, 4, swa).tolist() == [50, 60, 0, 90]


def _runner(use_kernels, layers=4):
    modules = [mock.Mock(return_value=(f"s{i}", f"a{i}", None)) for i in range(layers)]
    with mock.patch.object(tlx_runner, "USE_KERNELS", use_kernels):
        r = tlx_runner.MuseTlxRunner(
            modules=modules,
            boundaries=[None] * layers,
            rank=0,
            npes=1,
            cpu_group=None,
            device="cpu",
        )
    return r, modules


def test_kernels_on_need_the_builds_kv_format():
    with pytest.raises(ValueError, match="KV format"):
        _runner(use_kernels=True)


def test_stage_zero_runs_every_layer_on_sglang():
    r, modules = _runner(use_kernels=False)
    assert r.kernel_layers == frozenset({1, 2}) and r.variants(8, 8) == set()
    r.precompile(8, 8)
    for i in range(4):
        out = r.launch(
            i=i, rows=8, q_len=8, positions=None, forward_batch=None,
            stream="s", attn_input="a", pre_norm_dtype=None,
        )  # fmt: skip
        assert out == (f"s{i}", f"a{i}") and modules[i].call_count == 1
    r.end_step()
    assert int(r.step) == 1


@pytest.mark.parametrize(
    "mode, batch_size, tokens_per_request",
    [("target_verify", 1, 8), ("decode", 1, 2), ("decode", 17, 1)],
)
def test_steps_outside_plain_decode_use_the_models_forward(
    mode, batch_size, tokens_per_request
):
    original = mock.Mock(return_value="native")
    lm = SimpleNamespace(model=SimpleNamespace(language_model=None))
    built = tlx._TlxBuilt(lm, runner=None, original=original)
    plan = Plan(
        key=ShapeKey(
            forward_mode=mode,
            batch_size=batch_size,
            tokens_per_request=tokens_per_request,
        )
    )
    assert built.forward(plan, "ids", "pos", "batch") == "native"
    original.assert_called_once_with("ids", "pos", "batch", input_embeds=None)


@pytest.mark.parametrize("batch_size", tlx.WIDTHS)
def test_plain_decode_widths_use_the_tlx_runner(monkeypatch, batch_size):
    backbone = mock.Mock(return_value="hidden")
    monkeypatch.setattr(tlx._TlxBuilt, "_backbone", backbone)
    monkeypatch.setattr(tlx, "_embed", lambda module, ids: ("embeds", module, ids))
    original = mock.Mock()
    logits = mock.Mock(return_value="logits")
    lm = SimpleNamespace(
        model=SimpleNamespace(language_model=None),
        get_input_embeddings=lambda: "table",
        logits_processor=logits,
        lm_head="head",
    )
    built = tlx._TlxBuilt(lm, runner=None, original=original)
    plan = Plan(
        key=ShapeKey(forward_mode="decode", batch_size=batch_size, tokens_per_request=1)
    )
    assert built.forward(plan, "ids", "pos", "batch") == "logits"
    backbone.assert_called_once_with(plan, "pos", "batch", ("embeds", "table", "ids"))
    logits.assert_called_once_with("ids", "hidden", "head", "batch", None)
    original.assert_not_called()
