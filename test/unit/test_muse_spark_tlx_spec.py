"""The Muse Spark TLX spec on CPU (SGLANG_AMD_MONO_MUSE_IMPL=tlx): the switch registers it
in place of the FlyDSL one (and the FlyDSL one by default), the configurations it accepts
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


def _registered(impl):
    """The Muse Spark target spec and the draft's that ``register_specs`` registers under
    ``SGLANG_AMD_MONO_MUSE_IMPL=impl`` (None: unset), in a registry of their own."""
    env = {k: v for k, v in os.environ.items() if k != "SGLANG_AMD_MONO_MUSE_IMPL"}
    if impl is not None:
        env["SGLANG_AMD_MONO_MUSE_IMPL"] = impl
    with (
        mock.patch.dict(registry._REGISTRY, clear=True),
        mock.patch.dict(os.environ, env, clear=True),
    ):
        sgl_amd_mono.register_specs()
        target, _ = registry.find_spec(
            backend=sgl_amd_mono.BACKEND, architectures=MUSE, isa="gfx950"
        )
        draft, _ = registry.find_spec(
            backend=sgl_amd_mono.BACKEND,
            architectures=["DFlash2DraftModel"],
            isa="gfx950",
        )
    return target, draft


@pytest.mark.parametrize("impl", [None, "flydsl"])
def test_flydsl_is_the_default(impl):
    target, draft = _registered(impl)
    assert target is flydsl.SPEC and draft is not None


def test_without_the_switch_every_spec_registers_as_listed():
    """SGLANG_AMD_MONO_MUSE_IMPL unset: ``register_specs`` registers exactly ``SPECS``,
    the Muse Spark target included, as without the TLX implementation."""
    env = {k: v for k, v in os.environ.items() if k not in ("SGLANG_AMD_MONO_MUSE_IMPL", "SGLANG_AMD_MONO_MUSE_DRAFT")}  # fmt: skip
    calls = []
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(
            registry, "register", side_effect=lambda **kw: calls.append(kw)
        ),
    ):
        sgl_amd_mono.register_specs()
    got = {(c["architecture"], c["model_type"]): c["path"] for c in calls}
    assert len(calls) == len(sgl_amd_mono.SPECS) and got == sgl_amd_mono.SPECS
    assert got[(MUSE[0], None)] == "sgl_amd_mono.muse_spark.spec:SPEC"


def test_tlx_replaces_the_target_spec_only():
    target, draft = _registered("tlx")
    assert target is tlx.SPEC and target.name == "muse_spark_tlx"
    assert draft is not None  # the DFlash2 draft keeps its kernels


def test_an_unknown_impl_registers_no_target_spec_and_says_why():
    with (
        mock.patch.dict(registry._REGISTRY, clear=True),
        mock.patch.dict(os.environ, {"SGLANG_AMD_MONO_MUSE_IMPL": "unknown"}),
    ):
        with pytest.raises(
            ValueError, match="unknown SGLANG_AMD_MONO_MUSE_IMPL='unknown'"
        ):
            sgl_amd_mono.register_specs()
        target, why = registry.find_spec(
            backend=sgl_amd_mono.BACKEND, architectures=MUSE, isa="gfx950"
        )
        # every other model's spec is still registered
        assert target is None and registry.spec_registered(
            backend=sgl_amd_mono.BACKEND, architectures=["DFlash2DraftModel"]
        ), why


def _config_reasons(kv_cache_dtype, page_size, has_tlx=True, **changes):
    cfg = SimpleNamespace(
        **{
            **vars(CFG),
            "kv_cache_dtype": kv_cache_dtype,
            "page_size": page_size,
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


def test_another_draft_block_is_refused():
    (why,) = _config_reasons("fp8_e4m3", 16, speculative_num_draft_tokens=4)
    assert "4 draft tokens" in why


def test_the_spec_serves_up_to_sixteen_decode_requests_on_gfx950():
    # decode batches of 1, 2, 4, 8 and 16 (3, 5-7 and 9-15 replay the next graph,
    # padded); DFlash2 verifies of 8 rows, one or two requests, are widths 8 and 16 too
    assert tlx.SPEC.widths("gfx950") == (1, 2, 4, 8, 16) and list(tlx.SPEC.devices) == [
        "gfx950"
    ]
    # layers 0 and 61 run SGLang's attention, which reads the side tables
    assert tlx.SPEC.unread_metadata == frozenset()


def test_verify_rows_count_their_drafts_before_them():
    # SGLang's verify seq_lens: the keys before the 8 draft rows
    lens = tlx_runner.row_lengths(torch.tensor([100]), 8, 8, verify=True)
    assert lens.tolist() == list(range(101, 109)) and lens.dtype == torch.int32
    # two verifies: each request's rows after its own keys
    lens = tlx_runner.row_lengths(torch.tensor([100, 7]), 16, 8, verify=True)
    assert lens.tolist() == list(range(101, 109)) + list(range(8, 16))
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
    assert r.kernel_layers == frozenset(range(4)) and r.variants(8, 8) == set()
    r.precompile(8, 8)
    for i in range(4):
        out = r.launch(
            i=i, rows=8, q_len=8, positions=None, forward_batch=None,
            stream="s", attn_input="a", pre_norm_dtype=None,
        )  # fmt: skip
        assert out == (f"s{i}", f"a{i}") and modules[i].call_count == 1
    r.end_step()
    assert int(r.step) == 1


def test_a_step_of_several_requests_runs_the_models_forward():
    original = mock.Mock(return_value="native")
    lm = SimpleNamespace(model=SimpleNamespace(language_model=None))
    built = tlx._TlxBuilt(lm, runner=None, original=original)
    # more than two verify requests, or more than 16 decode requests
    plan = Plan(
        key=ShapeKey(forward_mode="target_verify", batch_size=3, tokens_per_request=8)
    )
    assert built.forward(plan, "ids", "pos", "batch") == "native"
    original.assert_called_once_with("ids", "pos", "batch", input_embeds=None)
    plan = Plan(
        key=ShapeKey(forward_mode="decode", batch_size=17, tokens_per_request=1)
    )
    assert built.forward(plan, "ids", "pos", "batch") == "native"
    assert original.call_count == 2
