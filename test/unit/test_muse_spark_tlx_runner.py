"""The Muse Spark TLX runner's host side on CPU: how SGLang's step tensors map onto the
layer launch's operands (row lengths, KV slots and page tables of both pools, for
16- and 64-key pages), who owns the residual between launches, the launch variants
the build compiles and that no served launch needs another, the EP8 -> TP8 expert
slices and their MXFP4 layout, the dense packing, and check mode's ULP counts.
The kernels themselves are stubbed (``_launch_layer``, or a fake kernel module)."""

import ast
import os
import pathlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_amd_mono.muse_spark.muse_tlx import experts as ex
from sgl_amd_mono.muse_spark.muse_tlx import pack
from sgl_amd_mono.muse_spark.muse_tlx import runner as R
from sgl_amd_mono.muse_spark.muse_tlx.kernels.weights import bf16_tiles

KV_STRIDE = (
    128  # cache elements a slot: 2 KV heads x 64 (kernels/muse_spark/attention.py)
)


@pytest.fixture(autouse=True)
def _torch_step_ops():
    """These tests drive the runner on CPU with stand-in launches: the step setup and the
    final norm as torch ops (``step_prep`` has its own interpreter test, F1a / F2). Under
    TRITON_INTERPRET=1 the step setup runs ``step_prep`` instead, the same assertions."""
    prep = os.environ.get("TRITON_INTERPRET") == "1"
    with mock.patch.object(R, "STEP_PREP", prep), mock.patch.object(R, "FINAL_NORM_IN_LAUNCH", False):
        yield



# ------------------------------------------------------------------ KV format, deadline
@pytest.mark.parametrize(
    "name,page,want",
    [
        ("fp8_e4m3", 16, (torch.float8_e4m3fn, 16, 2047)),
        ("bf16", 64, (torch.bfloat16, 64, 2047)),
        ("bfloat16", 64, (torch.bfloat16, 64, 2047)),
    ],
)
def test_the_kv_format_is_the_servers_cache_and_sglangs_window(name, page, want):
    assert R.kv_format(name, page) == want


@pytest.mark.parametrize(
    "name,page", [("fp8_e4m3", 64), ("bf16", 16), ("fp8_e5m2", 16)]
)
def test_other_kv_formats_are_refused(name, page):
    with pytest.raises(ValueError, match="TLX kernels read"):
        R.kv_format(name, page)


def test_the_polls_trap_after_min_of_the_deadline_and_8_s():
    assert R.retries_for(None) == R.retries_for(60.0) == 1 << 26
    assert R.retries_for(5.0) == int(5.0 / R.RETRY_S) < 1 << 26
    assert R.retries_for(1e-9) == 1


# ------------------------------------------------------------------ row lengths and slots
def test_a_verify_rows_lengths_follow_sglangs_seq_lens():
    # SGLang's verify seq_lens: the keys before the 8 draft rows; row t is the token at
    # position seq + t, its length seq + t + 1, and the launch's L0 = seq_len[0] - 1 is
    # the first draft's position
    for dtype in (torch.int32, torch.int64):
        seq = torch.tensor([300], dtype=dtype)
        lens = R.row_lengths(seq, 8, 8, verify=True)
        assert lens.dtype == torch.int32 and lens.tolist() == list(range(301, 309))
        assert int(lens[0]) - 1 == 300
    # a decode step's seq_lens include its row (position seq - 1)
    assert R.row_lengths(torch.tensor([300]), 1, 1, verify=False).tolist() == [300]


def _pages(length: int, page: int, gen) -> torch.Tensor:
    """A request's page table: ``length`` keys on distinct random pages."""
    n = -(-length // page)
    return torch.randperm(4 * n + 8, generator=gen)[:n].to(torch.int32)


@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("rows", [1, 8])
def test_the_write_slot_is_where_the_attention_reads_the_rows_key(page, rows):
    """SGLang allocates a token's slot from its request's page table (``page * P + pos
    % P``); the launch writes K / V at ``slot * 128 + head * 64`` (head stage) and reads
    key ``j`` at ``(table[j // P] * P + j % P) * 128 + head * 64`` (attn stage). Both
    pools: the SWA pool through its own table and the full-to-SWA slot table."""
    gen = torch.Generator().manual_seed(page + rows)
    seq = 3000  # verify: keys before the rows; decode: keys including the row
    verify = rows > 1
    length = seq + rows if verify else seq
    full_table = _pages(length, page, gen)
    swa_table = _pages(length, page, gen)
    positions = torch.arange(length - rows, length)
    full_slots = full_table[positions // page].long() * page + positions % page
    # full_to_swa_index_mapping: every full slot of the request to its SWA slot
    full_to_swa = torch.zeros(int(full_table.max() + 1) * page, dtype=torch.int64)
    every = torch.arange(length)
    full_to_swa[full_table[every // page].long() * page + every % page] = (
        swa_table[every // page].long() * page + every % page
    )
    meta = SimpleNamespace(kv_indices=full_table[None], swa_page_table=swa_table[None])
    lens = R.row_lengths(torch.tensor([seq]), rows, rows, verify)
    for is_swa in (False, True):
        slot = R.write_slots(full_slots, rows, full_to_swa if is_swa else None)
        table = R.page_table(meta, is_swa, 1)[0]
        assert slot.dtype == torch.int32
        for row in range(rows):
            j = int(lens[row]) - 1  # the row's own key, as the head stage reads it
            for g in range(2):
                write = int(slot[row]) * KV_STRIDE + g * 64
                read = (int(table[j // page]) * page + j % page) * KV_STRIDE + g * 64
                assert write == read, (is_swa, row, g)


def test_a_page_table_is_int32_unit_stride_rows_of_the_layers_pool():
    meta = SimpleNamespace(
        kv_indices=torch.zeros(4, 32, dtype=torch.int32),
        swa_page_table=torch.ones(4, 8, dtype=torch.int32),
    )
    assert R.page_table(meta, False, 1).shape == (1, 32)
    assert R.page_table(meta, True, 1).eq(1).all()
    meta.kv_indices = torch.zeros(4, 32, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="full page table"):
        R.page_table(meta, False, 1)
    meta.swa_page_table = torch.zeros(32, 4, dtype=torch.int32).t()
    with pytest.raises(RuntimeError, match="SWA page table"):
        R.page_table(meta, True, 1)


# ------------------------------------------------------------------ residual ownership
def test_whole_rows_at_sglangs_layers_draft_taps_and_check_mode():
    layers = R.kernel_layer_ids(62, ends=False)
    assert layers == frozenset(range(1, 61))
    assert not R.whole_rows(1, layers, checked=False)
    assert R.whole_rows(60, layers, checked=False)  # layer 61 is SGLang's
    assert R.whole_rows(30, layers, checked=True)
    assert R.owned(3) == slice(3072, 4096)
    # BF16_MONO (the default): every layer a kernel layer, whole rows at the last only
    layers = R.kernel_layer_ids(62, ends=True)
    assert layers == frozenset(range(62))
    assert not R.whole_rows(0, layers, checked=False)
    assert not R.whole_rows(60, layers, checked=False)
    assert R.whole_rows(61, layers, checked=False)


class _Layer:
    """A decoder layer stand-in: SGLang's forward (a layer outside the kernels') and the
    attention module the runner reads."""

    def __init__(self, i, window):
        self.i = i
        self.self_attn = SimpleNamespace(
            attn=SimpleNamespace(layer_id=i, sliding_window_size=window),
            rotary_emb=None,
        )
        self.calls = 0

    def __call__(self, positions, stream, forward_batch, **kw):
        self.calls += 1
        return stream + 1000 * self.i, torch.full_like(kw["attn_input"], self.i), None


def _kernel_runner(layers=6, rows=8, check=False, ends=False, boundaries=None):
    """A runner with the kernels on and its build stubbed: layers 0 and ``layers - 1``
    SGLang's (``ends``: kernel layers too, ``BF16_MONO``), the rest kernel layers
    alternating sliding (even) and full (odd)."""
    modules = [_Layer(i, 2047 if i % 2 == 0 else -1) for i in range(layers)]

    def fake_pack(self, copies):
        return {
            i: SimpleNamespace(full=i % 2 == 1, experts=None, qkvg=None)
            for i in self.kernel_layers
        }

    peers = SimpleNamespace(
        bytes=torch.zeros(1 << 12, dtype=torch.uint8),
        addresses=torch.zeros(1, dtype=torch.int64),
    )
    with (
        mock.patch.object(R, "USE_KERNELS", True),
        mock.patch.object(R, "CHECK", check),
        mock.patch.object(R, "BF16_MONO", ends),
        mock.patch.object(R.MuseTlxRunner, "_pack_layers", fake_pack),
        mock.patch.object(R.MuseTlxRunner, "_scratch_bytes", lambda self: 1024),
        mock.patch("sgl_amd_mono.common.peer.PeerBuffer", return_value=peers),
    ):
        r = R.MuseTlxRunner(
            modules=modules, boundaries=boundaries or [None] * layers, rank=1, npes=8,
            cpu_group=None, device="cpu", kv=R.kv_format("fp8_e4m3", 16),
        )  # fmt: skip
    # bind: one SWA pool and one full pool of 64 slots, fp8 [*, 2, 64]
    caches = {
        i: (torch.zeros(64, 2, 64, dtype=torch.float8_e4m3fn),) * 2
        for i in range(layers)
    }
    pool = SimpleNamespace(
        layers_mapping={i: (0, i % 2 == 0) for i in range(layers)},
        get_kv_buffer=lambda lid: caches[lid],
        full_to_swa_index_mapping=torch.arange(64, dtype=torch.int64) + 100,
    )
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            kv_indices=torch.tensor([[7, 8, 9]], dtype=torch.int32),
            swa_page_table=torch.tensor([[3, 4, 5]], dtype=torch.int32),
        ),
        max_num_pages=40,
    )
    with (
        mock.patch.object(R.MuseTlxRunner, "_build_experts", lambda self: None),
        mock.patch.object(R.MuseTlxRunner, "_compile_bound", lambda self: None),
    ):
        r.bind(backend, pool)
    batch = SimpleNamespace(
        seq_lens=torch.tensor([40]),
        out_cache_loc=torch.arange(rows, dtype=torch.int64) + 10,
        forward_mode=SimpleNamespace(is_target_verify=lambda: rows > 1),
    )
    return r, modules, batch


def _fake_kernel(calls):
    """The launch's effect on its outputs: whole rows (every column) or the rank's owned
    columns of the residual, and the next attention input, marked with the layer."""

    def launch(i, *, rows, chain, whole, tap=None, tap_slot=None, **ops):
        calls.append(dict(ops, i=i, rows=rows, whole=whole, tap=tap, tap_slot=tap_slot, h_val=ops["h"].clone()))  # fmt: skip
        assert ops["h"].data_ptr() != ops["h_out"].data_ptr()
        assert ops["a"].data_ptr() != ops["a_out"].data_ptr()
        assert ops["h"].shape == (rows, R.OWNED) and ops["h"].is_contiguous()
        assert ops["h_out"].shape == (rows, R.HIDDEN if whole else R.OWNED)
        ops["h_out"].fill_(float(i))
        ops["a_out"].fill_(float(i))
        if tap is not None:
            # the kernel's tap: bf16(h'') of every column into the aux slot
            assert not whole and tap.shape == (rows, tap.shape[1], R.HIDDEN)
            tap[:, tap_slot].fill_(float(i))

    return launch


@pytest.mark.parametrize("rows", [1, 8])
def test_the_residual_stays_owned_between_kernel_layers(rows):
    r, modules, batch = _kernel_runner(rows=rows)
    calls = []
    stream = torch.zeros(rows, R.HIDDEN)
    attn = torch.zeros(rows, R.HIDDEN, dtype=torch.bfloat16)
    aux = torch.zeros(rows, 2 * R.HIDDEN, dtype=torch.bfloat16)
    with mock.patch.object(r, "_launch_layer", side_effect=_fake_kernel(calls)):
        for i in range(len(modules)):
            stream_in = stream
            stream, attn = r.launch(
                i=i, rows=rows, q_len=rows, positions=None, forward_batch=batch,
                stream=stream, attn_input=attn, pre_norm_dtype=None,
                aux=aux, aux_slot=1 if i == 2 else -1,
            )  # fmt: skip
            if i in (1, 3):
                # the next layer is a kernel layer: the caller's stream comes back unread
                assert stream is stream_in and r._owned is not None
            if i == 2:
                # a DFlash2 tap: owned columns kept, the launch stores the aux slot itself
                assert stream is stream_in and r._owned is not None
                assert torch.equal(aux[:, R.HIDDEN :], torch.full_like(aux[:, R.HIDDEN :], 2.0))  # fmt: skip
                assert aux[:, : R.HIDDEN].eq(0).all()
        r.end_step()
    assert [c["i"] for c in calls] == [1, 2, 3, 4] and r._owned is None
    assert [c["whole"] for c in calls] == [False, False, False, True]
    assert [c["tap_slot"] for c in calls] == [None, 1, None, None]
    # layer 1 reads its columns of SGLang's layer 0 output (rank 1: 1024 .. 2048)
    assert calls[0]["h_val"].eq(0.0).all()
    # every kernel layer reads the previous one's owned columns in place (the tap included)
    assert calls[1]["h"].data_ptr() == calls[0]["h_out"].data_ptr()
    assert calls[2]["h"].data_ptr() == calls[1]["h_out"].data_ptr()
    assert calls[3]["h"].data_ptr() == calls[2]["h_out"].data_ptr()
    # layer 5 (SGLang's) got layer 4's whole rows and attention input
    assert modules[5].calls == 1 and modules[0].calls == 1


class _FinalNorm:
    """The model's final norm (``MuseSpark1xRMSNorm``) as the last FFN boundary holds it;
    records its inputs."""

    def __init__(self):
        self.seen = []

    def __call__(self, x):
        self.seen.append(x.clone())
        return (x.float() * 2).to(torch.float32)  # the runner rounds the norm's output to bf16


def test_bf16_mono_runs_the_ends_in_the_launch_and_sglangs_final_norm_after_it():
    """SGLANG_AMD_MONO_MUSE_BF16_MONO: layer 0 takes the embedding's whole rows (its owned
    columns) and hands owned columns on; the last layer writes whole rows, and its next
    input is the final norm (the last FFN boundary's) of the stream rounded to bf16, as
    SGLang's boundary computes it; no SGLang layer runs."""
    rows, n = 8, 6
    final = _FinalNorm()
    bounds = [None] * (n - 1) + [SimpleNamespace(_pre_norm=final)]
    r, modules, batch = _kernel_runner(layers=n, rows=rows, ends=True, boundaries=bounds)
    assert r.kernel_layers == frozenset(range(n)) and not r.bf16_layers
    calls = []
    stream = torch.full((rows, R.HIDDEN), 0.3)
    attn = torch.zeros(rows, R.HIDDEN, dtype=torch.bfloat16)
    with mock.patch.object(r, "_launch_layer", side_effect=_fake_kernel(calls)):
        for i in range(n):
            stream_in = stream
            stream, attn = r.launch(
                i=i, rows=rows, q_len=rows, positions=None, forward_batch=batch,
                stream=stream, attn_input=attn, pre_norm_dtype=torch.bfloat16 if i == n - 1 else None,
            )  # fmt: skip
            if i < n - 1:
                assert stream is stream_in and r._owned is not None
        r.end_step()
    assert [c["i"] for c in calls] == list(range(n)) and not any(m.calls for m in modules)
    assert [c["whole"] for c in calls] == [False] * (n - 1) + [True]
    # layer 0 reads its columns of the embedding's rows; layer 1 layer 0's owned columns in place
    assert calls[0]["h_val"].eq(0.3).all()
    assert calls[1]["h"].data_ptr() == calls[0]["h_out"].data_ptr()
    # the last launch wrote whole rows into the caller's stream; the norm read them in bf16
    assert torch.equal(stream, torch.full_like(stream, float(n - 1)))
    assert len(final.seen) == 1 and final.seen[0].dtype == torch.bfloat16
    assert attn.dtype == torch.bfloat16 and torch.equal(attn, torch.full_like(attn, 2.0 * (n - 1)))  # fmt: skip
    # without pre_norm_dtype (not the model's last layer): the launch's own next input
    assert calls[-1]["a_out"].eq(n - 1).all()


def test_the_pack_folds_the_ffn_boundarys_norm():
    """A layer's output norm is its FFN boundary's (SGLang's: the next layer's input norm,
    the final norm after the last layer), else the next layer's input norm; the last layer
    needs the boundary."""
    r, modules, _ = _kernel_runner(layers=4)
    for m in modules:
        m.self_attn.pre_attn_norm = SimpleNamespace(name=f"in{m.i}")
    assert r._next_norm(1).name == "in2"
    final = SimpleNamespace(name="final")
    r.boundaries = [SimpleNamespace(_pre_norm=SimpleNamespace(name=f"b{i}")) for i in range(3)] + [SimpleNamespace(_pre_norm=final)]  # fmt: skip
    assert r._next_norm(1).name == "b1" and r._next_norm(3) is final
    r.boundaries = [None] * 4
    with pytest.raises(RuntimeError, match="final norm"):
        r._next_norm(3)


def test_bf16_mono_off_keeps_the_ends_on_sglang_and_bf16_layers_are_detected():
    """BF16_MONO off: layers 0 and n - 1 on SGLang's layer (FlyDSL's switch); on, the
    BF16-expert ends are the EP launch's (``bf16_layers``)."""
    def bf16_layer(i):
        m = _Layer(i, -1)
        m.mlp = SimpleNamespace(experts=SimpleNamespace(w13_weight=torch.zeros(1, dtype=torch.bfloat16)))  # fmt: skip
        return m

    assert R.bf16_experts(bf16_layer(0)) and not R.bf16_experts(_Layer(1, -1))
    for ends, want in ((False, set()), (True, {0, 5})):
        modules = [bf16_layer(i) if i in (0, 5) else _Layer(i, -1) for i in range(6)]
        with (
            mock.patch.object(R, "USE_KERNELS", False),
            mock.patch.object(R, "BF16_MONO", ends),
        ):
            r = R.MuseTlxRunner(modules=modules, boundaries=[None] * 6, rank=0, npes=8, cpu_group=None, device="cpu")  # fmt: skip
        assert r.kernel_layers == R.kernel_layer_ids(6, ends) and r.bf16_layers == want


def test_check_mode_makes_every_launch_write_whole_rows():
    r, modules, batch = _kernel_runner(check=True)
    calls = []
    stream = torch.zeros(8, R.HIDDEN)
    attn = torch.zeros(8, R.HIDDEN, dtype=torch.bfloat16)
    with mock.patch.object(R, "CHECK", True), mock.patch.object(r, "_launch_layer", side_effect=_fake_kernel(calls)):  # fmt: skip
        for i in range(len(modules)):
            stream, attn = r.launch(
                i=i, rows=8, q_len=8, positions=torch.arange(40, 48), forward_batch=batch,
                stream=stream, attn_input=attn, pre_norm_dtype=None,
            )  # fmt: skip
            if 1 <= i <= 4:
                assert torch.equal(stream, torch.full_like(stream, float(i)))
    assert all(c["whole"] for c in calls) and r._positions_checked


def test_each_layer_reads_its_pools_slots_and_table_and_the_steps_lengths():
    r, modules, batch = _kernel_runner(rows=8)
    calls = []
    stream = torch.zeros(8, R.HIDDEN)
    attn = torch.zeros(8, R.HIDDEN, dtype=torch.bfloat16)
    with mock.patch.object(r, "_launch_layer", side_effect=_fake_kernel(calls)):
        for step in range(2):
            for i in range(len(modules)):
                stream, attn = r.launch(
                    i=i, rows=8, q_len=8, positions=None, forward_batch=batch,
                    stream=stream, attn_input=attn, pre_norm_dtype=None,
                )  # fmt: skip
            r.end_step()
    for c in calls:
        sliding = c["i"] % 2 == 0
        assert c["seq_len"].tolist() == list(range(41, 49))  # verify of 8 after 40 keys
        assert c["slot"].dtype == torch.int32
        assert c["slot"].tolist() == [
            s + (100 if sliding else 0) for s in range(10, 18)
        ]
        assert c["page_table"].tolist() == ([[3, 4, 5]] if sliding else [[7, 8, 9]])
        assert c["table_stride"] == R.TABLE_STRIDE
        assert c["k_cache"].dtype == torch.float8_e4m3fn
    # one step's row lengths and slots are shared by its launches and remade the next step
    first, second = calls[:4], calls[4:]
    assert len({id(c["seq_len"]) for c in first}) == 1
    assert first[0]["seq_len"] is not second[0]["seq_len"]
    assert int(r.step) == 2


def test_a_launch_of_too_many_requests_is_refused():
    """Up to 16 one-token decode requests, or two verifies of 8 rows; never 32 rows."""
    r, _, batch = _kernel_runner(rows=8)
    assert [R.max_requests(q) for q in (1, 8, 16)] == [16, 2, 1]
    with pytest.raises(RuntimeError, match="up to 2 requests"):
        r.launch(
            i=1, rows=16, q_len=4, positions=None, forward_batch=batch,
            stream=torch.zeros(16, R.HIDDEN), attn_input=torch.zeros(16, R.HIDDEN, dtype=torch.bfloat16),
            pre_norm_dtype=None,
        )  # fmt: skip
    with pytest.raises(RuntimeError, match="16 rows"):
        r.launch(
            i=1, rows=32, q_len=1, positions=None, forward_batch=batch,
            stream=torch.zeros(32, R.HIDDEN), attn_input=torch.zeros(32, R.HIDDEN, dtype=torch.bfloat16),
            pre_norm_dtype=None,
        )  # fmt: skip


# ------------------------------------------------------------------ fail-stop test hook
@pytest.mark.parametrize(
    "spec,rank,want",
    [
        ("", 1, None),
        ("1:1:3", 1, (1, 3)),
        ("1:1:3", 0, None),  # another rank's injection
        ("2:1", 2, (1, 0)),  # ``after`` defaults to 0
        ("3:1:", 3, (1, 0)),
    ],
)
def test_the_fault_injection_parses_guards_format(monkeypatch, spec, rank, want):
    monkeypatch.setenv("SGLANG_AMD_MONO_FAULT_INJECT", spec)
    assert R.fault_injection(rank) == want
    try:  # the FlyDSL runners' parse, where FlyDSL imports
        from sgl_amd_mono.common.guard import fault_injection
    except ImportError:
        return
    assert fault_injection(rank) == want


def test_a_fault_site_the_tlx_runner_does_not_have_is_refused(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_MONO_FAULT_INJECT", "1:2:3")
    assert R.fault_injection(0) is None  # not this rank's: nothing to refuse
    with pytest.raises(ValueError, match="one site is 1"):
        R.fault_injection(1)


@pytest.mark.parametrize("spec,skipped", [(None, []), ("1:1:2", [2]), ("0:1:2", []), ("1:1:0", [0])])  # fmt: skip
def test_the_fault_armed_rank_skips_exactly_its_launch_after_after_launches(
    monkeypatch, spec, skipped
):
    """The armed rank (``_kernel_runner``'s rank 1) enqueues no kernel for launch ``after``
    (launches counted from 0 over steps and layers), then launches as before: its next
    launch waits on peers that stopped at that one. Other ranks are not armed."""
    if spec is None:
        monkeypatch.delenv("SGLANG_AMD_MONO_FAULT_INJECT", raising=False)
    else:
        monkeypatch.setenv("SGLANG_AMD_MONO_FAULT_INJECT", spec)
    r, _, batch = _kernel_runner(layers=4, rows=1)
    for w in r.layers.values():
        w.kernel_args = lambda **ops: (ops, None)
    called = []
    stream = torch.zeros(1, R.HIDDEN)
    attn = torch.zeros(1, R.HIDDEN, dtype=torch.bfloat16)
    with mock.patch.object(r, "_call", side_effect=lambda i, **kw: called.append(r.launches - 1)):  # fmt: skip
        for _ in range(3):  # 3 steps of kernel layers 1 and 2: launches 0 .. 5
            for i in (1, 2):
                r.launch(
                    i=i, rows=1, q_len=1, positions=None, forward_batch=batch,
                    stream=stream, attn_input=attn, pre_norm_dtype=None,
                )  # fmt: skip
            r.end_step()
    assert r.launches == 6
    assert called == [n for n in range(6) if n not in skipped]


# (whole rows, tap): whole rows untapped (a tap there is copied), owned columns with or without the kernel's tap
_WT = ((True, False), (False, False), (False, True))


def test_the_build_compiles_both_kinds_whole_and_owned_for_each_width():
    r, _, _ = _kernel_runner(layers=6)
    # decode: 1 to 16 one-token requests (chain 1); DFlash2 verify: one or two requests of 8 rows
    for rows in (1, 2, 4, 8, 16):
        assert r.variants(rows, 1) == {(f, rows, 1, w, t) for f in (False, True) for w, t in _WT}  # fmt: skip
    for rows in (8, 16):
        assert r.variants(rows, 8) == {(f, rows, 8, w, t) for f in (False, True) for w, t in _WT}  # fmt: skip
    assert r.variants(32, 1) == set() and r.variants(1, 8) == set() and r.variants(24, 8) == set()  # fmt: skip
    with mock.patch.object(R, "CHECK", True):
        assert r.variants(1, 1) == {(False, 1, 1, True, False), (True, 1, 1, True, False)}


def test_a_compile_uses_the_served_strides():
    """The build compiles on stand-ins: the int operands Triton specializes on must be
    those of the served launch (the expert slices' strides, the table stride)."""
    r, _, _ = _kernel_runner(layers=6)
    w = pack.LayerWeights(
        rank=1, full=False, **{n: torch.zeros(16) for n in (
            "qkvg", "o", "alpha1", "beta1", "pre_gain", "router", "router_bias", "pool",
            "pre_exp_gain", "pen_gain", "post", "post_gain", "alpha2", "beta2", "in_gain", "cos_sin")},
    )  # fmt: skip
    r.layers = {i: dataclasses_replace(w, full=i % 2 == 1) for i in r.kernel_layers}
    got = []
    with mock.patch.object(r, "_call", side_effect=lambda i, **kw: got.append(kw)):
        r._compile((False, 1, 1, False, False))
    attn_ops, moe_ops = got[0]["ops"]
    assert got[0]["compile_only"] and attn_ops[5] == R.TABLE_STRIDE
    assert attn_ops[6].dtype == torch.float8_e4m3fn
    ints = [x for x in moe_ops if isinstance(x, int)]
    lay = ex.prepared_layout(8)
    want = [lay["w13"][1][0], *lay["s13"][1], lay["w2"][1][0], *lay["s2"][1]]
    assert ints == want


# ------------------------------------------------------------------ no compile while serving
_DNS = {
    "layer",
    "compile_only",
}  # launch_layer's args Triton does not specialize on (or reads)
_LAUNCH_ARGS = (
    "scratch", "step", "layer", "bases", "attn_ops", "moe_ops", "tap", "tap_slot",
    "proj_in", "proj_out", "next_qkvg", "rank", "full", "rows", "chain",
    "whole_rows", "bf16_experts", "compile_only",
)  # fmt: skip


def _spec(x):
    """What Triton's launch key holds of an argument (stricter on ints: the value)."""
    if isinstance(x, torch.Tensor):
        # dtype, 16-byte alignment, AMD buffer ops' storage within 2 GiB
        return ("tensor", x.dtype, x.data_ptr() % 16 == 0, x.untyped_storage().nbytes() < 2**31)  # fmt: skip
    if isinstance(x, (tuple, list)):
        return tuple(_spec(y) for y in x)
    return x


class _FakeKernels:
    """The vendored kernel modules as the runner calls them: ``launch_layer`` records each
    call's Triton key and whether it compiled; ``device_caches`` counts the keys."""

    def __init__(self):
        self.keys = {}  # key -> first call
        self.calls = []
        self.tlx_muse_spark_layer_gfx950 = SimpleNamespace(device_caches={"dev": (self.keys,)})  # fmt: skip

    @staticmethod
    def served_multi_req(full, rows, chain):
        return full and chain == 1 and rows > 1

    def launch_layer(self, *args, multi_req, kv_page, window):
        named = dict(zip(_LAUNCH_ARGS, args), multi_req=multi_req, kv_page=kv_page, window=window)  # fmt: skip
        tap = named["tap"]
        if tap is not None:
            # launch_layer passes Triton tap_col = tap_slot x tap.shape[2] and tap_row = tap.stride(0): ints it
            # specializes on by divisibility by 16 (and on 1), not by value
            col, row = named["tap_slot"] * tap.shape[2], tap.stride(0)
            named["tap_slot"] = ("tap", col % 16 == 0 and col != 1, row % 16 == 0 and row != 1)
        key = tuple(_spec(v) for n, v in named.items() if n not in _DNS)
        self.keys.setdefault(key, named)
        self.calls.append((key, named))


def _layer_weights(i, npes=8):
    w = pack.LayerWeights(
        rank=1, full=i % 2 == 1, **{n: torch.zeros(16) for n in (
            "qkvg", "o", "alpha1", "beta1", "pre_gain", "router", "router_bias", "pool",
            "pre_exp_gain", "pen_gain", "post", "post_gain", "alpha2", "beta2", "in_gain", "cos_sin")},
    )  # fmt: skip
    # the bound slices: the served strides (small storages, as on CPU everything is)
    slices = tuple(
        torch.zeros(64, dtype=torch.uint8).as_strided((1,) * len(stride), stride)
        for _, stride in ex.prepared_layout(npes).values()
    )
    return dataclasses_replace(w, experts=slices)


@pytest.mark.parametrize("rows", [1, 8])
def test_no_served_launch_needs_a_key_the_build_and_bind_did_not_compile(rows):
    """Launch every layer for several steps of varied lengths, slots and tables (and a
    DFlash2 tap) after the build's and the bind's compiles: every launch's key is one
    they compiled (the layer, the code range and the step's tag do not count)."""
    r, modules, batch = _kernel_runner(layers=8, rows=rows)
    r.layers = {i: _layer_weights(i) for i in r.kernel_layers}
    k = _FakeKernels()
    with mock.patch.object(
        R.MuseTlxRunner, "_kernels", staticmethod(lambda: (k, None))
    ):
        r.precompile(rows, rows)
        built = set(k.keys)
        r._compile_bound()
        assert set(k.keys) == built and r._jit_entries == len(built)
        # every layer was compiled at the bind on its own caches
        bound = [c for _, c in k.calls[len(built) :]]
        assert {id(c["attn_ops"][6]) for c in bound} == {id(r.caches[i][0]) for i in r.kernel_layers}  # fmt: skip
        gen = torch.Generator().manual_seed(rows)
        for step in range(4):
            seq = int(torch.randint(1, 30000, (1,), generator=gen))
            batch.seq_lens = torch.tensor([seq])
            batch.out_cache_loc = torch.randint(0, 64, (rows,), generator=gen)
            pages = int(torch.randint(1, 40, (1,), generator=gen))
            r.backend.forward_metadata = SimpleNamespace(
                kv_indices=torch.randint(
                    0, 99, (2, pages), dtype=torch.int32, generator=gen
                ),
                swa_page_table=torch.randint(
                    0, 99, (1, pages + 3), dtype=torch.int32, generator=gen
                ),
            )
            stream = torch.randn(rows, R.HIDDEN)
            attn = torch.randn(rows, R.HIDDEN).to(torch.bfloat16)
            aux = torch.zeros(rows, 2 * R.HIDDEN, dtype=torch.bfloat16)
            for i in range(len(modules)):
                stream, attn = r.launch(
                    i=i, rows=rows, q_len=rows, positions=None, forward_batch=batch,
                    stream=stream, attn_input=attn, pre_norm_dtype=None,
                    aux=aux, aux_slot=0 if i == 3 and step % 2 else -1,
                )  # fmt: skip
            with mock.patch.object(R.logger, "error") as error:
                r.end_step()
            error.assert_not_called()
    served = [c for c in k.calls[len(built) + len(bound) :]]
    assert len(served) == 4 * len(r.kernel_layers)
    assert set(k.keys) == built
    assert {c[1]["layer"] for c in served} == set(r.kernel_layers)


@pytest.mark.parametrize("requests", [2, 4, 8, 16])
def test_decode_requests_share_the_compiled_variants_and_read_their_own_tables(
    requests,
):
    """One-token decode requests (chain 1): every launch's key is one the build compiled
    whatever the step's lengths and table widths (the tables are copied to a fixed row
    stride), and each request's row of the launch's page table is its own."""
    r, modules, batch = _kernel_runner(layers=8, rows=requests)
    batch.forward_mode = SimpleNamespace(is_target_verify=lambda: False)
    r.layers = {i: _layer_weights(i) for i in r.kernel_layers}
    k = _FakeKernels()
    with mock.patch.object(
        R.MuseTlxRunner, "_kernels", staticmethod(lambda: (k, None))
    ):
        r.precompile(requests, 1)
        r._compile_bound()  # several requests: the bind compiles on the tables' stride
        built = set(k.keys)
        n_built = len(k.calls)
        gen = torch.Generator().manual_seed(requests)
        for step in range(3):
            batch.seq_lens = torch.randint(1, 30000, (requests,), generator=gen)
            batch.out_cache_loc = torch.randint(0, 64, (requests,), generator=gen)
            pages = int(torch.randint(1, 40, (1,), generator=gen))
            full = torch.randint(0, 99, (requests + 1, pages), dtype=torch.int32, generator=gen)  # fmt: skip
            swa = torch.randint(
                0, 99, (requests, pages), dtype=torch.int32, generator=gen
            )
            r.backend.forward_metadata = SimpleNamespace(
                kv_indices=full, swa_page_table=swa
            )
            stream = torch.randn(requests, R.HIDDEN)
            attn = torch.randn(requests, R.HIDDEN).to(torch.bfloat16)
            before = len(k.calls)
            for i in range(len(modules)):
                stream, attn = r.launch(
                    i=i, rows=requests, q_len=1, positions=None, forward_batch=batch,
                    stream=stream, attn_input=attn, pre_norm_dtype=None,
                )  # fmt: skip
            for _, c in k.calls[before:]:
                a = c["attn_ops"]
                table, stride, is_swa = a[4], a[5], r.caches[c["layer"]][2]
                src = swa if is_swa else full
                assert c["chain"] == 1 and c["rows"] == requests
                assert stride == r._tables.stride(1) and stride % 16 == 0
                assert torch.equal(table[:, :pages], src[:requests])
                assert a[2].tolist() == batch.seq_lens.tolist()
            with mock.patch.object(R.logger, "error") as error:
                r.end_step()
            error.assert_not_called()
    assert set(k.keys) == built and len(k.calls) > n_built


def test_a_compile_while_serving_is_logged():
    r, _, _ = _kernel_runner(layers=6)
    k = _FakeKernels()
    with mock.patch.object(
        R.MuseTlxRunner, "_kernels", staticmethod(lambda: (k, None))
    ):
        r._jit_entries = r.jit_entries()
        with mock.patch.object(R.logger, "error") as error:
            r.end_step()
            error.assert_not_called()
            k.keys["new"] = None
            r.end_step()
            error.assert_called_once()
            r.end_step()  # once a new key
            error.assert_called_once()


def test_the_kernel_does_not_specialize_on_the_layer_or_the_code_range():
    """``layer`` and the code range vary from launch to launch: Triton must not
    specialize on them (an int equal to 1 or a multiple of 16 is otherwise a new key)."""
    src = pathlib.Path(R.__file__).parent / "kernels" / "muse_spark" / "layer.py"
    tree = ast.parse(src.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "tlx_muse_spark_layer_gfx950")  # fmt: skip
    dec = next(d for d in fn.decorator_list if isinstance(d, ast.Call))
    dns = next(kw.value for kw in dec.keywords if kw.arg == "do_not_specialize")
    assert {e.value for e in dns.elts} >= {"layer", "code_offset", "code_quads"}  # fmt: skip
    params = [a.arg for a in fn.args.args]
    assert params[2] == "layer" and "KV_PAGE" in params


def test_the_kernels_reference_no_function_sglang_replaces():
    """SGLang replaces ``triton.next_power_of_2`` with a plain function at import
    (``sglang/_platform_stubs.py``); a jit or constexpr function that references it then
    fails Triton's cache key ("Unsupported function referenced") at the build."""
    root = pathlib.Path(R.__file__).parent / "kernels"
    hits = [
        f"{p.relative_to(root)}:{n}"
        for p in sorted(root.rglob("*.py"))
        for n, line in enumerate(p.read_text().splitlines(), 1)
        if "triton.next_power_of_2" in line.split("#")[0]
        and not line.lstrip().startswith(('"', "``"))
    ]
    assert not hits, hits


# ------------------------------------------------------------------ check mode's ULP counts
def test_ulp_counts_steps_between_values_in_the_tensors_format():
    from sgl_amd_mono.muse_spark.muse_tlx.check import diff_stats, ulp_diff

    one = torch.tensor([1.0])
    up = torch.nextafter(one, torch.tensor([2.0]))
    assert ulp_diff(up, one, torch.float32).tolist() == [1]
    tiny = torch.tensor([2.0**-133])  # bf16's least subnormal
    assert ulp_diff(tiny, -tiny, torch.bfloat16).tolist() == [2]
    assert ulp_diff(torch.tensor([0.0]), torch.tensor([-0.0]), torch.float32).tolist() == [0]  # fmt: skip
    # e4m3: 1.0 -> 1.125 is one step, 448 -> -448 every finite value between
    f8 = torch.float8_e4m3fn
    assert ulp_diff(torch.tensor([1.125]), one, f8).tolist() == [1]
    assert ulp_diff(torch.tensor([448.0]), torch.tensor([-448.0]), f8).tolist() == [2 * 0x7E]  # fmt: skip
    # NaN is skipped, an unknown dtype counts nothing
    nan = torch.tensor([float("nan"), 1.0])
    assert ulp_diff(nan, torch.tensor([1.0, 1.0]), torch.float32).tolist() == [0]
    assert ulp_diff(one, one, torch.int32) is None
    s = diff_stats(torch.tensor([1.0, 2.0]).to(torch.bfloat16), torch.tensor([1.0, 2.015625]).to(torch.bfloat16), torch.bfloat16)  # fmt: skip
    assert "maxabs 0.01562" in s and "equal 0.5000" in s and "ulp max 1" in s, s


def dataclasses_replace(w, **kw):
    import dataclasses

    return dataclasses.replace(w, **kw)


# ------------------------------------------------------------------ EP8 expert slices
def _bound_runner_with_experts(free_bytes):
    r, modules, _ = _kernel_runner(layers=6)
    r.layers = {i: _layer_weights(i) for i in r.kernel_layers}
    r.layers = {i: dataclasses_replace(w, experts=None) for i, w in r.layers.items()}
    for m in modules:
        m.mlp = SimpleNamespace(
            experts=SimpleNamespace(
                w13_weight=torch.empty(32, 1, 1, dtype=torch.uint8)
            ),
            local_expert_start=r.rank * 32,
        )

    def slices(experts, rank, npes, group, device=None):
        return tuple(
            torch.empty_strided(shape, stride, dtype=torch.uint8, device="meta")
            for shape, stride in ex.prepared_layout(npes).values()
        )

    patches = (
        mock.patch.object(ex, "tp_slices", side_effect=slices),
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(free_bytes, 0)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        mock.patch.object(torch.cuda, "synchronize"),
        mock.patch("torch.distributed.all_reduce"),
    )
    return r, patches


def test_the_expert_build_checks_memory_then_slices_every_kernel_layer():
    need = ex.layer_bytes(8) * (4 + 4)  # 4 kernel layers + one layer's temporaries
    r, patches = _bound_runner_with_experts(need)
    with patches[0] as tp, patches[1], patches[2], patches[3], patches[4], patches[5]:
        r._build_experts()
    assert tp.call_count == 4
    assert all(w.experts is not None for w in r.layers.values())
    r, patches = _bound_runner_with_experts(need - 1)
    with patches[0] as tp, patches[1], patches[2], patches[3], patches[4], patches[5]:
        with pytest.raises(RuntimeError, match="lower --mem-fraction-static"):
            r._build_experts()
    assert tp.call_count == 0


def _runner_with_stored_experts():
    """A kernel runner whose kernel layers carry SGLang's stored MXFP4 experts beside the
    a4w4 copy (``native_dropped`` False); host memory is a fresh zero tensor here."""
    modules = [_Layer(i, 2047 if i % 2 == 0 else -1) for i in range(6)]
    for m in modules:
        m.mlp = SimpleNamespace(
            experts=SimpleNamespace(
                native_dropped=False,
                **{n: torch.nn.Parameter(torch.ones(32, 4, 2, dtype=torch.uint8), requires_grad=False)
                   for n in R.STORED_EXPERTS},
            ),
            local_expert_start=32,
        )  # fmt: skip
    return modules


def _construct(modules, use_kernels):
    peers = SimpleNamespace(bytes=torch.zeros(1 << 12, dtype=torch.uint8), addresses=torch.zeros(1, dtype=torch.int64))  # fmt: skip
    with (
        mock.patch.object(R, "USE_KERNELS", use_kernels),
        mock.patch.object(R, "BF16_MONO", False),
        mock.patch.object(R.MuseTlxRunner, "_pack_layers", lambda self, c: {i: SimpleNamespace(experts=None) for i in self.kernel_layers}),
        mock.patch.object(R.MuseTlxRunner, "_scratch_bytes", lambda self: 1024),
        mock.patch("sgl_amd_mono.common.peer.PeerBuffer", return_value=peers),
        mock.patch.object(R, "_to_host", torch.zeros_like),
    ):  # fmt: skip
        return R.MuseTlxRunner(
            modules=modules, boundaries=[None] * len(modules), rank=1, npes=8,
            cpu_group=None, device="cpu", kv=R.kv_format("fp8_e4m3", 16),
        )  # fmt: skip


def test_the_stored_experts_wait_in_host_memory_for_the_first_bind():
    """Before SGLang sizes the KV cache the kernel layers' stored experts leave the
    device and SGLang's MoE switches to its a4w4 copy (``native_dropped``), as without
    the monokernel; the expert build brings them back a layer at a time, then frees them."""
    modules = _runner_with_stored_experts()
    with mock.patch.object(R, "sglang_reads_stored_experts", return_value=False):
        r = _construct(modules, use_kernels=True)
    for i, m in enumerate(modules):
        e = m.mlp.experts
        moved = all(getattr(e, n).sum() == 0 for n in R.STORED_EXPERTS)
        assert moved == (i in r.kernel_layers) and e.native_dropped == (
            i in r.kernel_layers
        )
    assert r._host_layers == set(r.kernel_layers)
    r.layers = {i: dataclasses_replace(_layer_weights(i), experts=None) for i in r.kernel_layers}  # fmt: skip
    seen = []

    def slices(experts, rank, npes, group, device=None):
        seen.append(device)
        return tuple(
            torch.empty_strided(shape, stride, dtype=torch.uint8, device="meta")
            for shape, stride in ex.prepared_layout(npes).values()
        )

    need = ex.layer_bytes(8) * (4 + 6)  # + temporaries and one layer's stored experts
    with (
        mock.patch.object(ex, "tp_slices", side_effect=slices),
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(need, 0)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        mock.patch.object(torch.cuda, "synchronize"),
        mock.patch("torch.distributed.all_reduce"),
    ):
        r._build_experts()
    assert seen == [r.device] * 4
    for i in r.kernel_layers:
        assert all(
            getattr(modules[i].mlp.experts, n).numel() == 0 for n in R.STORED_EXPERTS
        )


def test_the_stored_experts_stay_when_sglang_reads_them_and_go_without_kernels():
    modules = _runner_with_stored_experts()
    with mock.patch.object(R, "sglang_reads_stored_experts", return_value=True):
        _construct(modules, use_kernels=True)
    assert all(not m.mlp.experts.native_dropped for m in modules)
    assert all(m.mlp.experts.w13_weight.sum() == 32 * 4 * 2 for m in modules)
    with mock.patch.object(R, "sglang_reads_stored_experts", return_value=False):
        r = _construct(modules, use_kernels=False)
    assert not r._host_layers
    for i in r.kernel_layers:
        e = modules[i].mlp.experts
        assert e.native_dropped and all(
            getattr(e, n).numel() == 0 for n in R.STORED_EXPERTS
        )


def _reference_rank_slices(weight, dim, world, *, gate_up):
    """A reference send side of the EP8 gather: an owner's experts cut into each rank's
    part along ``dim`` (w13: the gate and the up rows each cut, then paired)."""
    if gate_up:
        gate, up = weight.chunk(2, dim)
        parts = [torch.cat(pair, dim) for pair in zip(gate.chunk(world, dim), up.chunk(world, dim))]  # fmt: skip
    else:
        parts = weight.chunk(world, dim)
    return torch.stack(parts)


def test_ep8_slices_are_each_ranks_tp8_shard_of_every_expert():
    """Rank r's received slices, in global expert order, are the TP8 shard of each
    expert an EP1 loader gives rank r: w13's gate and up rows of intermediate values
    ``512 r ..`` (here scaled down), w2's K columns of the same values."""
    world, local, inter, k, hidden = 8, 2, 32, 6, 5
    experts = world * local
    w13 = torch.arange(experts * 2 * inter * k, dtype=torch.float64).view(experts, 2 * inter, k)  # fmt: skip
    w2 = torch.arange(experts * hidden * inter, dtype=torch.float64).view(experts, hidden, inter)  # fmt: skip
    owners = [slice(o * local, (o + 1) * local) for o in range(world)]
    for r in range(world):
        # the all-to-all: rank r gets owner d's part r, stacked by d
        got13 = torch.stack([ex.w13_part(w13[owners[d]], r, world) for d in range(world)]).flatten(0, 1)  # fmt: skip
        got2 = torch.stack([ex.w2_part(w2[owners[d]], r, world) for d in range(world)]).flatten(0, 1)  # fmt: skip
        rs = inter // world
        want13 = torch.cat([w13[:, r * rs : (r + 1) * rs], w13[:, inter + r * rs : inter + (r + 1) * rs]], 1)  # fmt: skip
        assert torch.equal(got13, want13)
        assert torch.equal(got2, w2[:, :, r * rs : (r + 1) * rs])
        # the reference send side gives the same parts
        for d in range(world):
            assert torch.equal(ex.w13_part(w13[owners[d]], r, world), _reference_rank_slices(w13[owners[d]], 1, world, gate_up=True)[r])  # fmt: skip
            assert torch.equal(ex.w2_part(w2[owners[d]], r, world), _reference_rank_slices(w2[owners[d]], 2, world, gate_up=False)[r])  # fmt: skip


def test_the_slices_shapes_at_tp8():
    s = ex.slice_shapes(8)
    assert s == {
        "w13": (256, 1024, 2048),
        "s13": (256, 1024, 128),
        "w2": (256, 4096, 256),
        "s2": (256, 4096, 16),
    }
    lay = ex.prepared_layout(8)
    per_layer = sum(shape[0] * stride[0] for shape, stride in lay.values())
    assert per_layer == 256 * (2048 * 1024 + 4096 * 32 + 256 * 4096 + 512 * 128)
    assert per_layer == 855_638_016  # 0.80 GiB; 60 layers 47.8 GiB
    assert ex.layer_bytes(8) == per_layer


def _random_slices(experts, gen):
    s = ex.slice_shapes(8)
    return tuple(
        torch.randint(0, 256, (experts, *s[n][1:]), dtype=torch.uint8, generator=gen)
        for n in ("w13", "s13", "w2", "s2")
    )


def test_prepare_gives_the_compiled_layout():
    gen = torch.Generator().manual_seed(0)
    got = ex.prepare(*_random_slices(2, gen))
    for t, (shape, stride) in zip(got, ex.prepared_layout(8).values()):
        assert tuple(t.shape) == (2, *shape[1:]) and t.stride()[1:] == stride[1:]


def test_the_gdot_shuffle_is_a_permutation_of_each_128_tile():
    gen = torch.Generator().manual_seed(1)
    w = torch.randint(
        0, 256, (1, 256, 256), dtype=torch.uint8, generator=gen
    )  # [E, N, K_pk]
    out = ex.shuffle_gdot(w)
    assert out.shape == (1, 256, 256)
    # tile (kt, nt) holds exactly the bytes of W[kt-th 128 K, nt-th 128 N]
    W = w.transpose(1, 2)  # [E, K_pk, N]
    flat = out.reshape(-1)
    for kt in range(2):
        for nt in range(2):
            tile = flat[(kt * 2 + nt) * 128 * 128 : (kt * 2 + nt + 1) * 128 * 128]
            src = W[0, kt * 128 : (kt + 1) * 128, nt * 128 : (nt + 1) * 128].reshape(-1)
            assert torch.equal(tile.sort().values, src.sort().values)


def _tokenspeed_preprocess():
    """TokenSpeed's own preprocessing (tokenspeed-kernel-amd, with a tokenspeed_triton
    alias on the path), or skip."""
    try:
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import weight_preprocess as wp
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
            swizzle_cdna4_mxfp4_scale,
        )
    except Exception as e:  # noqa: BLE001 - an optional reference
        pytest.skip(f"tokenspeed-kernel-amd not importable: {e!r}")
    return wp, swizzle_cdna4_mxfp4_scale


def test_prepare_matches_tokenspeeds_gluon_preprocessing_bit_for_bit():
    """``prepare`` against TokenSpeed's chain for an EP8 server's slices
    (``prepare_experts``: concatenated w13, interleave, K-pack, swizzle, gdot128
    preshuffle), at the per-rank TP8 shapes with 3 experts."""
    wp, swizzle = _tokenspeed_preprocess()
    gen = torch.Generator().manual_seed(2)
    w13, s13, w2, s2 = _random_slices(3, gen)
    want = (
        wp.shuffle_weight_for_gluon_dot_layout(wp._make_k_packed_mxfp4_weight(wp._interleave_gate_up_rows(w13, -2))),
        swizzle(wp._interleave_gate_up_rows(s13, -2)),
        wp.shuffle_weight_for_gluon_dot_layout(wp._make_k_packed_mxfp4_weight(w2)),
        swizzle(s2),
    )  # fmt: skip
    got = ex.prepare(w13, s13, w2, s2)
    for name, g, w in zip(("w13", "s13", "w2", "s2"), got, want):
        assert g.shape == w.shape and g.stride() == w.stride(), name
        assert torch.equal(g, w), name


# ------------------------------------------------------------------ dense packing
def _norm(n, value):
    return SimpleNamespace(_effective_weight_cache=torch.full((n,), value, dtype=torch.bfloat16))  # fmt: skip


def _gate(seed):
    g = torch.Generator().manual_seed(seed)
    return SimpleNamespace(
        _alpha=torch.rand(R.HIDDEN, generator=g),
        _beta=torch.rand(R.HIDDEN, generator=g),
    )


def test_pack_layer_takes_the_ranks_rows_and_columns():
    g = torch.Generator().manual_seed(3)

    def w(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    rot = SimpleNamespace(cos_sin_cache=torch.randn(64, 64, generator=g))
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(
            attn=SimpleNamespace(sliding_window_size=2047),
            rotary_emb=rot,
            qkv_proj=SimpleNamespace(weight=w(2304, R.HIDDEN)),
            o_proj=SimpleNamespace(weight=w(R.HIDDEN, 1024)),
        ),
        mlp=SimpleNamespace(
            router=SimpleNamespace(weight=torch.randn(R.HIDDEN, 256, generator=g)),
            expert_bias=torch.randn(256, generator=g),
            pre_expert_proj=SimpleNamespace(weight=w(4096, R.HIDDEN)),
            post_expert_proj=SimpleNamespace(weight=w(R.HIDDEN, 4096)),
            pre_expert_norm=_norm(4096, 1.5),
            post_expert_norm=_norm(4096, 2.5),
        ),
        pre_feedforward_layernorm=_norm(R.HIDDEN, 3.0),
        post_feedforward_layernorm=_norm(R.HIDDEN, 4.0),
        post_attention_residual_gate=_gate(4),
        post_feedforward_residual_gate=_gate(5),
    )
    nxt = _norm(R.HIDDEN, 5.0)  # the FFN boundary's norm: the next layer's input norm
    rank = 5
    own, pool_own = slice(5120, 6144), slice(2560, 3072)
    p = pack.pack_layer(layer, nxt, 7, rank, None, {})
    assert not p.full and p.cos_sin.data_ptr() == rot.cos_sin_cache.data_ptr()
    assert torch.equal(p.qkvg, bf16_tiles(layer.self_attn.qkv_proj.weight))
    assert torch.equal(p.o, bf16_tiles(layer.self_attn.o_proj.weight))
    assert torch.equal(p.pool, bf16_tiles(layer.mlp.pre_expert_proj.weight[pool_own]))
    assert torch.equal(p.post, bf16_tiles(layer.mlp.post_expert_proj.weight[own]))
    assert torch.equal(p.router, layer.mlp.router.weight[own].t()) and p.router.is_contiguous()  # fmt: skip
    a1 = layer.post_attention_residual_gate._alpha
    assert (
        p.alpha1.data_ptr() == a1[own].data_ptr()
    )  # a view: SGLang's precomputed gate
    assert torch.equal(p.beta2, layer.post_feedforward_residual_gate._beta)
    assert p.pre_gain.shape == (1024,) and p.pre_gain.eq(3.0).all() and p.pre_gain.dtype == torch.float32  # fmt: skip
    assert p.pen_gain.shape == (512,) and p.pen_gain.eq(2.5).all()
    assert p.pre_exp_gain.eq(1.5).all() and p.post_gain.eq(4.0).all() and p.in_gain.eq(5.0).all()  # fmt: skip
    # a full layer (NoPE) takes the table it is given
    layer.self_attn.attn.sliding_window_size, layer.self_attn.rotary_emb = -1, None
    assert pack.pack_layer(layer, nxt, 8, rank, rot.cos_sin_cache, {}).full


def test_the_bf16_tiles_are_made_at_the_build_and_the_bind_does_not_count_them():
    """BF16_MONO on: the BF16 EP layers' tile copies are made in the constructor (before
    SGLang sizes the KV cache, against the static fraction, ``_build_bf16_tiles``), so the
    first bind's memory check and build cover the MXFP4 layers' slices alone."""
    modules = [_Layer(i, 2047 if i % 2 == 0 else -1) for i in range(6)]
    for i, m in enumerate(modules):
        w13 = (
            torch.zeros(1, dtype=torch.bfloat16)
            if i in (0, 5)
            else torch.empty(32, 1, 1, dtype=torch.uint8)
        )
        m.mlp = SimpleNamespace(experts=SimpleNamespace(w13_weight=w13), local_expert_start=32)  # fmt: skip
    peers = SimpleNamespace(bytes=torch.zeros(1 << 12, dtype=torch.uint8), addresses=torch.zeros(1, dtype=torch.int64))  # fmt: skip
    tiles = (torch.zeros(1),) * 4
    with (
        mock.patch.object(R, "USE_KERNELS", True),
        mock.patch.object(R, "BF16_MONO", True),
        mock.patch.object(R.MuseTlxRunner, "_pack_layers", lambda self, c: {i: dataclasses_replace(_layer_weights(i), experts=None) for i in self.kernel_layers}),
        mock.patch.object(R.MuseTlxRunner, "_scratch_bytes", lambda self: 1024),
        mock.patch("sgl_amd_mono.common.peer.PeerBuffer", return_value=peers),
        mock.patch.object(R, "bf16_expert_tiles", return_value=tiles) as made,
    ):  # fmt: skip
        r = R.MuseTlxRunner(
            modules=modules, boundaries=[None] * 6, rank=1, npes=8,
            cpu_group=None, device="cpu", kv=R.kv_format("fp8_e4m3", 16),
        )  # fmt: skip
    assert r.bf16_layers == {0, 5} and made.call_count == 2
    assert all(r.layers[i].experts is tiles for i in (0, 5))
    assert all(r.layers[i].experts is None for i in (1, 2, 3, 4))

    def slices(experts, rank, npes, group, device=None):
        return tuple(
            torch.empty_strided(shape, stride, dtype=torch.uint8, device="meta")
            for shape, stride in ex.prepared_layout(npes).values()
        )

    need = ex.layer_bytes(8) * (
        4 + 4
    )  # the 4 MXFP4 layers + one layer's temporaries, no tiles
    with (
        mock.patch.object(ex, "tp_slices", side_effect=slices) as tp,
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(need, 0)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        mock.patch.object(torch.cuda, "synchronize"),
        mock.patch("torch.distributed.all_reduce"),
        mock.patch.object(R, "bf16_expert_tiles") as again,
    ):
        r._build_experts()
    assert tp.call_count == 4 and again.call_count == 0
    assert all(r.layers[i].experts is tiles for i in (0, 5))
