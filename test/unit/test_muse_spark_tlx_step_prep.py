"""``step_prep`` (F1a) against the torch ops it replaces (``row_lengths``, ``write_slots``,
``MuseTlxRunner._step_tables`` and the first launch's owned-column slice), bit for bit,
on CPU under Triton's interpreter."""

import os

import pytest
import torch

import triton_interpreter

CASES = [
    # rows, q_len, verify, swa, requests' table widths (full, swa), loc dtype, map dtype
    (8, 8, True, True, None, "int64", "int64"),
    (16, 8, True, True, (37, 21), "int64", "int64"),
    (16, 8, True, True, (2048, 129), "int64", "int32"),
    (1, 1, False, True, None, "int64", "int64"),
    (2, 1, False, True, (5, 5), "int32", "int64"),
    (4, 1, False, False, (9, 3), "int64", None),
    (8, 1, False, True, (1, 1), "int64", "int64"),
    (16, 16, True, True, None, "int64", "int64"),
]


def _check(case):
    import torch

    from sgl_amd_mono.muse_spark.muse_tlx import runner as R
    from sgl_amd_mono.muse_spark.muse_tlx.step_prep import step_prep

    rows, q_len, verify, swa, widths, loc_dt, map_dt = case
    g = torch.Generator().manual_seed(rows * 131 + q_len)
    n = rows // q_len
    seq_lens = torch.randint(1, 40000, (n + 3,), generator=g, dtype=torch.int64)
    loc = torch.randint(-1, 1 << 20, (rows + 5,), generator=g, dtype=getattr(torch, loc_dt))
    swa_map = torch.randint(0, 1 << 22, ((1 << 20) + 1,), generator=g, dtype=getattr(torch, map_dt)) if swa else None
    hidden, owned, rank = 8192, 1024, 5
    stream = torch.randn(rows, hidden, generator=g, dtype=torch.float32)
    h = torch.empty(rows, owned, dtype=torch.float32)

    want_lens = R.row_lengths(seq_lens, rows, q_len, verify)
    want_full = R.write_slots(loc, rows, None)
    want_swa = R.write_slots(loc, rows, swa_map)
    want_h = stream[:, rank * owned : (rank + 1) * owned]
    kw = {}
    want_tables = None
    if widths is not None and n > 1:
        pages = 4096
        src_f = torch.randint(0, 1 << 30, (n + 2, widths[0] + 7), generator=g, dtype=torch.int32)[:n, : widths[0]]
        src_s = torch.randint(0, 1 << 30, (n + 1, widths[1] + 3), generator=g, dtype=torch.int32)[:n, : widths[1]]
        dst = torch.full((2, n + 1, pages), -7, dtype=torch.int32)
        want_tables = dst.clone()
        want_tables[0, :n, : widths[0]].copy_(src_f)
        want_tables[1, :n, : widths[1]].copy_(src_s)
        kw = dict(src_full=src_f, src_swa=src_s, dst_tables=dst)
    lens, sf, ss = step_prep(
        seq_lens=seq_lens, out_cache_loc=loc, swa_map=swa_map, rows=rows, q_len=q_len, verify=verify,
        stream=stream, h_dst=h, own0=rank * owned, **kw,
    )  # fmt: skip
    ok = dict(
        lens=torch.equal(lens, want_lens),
        slot_full=torch.equal(sf, want_full),
        slot_swa=(ss is None and swa_map is None) or torch.equal(ss, want_swa),
        h=torch.equal(h, want_h),
        tables=want_tables is None or torch.equal(kw["dst_tables"], want_tables),
        dtypes=lens.dtype == sf.dtype == torch.int32,
    )
    return ok


def _interpreted_all():
    return [_check(c) for c in CASES]


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="runs the interpreter itself")
def test_step_prep_matches_torch_ops():
    for case, ok in zip(CASES, triton_interpreter.run(__file__, "_interpreted_all")):
        assert all(ok.values()), (case, ok)
