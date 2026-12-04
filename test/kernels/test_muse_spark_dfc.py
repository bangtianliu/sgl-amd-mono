# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fused DFlash2 context projection ``draft_fc.build_dfc``."""

import pytest
import torch

from sgl_amd_mono.common import guard
from sgl_amd_mono.muse_spark.gfx950 import draft_fc as DFC
from sgl_amd_mono.muse_spark.gfx950.layout import scratch_bytes


def _epoch(dev, deadline_s: float = 10.0) -> torch.Tensor:
    ep = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=dev)
    ticks = guard.deadline_ticks(deadline_s)
    lo = ticks & 0xFFFFFFFF
    ep[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    ep[guard.GUARD_DEADLINE + 1] = ticks >> 32
    return ep


@pytest.mark.parametrize(
    "bucket,rows_list",
    [(8, [1, 5, 8]), (16, [9, 16]), (32, [24, 32])],
)
def test_dfc_single_rank_matches_reference(bucket, rows_list):
    """Fused GEMM + peer slot + RMSNorm + epoch advance matches reference across
    consecutive calls and non-bucket-aligned row counts."""
    dev = torch.device("cuda")
    torch.manual_seed(10 + bucket)
    kern = DFC.build_dfc(DFC.DFCBuild(tokens=bucket, npes=1))
    scratch = torch.zeros(
        scratch_bytes(DFC.dfc_scratch_layout(1)), dtype=torch.uint8, device=dev
    )
    sym = torch.zeros(
        DFC.dfc_sym_bytes() + guard.FLAG_BYTES, dtype=torch.uint8, device=dev
    )
    peers = torch.tensor([sym.data_ptr()], dtype=torch.int64, device=dev)
    epoch = _epoch(dev)
    w = torch.randn(DFC.H, DFC.K, dtype=torch.bfloat16, device=dev) * 0.02
    wn = torch.randn(DFC.H, dtype=torch.bfloat16, device=dev) + 1.0
    stream = torch.cuda.current_stream()

    for step_idx, rows in enumerate(rows_list):
        x = torch.randn(rows, DFC.K, dtype=torch.bfloat16, device=dev) * 0.1
        out = torch.empty(rows, DFC.H, dtype=torch.bfloat16, device=dev)
        kern(
            x.data_ptr(),
            w.data_ptr(),
            wn.data_ptr(),
            out.data_ptr(),
            scratch.data_ptr(),
            sym.data_ptr(),
            peers.data_ptr(),
            rows,
            0,
            epoch.data_ptr(),
            stream=stream,
        )
        torch.cuda.synchronize()
        assert (epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1] == 0).all()
        assert int(epoch[0].item()) == step_idx + 1
        ref_part = torch.nn.functional.linear(x, w).to(torch.float32)
        rstd = torch.rsqrt((ref_part * ref_part).mean(dim=-1, keepdim=True) + DFC.EPS)
        ref = (ref_part * rstd * wn.float()).to(torch.bfloat16)
        cos = (
            torch.nn.functional.cosine_similarity(out.float(), ref.float(), dim=-1)
            .min()
            .item()
        )
        assert cos > 0.9999, f"bucket={bucket} rows={rows}: min_cos={cos}"
