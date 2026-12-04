# SPDX-License-Identifier: Apache-2.0
"""Verify gfx950 K3 bf16_exp (layers 0 and 61 in-place bf16 experts) on one GPU
against PyTorch bf16 expert reference across widths S in {1, 4, 8, 16}, last={False, True},
zero-local-expert edge case, and two back-to-back steps."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx950 GPU",
)

LOCAL_START = 64
LAYER = 0


def _epoch(device, deadline_s=20.0):
    from sgl_amd_mono.common import guard

    e = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
    ticks = guard.deadline_ticks(deadline_s)
    lo = ticks & 0xFFFFFFFF
    e[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    e[guard.GUARD_DEADLINE + 1] = ticks >> 32
    return e


def _bf(t):
    return t.to(torch.bfloat16).float()


def _ref_bf16(xin, ids, scores, local_start, w13, w2, w, stream, last):
    from sgl_amd_mono.muse_spark.gfx950.config import (
        INTER,
        LOCAL_EXPERTS,
        POST_EPS,
        RMS_EPS,
        TOP_K,
    )

    S = xin.shape[0]
    out = torch.zeros(S, w2.shape[1], device=xin.device, dtype=torch.float32)
    xf = xin.float()
    for t in range(S):
        for s in range(TOP_K):
            e = int(ids[t, s]) - local_start
            if not 0 <= e < LOCAL_EXPERTS:
                continue
            gu = xf[t] @ w13[e].float().T
            gate, up = gu[:INTER], gu[INTER:]
            mid = _bf(gate * torch.sigmoid(gate) * up)
            y = _bf(mid @ w2[e].float().T)
            v = _bf(y * w["pen_w"].float())
            sc = float(scores[t, s]) / torch.sqrt(v.pow(2).mean() + POST_EPS)
            out[t] += sc * v
    part = _bf(out)
    branch = _bf(part @ w["w_unpool"].float().T)
    post_input = _bf(branch * w["pfw"].float())
    nb = _bf(
        post_input * torch.rsqrt(post_input.pow(2).mean(-1, keepdim=True) + POST_EPS)
    )
    new = w["alpha"] * stream + w["beta"] * nb
    pre = _bf(new) if last else new
    attn_in = (
        pre
        * torch.rsqrt(pre.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        * w["npw"].float()
    ).to(torch.bfloat16)
    return new, attn_in


@pytest.mark.parametrize(
    "rows,last,zero_local",
    [
        (1, False, False),
        (1, True, True),
        (4, False, False),
        (8, False, False),
        (8, True, True),
        (16, False, False),
        (16, True, False),
    ],
)
def test_k3_bf16_exp(rows, last, zero_local):
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.muse_spark.gfx950.build_k3 import K3Build, build_k3
    from sgl_amd_mono.muse_spark.gfx950.config import (
        HIDDEN,
        INTER,
        MOE_HIDDEN,
        TOP_K,
    )
    from sgl_amd_mono.muse_spark.gfx950.layout import scratch_bytes
    from sgl_amd_mono.muse_spark.gfx950.stages import ffn

    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(
        1000 + rows * 17 + int(last) + int(zero_local) * 3
    )
    E = 8  # prefix of LOCAL_EXPERTS; picks >= E are out of rank
    w13 = (
        (torch.randn(E, 2 * INTER, MOE_HIDDEN, device=dev, generator=gen) * 0.02)
        .to(torch.bfloat16)
        .contiguous()
    )
    w2 = (
        (torch.randn(E, MOE_HIDDEN, INTER, device=dev, generator=gen) * 0.02)
        .to(torch.bfloat16)
        .contiguous()
    )
    w = {
        "pen_w": (1.0 + 0.1 * torch.randn(MOE_HIDDEN, device=dev, generator=gen))
        .to(torch.bfloat16)
        .contiguous(),
        "w_unpool": (0.02 * torch.randn(HIDDEN, MOE_HIDDEN, device=dev, generator=gen))
        .to(torch.bfloat16)
        .contiguous(),
        "pfw": (1.0 + 0.1 * torch.randn(HIDDEN, device=dev, generator=gen))
        .to(torch.bfloat16)
        .contiguous(),
        "alpha": (
            0.8
            + 0.2 * torch.rand(HIDDEN, device=dev, generator=gen, dtype=torch.float32)
        ).contiguous(),
        "beta": (
            0.2
            + 0.2 * torch.rand(HIDDEN, device=dev, generator=gen, dtype=torch.float32)
        ).contiguous(),
        "npw": (1.0 + 0.1 * torch.randn(HIDDEN, device=dev, generator=gen))
        .to(torch.bfloat16)
        .contiguous(),
    }

    scratch = torch.zeros(
        scratch_bytes(ffn.k3_scratch_layout()), dtype=torch.uint8, device=dev
    )
    sym = torch.zeros(
        scratch_bytes(ffn.k3_sym_layout(1)) + guard.FLAG_BYTES,
        dtype=torch.uint8,
        device=dev,
    )
    peers = torch.tensor([sym.data_ptr()], dtype=torch.int64, device=dev)
    epoch = _epoch(dev)

    launch = build_k3(K3Build(tokens=rows, npes=1, last=last, bf16_exp=True))
    for step in range(2):
        xin = (
            (torch.randn(rows, MOE_HIDDEN, device=dev, generator=gen) * 0.5)
            .to(torch.bfloat16)
            .contiguous()
        )
        scores = (
            torch.rand(rows, TOP_K, device=dev, generator=gen, dtype=torch.float32)
            + 0.1
        )
        ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=dev)
        if zero_local:
            ids.fill_(0)
        else:
            for t in range(rows):
                perm = torch.randperm(E - 1, device=dev, generator=gen) + 1
                ids[t, 0] = LOCAL_START + 0
                ids[t, 1] = LOCAL_START + int(perm[0])
                ids[t, 2] = LOCAL_START + int(perm[1])
                for s in range(3, TOP_K):
                    ids[t, s] = s

        stream_in = torch.randn(
            rows, HIDDEN, device=dev, generator=gen, dtype=torch.float32
        ).contiguous()
        stream_got = stream_in.clone()
        attn_out = torch.empty(rows, HIDDEN, device=dev, dtype=torch.bfloat16)

        launch(
            xin.data_ptr(),
            ids.data_ptr(),
            scores.data_ptr(),
            LOCAL_START,
            w13.data_ptr(),
            0,
            w2.data_ptr(),
            0,
            w["pen_w"].data_ptr(),
            stream_got.data_ptr(),
            w["pfw"].data_ptr(),
            w["alpha"].data_ptr(),
            w["beta"].data_ptr(),
            w["npw"].data_ptr(),
            w["w_unpool"].data_ptr(),
            attn_out.data_ptr(),
            scratch.data_ptr(),
            sym.data_ptr(),
            peers.data_ptr(),
            0,
            epoch.data_ptr(),
            LAYER,
            int(last),
            stream=torch.cuda.current_stream(),
        )
        torch.cuda.synchronize()
        epoch[0].add_(1)

        errs = epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1].tolist()
        assert all(e == 0 for e in errs), f"guard error at step {step}: {errs}"
        ref_stream, ref_attn = _ref_bf16(
            xin, ids, scores, LOCAL_START, w13, w2, w, stream_in, last
        )
        cos_s = torch.nn.functional.cosine_similarity(
            stream_got.flatten(), ref_stream.flatten(), dim=0
        ).item()
        cos_a = torch.nn.functional.cosine_similarity(
            attn_out.float().flatten(), ref_attn.float().flatten(), dim=0
        ).item()
        max_s = (stream_got - ref_stream).abs().max().item()
        max_a = (attn_out.float() - ref_attn.float()).abs().max().item()
        assert cos_s > 0.9999 and cos_a > 0.9995, (
            f"step={step} rows={rows} last={last} zero={zero_local}: "
            f"cos_s={cos_s:.6f} max_s={max_s:.4f} cos_a={cos_a:.6f} max_a={max_a:.4f}"
        )
