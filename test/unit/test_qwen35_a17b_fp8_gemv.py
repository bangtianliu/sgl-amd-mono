"""Qwen3.5 block-FP8 split-K GEMV on CPU: the check that decides whether steps of
17 to 32 rows take the 32-row tile, and the two 16-row launches they take where
that tile is wrong. The kernel launch is replaced by the same product in torch."""

import pytest
import torch

from sgl_amd_mono.qwen35_a17b.fp8.gfx950 import gemv
from sgl_amd_mono.qwen35_a17b.fp8.gfx950.layout import BLOCK
from sgl_amd_mono.qwen35_a17b.fp8.gfx950.shapes import TP4

FP8 = torch.float8_e4m3fn


def _product(q, q_scale, weight, scale):
    m, k = q.shape
    n, g = weight.shape[0], k // BLOCK
    x = q.float().view(m, g, BLOCK) * q_scale[:, :, None]
    w = gemv.preshuffle_rows(weight).view(n // BLOCK, BLOCK, g, BLOCK)
    w = w * scale[:, None, :, None]
    return x.reshape(m, k) @ w.reshape(n, k).t()


def _launch(damage=None):
    """``_launch_wg`` in torch. ``damage`` edits the fp32 product in place."""
    calls = []

    def launch(q, q_scale, weight, scale, m, dtype, stages, out=None):
        calls.append(m)
        assert q.shape[0] == m and stages == 2
        product = _product(q, q_scale, weight, scale)
        if damage is not None:
            damage(product, q, q_scale, weight, scale)
        if out is None:
            return product.to(dtype)
        out.copy_(product)
        return out

    launch.calls = calls
    return launch


def _drop_a_group(product, q, q_scale, weight, scale):
    """Rows past the 16th lose one 128-wide group of K."""
    q = q.clone()
    q.view(torch.uint8)[16:, :BLOCK] = 0
    product[16:] = _product(q, q_scale, weight, scale)[16:]


def _one_element(product, *_):
    product[20, 7] *= 1.03


def test_preshuffle_rows_inverts_the_16_16_preshuffle():
    """The check's reference un-shuffles the weight; a wrong inverse refuses a correct tile."""
    n, k = 64, 128
    w = (torch.randn(n, k) * 100).clamp(-448, 448).to(FP8)
    # aiter's shuffle_weight(w, (16, 16)), spelled out
    shuffled = w.view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).reshape(n, k)
    assert torch.equal(gemv.preshuffle_rows(shuffled), w.float())


def test_wide_tile_check_accepts_the_product(monkeypatch):
    """An fp32 product must pass: a tolerance that refuses it turns the wide tile off everywhere."""
    monkeypatch.setattr(gemv, "_launch_wg", _launch())
    assert gemv._wide_matches(TP4.hidden, 2, device="cpu")


@pytest.mark.parametrize("damage", [_drop_a_group, _one_element])
def test_wide_tile_check_refuses_wrong_rows(monkeypatch, damage):
    monkeypatch.setattr(gemv, "_launch_wg", _launch(damage))
    assert not gemv._wide_matches(TP4.hidden, 2, device="cpu")


@pytest.mark.parametrize(
    "rows,wide", [(16, False), (17, False), (32, False), (32, True)]
)
def test_steps_past_16_rows_take_two_16_row_launches_where_the_wide_tile_is_wrong(
    monkeypatch, rows, wide
):
    k, n = TP4.o_k, 256
    gen = torch.Generator().manual_seed(rows)
    q = (torch.randn(rows, k, generator=gen) * 100).clamp(-448, 448).to(FP8)
    weight = (torch.randn(n, k, generator=gen) * 100).clamp(-448, 448).to(FP8)
    weight.is_shuffled = True
    q_scale = (torch.rand(k // BLOCK, rows, generator=gen) + 0.5).t()
    scale = torch.rand(n // BLOCK, k // BLOCK, generator=gen) + 0.5
    launch = _launch()
    monkeypatch.setattr(gemv, "_launch_wg", launch)
    monkeypatch.setattr(gemv, "_wg_stages", 2)
    monkeypatch.setattr(gemv, "_wg_wide", {k: wide})
    x = torch.empty(rows, k, dtype=torch.bfloat16)
    got = gemv.block_fp8_gemv_wg(x, (q, q_scale), weight, scale)
    want = _product(q, q_scale, weight, scale).to(torch.bfloat16)
    assert got.dtype == torch.bfloat16 and torch.equal(got, want)
    split = rows > gemv.WG_ROWS and not wide
    assert launch.calls == ([16, rows - 16] if split else [rows])
