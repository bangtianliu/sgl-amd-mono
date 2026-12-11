"""Peer buffer setup and retirement, checked on CPU.

Freeing it is what the fix removes: pages a kernel had used uncached, once freed and
reused by ordinary allocations, gave later kernels stale cache lines. The test builds a
buffer without HIP and checks that closing it frees nothing.
"""

from unittest import mock

import pytest
import torch

from sgl_amd_mono.common import peer


class _NoHip:
    """A HIP runtime that fails on any call."""

    def __getattr__(self, name):
        raise AssertionError(f"close() called {name}")


def _buffer(local: int, opened: list[int]) -> peer.PeerBuffer:
    buf = object.__new__(peer.PeerBuffer)
    buf.rank, buf.local, buf._opened, buf.bytes = 0, local, opened, object()
    return buf


@pytest.fixture
def retired(monkeypatch):
    monkeypatch.setattr(peer, "_RETIRED", [], raising=False)
    monkeypatch.setattr(peer, "hip_runtime", lambda: _NoHip())
    return peer._RETIRED


def test_close_keeps_the_buffer_and_its_peer_mappings(retired):
    buf = _buffer(0x1000, [0x2000, 0x3000])
    buf.close()
    assert retired == [(0x1000, [0x2000, 0x3000])]
    assert (buf.local, buf._opened, buf.bytes) == (0, [], None)


def test_close_is_idempotent(retired):
    buf = _buffer(0x1000, [])
    buf.close()
    buf.close()
    assert retired == [(0x1000, [])]


@pytest.mark.parametrize("rank", [0, 1])
def test_handle_failure_is_reported_before_opening_peers(monkeypatch, retired, rank):
    address = (rank + 1) * 0x1000
    monkeypatch.setattr(peer, "_alloc_uncached", lambda nbytes: address)
    monkeypatch.setattr(torch, "as_tensor", lambda *args, **kwargs: object())
    handle = mock.Mock(return_value=b"handle")
    if rank == 1:
        handle.side_effect = RuntimeError("cannot export handle")
    monkeypatch.setattr(peer, "_handle", handle)
    open_handle = mock.Mock()
    monkeypatch.setattr(peer, "_open", open_handle)
    results = [
        (4096, b"handle", None),
        (4096, None, "RuntimeError: cannot export handle"),
    ]

    def gather(offers, local, *, group):
        assert local == results[rank]
        offers[:] = results

    monkeypatch.setattr(peer.dist, "all_gather_object", gather)
    with pytest.raises(
        peer.PeerMemoryError, match="rank 1: RuntimeError: cannot export handle"
    ):
        peer.PeerBuffer(4096, object(), rank, 2, torch.device("cpu"))

    open_handle.assert_not_called()
    assert retired == [(address, [])]
