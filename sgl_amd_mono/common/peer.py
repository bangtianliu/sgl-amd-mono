"""Symmetric peer memory for in-kernel TP collectives, through this process's HIP runtime.

``create_shared_buffer`` supports only CUDA. Construction is collective, and all
ranks refuse together.

Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License,
Copyright (C) 2026, Advanced Micro Devices, Inc.): atom/mono/runtime/peer_memory.py.
"""

from __future__ import annotations

import ctypes
import functools

import torch
import torch.distributed as dist

_IPC_HANDLE_BYTES = 64
_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1
_DEVICE_MALLOC_UNCACHED = 0x3
# a peer maps an IPC handle in 2 MiB granules, so a partial last granule faults there
_GRANULE = 2 << 20
# closed buffers and their peer mappings, kept until the process exits: on MI355X, pages
# a kernel had used uncached, once freed and reused by ordinary allocations, gave later
# kernels stale cache lines (64-byte runs of zeros or older values)
_RETIRED: list = []


class PeerMemoryError(RuntimeError):
    """The peer handshake failed on this or another rank."""


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * _IPC_HANDLE_BYTES)]


@functools.cache
def hip_runtime():
    """The HIP runtime this process loaded (torch's), not a second copy."""
    path = None
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64" in line:
                path = line.split()[-1]
                break
    lib = ctypes.CDLL(path or "libamdhip64.so", mode=ctypes.RTLD_GLOBAL)
    sig = {
        "hipExtMallocWithFlags": [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ],
        "hipMemset": [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t],
        "hipFree": [ctypes.c_void_p],
        "hipIpcGetMemHandle": [ctypes.POINTER(_IpcHandle), ctypes.c_void_p],
        "hipIpcOpenMemHandle": [
            ctypes.POINTER(ctypes.c_void_p),
            _IpcHandle,
            ctypes.c_uint,
        ],
        "hipIpcCloseMemHandle": [ctypes.c_void_p],
        "hipGetErrorString": [ctypes.c_int],
    }
    for name, args in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = ctypes.c_char_p if name == "hipGetErrorString" else ctypes.c_int
    return lib


def _check(err: int, what: str) -> None:
    if err:
        msg = hip_runtime().hipGetErrorString(err)
        raise RuntimeError(f"{what}: {msg.decode() if msg else err}")


def _alloc_uncached(nbytes: int) -> int:
    size = -(-nbytes // _GRANULE) * _GRANULE
    ptr = ctypes.c_void_p()
    _check(
        hip_runtime().hipExtMallocWithFlags(
            ctypes.byref(ptr), size, _DEVICE_MALLOC_UNCACHED
        ),
        "hipExtMallocWithFlags",
    )
    try:
        _check(hip_runtime().hipMemset(ptr, 0, size), "hipMemset")
    except RuntimeError:
        hip_runtime().hipFree(ptr)
        raise
    return int(ptr.value)


def _handle(ptr: int) -> bytes:
    h = _IpcHandle()
    _check(
        hip_runtime().hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(ptr)),
        "hipIpcGetMemHandle",
    )
    return bytes(ctypes.string_at(ctypes.byref(h), _IPC_HANDLE_BYTES))


def _open(handle: bytes) -> int:
    h = _IpcHandle()
    ctypes.memmove(ctypes.byref(h), handle, _IPC_HANDLE_BYTES)
    out = ctypes.c_void_p()
    _check(
        hip_runtime().hipIpcOpenMemHandle(
            ctypes.byref(out), h, _IPC_MEM_LAZY_ENABLE_PEER_ACCESS
        ),
        "hipIpcOpenMemHandle",
    )
    return int(out.value)


class _DeviceBytes:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


class PeerBuffer:
    """One uncached buffer a rank and every peer's address (``addresses``, int64
    on the device). ``group`` is a CPU (gloo) group of the ``npes`` ranks."""

    def __init__(self, nbytes: int, group, rank: int, npes: int, device: torch.device):
        self.rank = rank
        self.local = 0
        self._opened: list[int] = []
        try:
            self._initialize(nbytes, group, npes, device)
        except Exception:
            self.close()
            raise

    def _initialize(self, nbytes: int, group, npes: int, device: torch.device) -> None:
        handle, failure = None, None
        try:
            self.local = _alloc_uncached(nbytes)
            # A view, not an owner of the memory under it.
            self.bytes = torch.as_tensor(
                _DeviceBytes(self.local, nbytes), device=device
            )
            if npes == 1:
                self.addresses = torch.tensor(
                    [self.local], dtype=torch.int64, device=device
                )
                return
            handle = _handle(self.local)
        except Exception as err:
            if npes == 1:
                raise
            failure = err

        # An allocation or handle error must reach the same exchange as valid offers.
        error = None if failure is None else f"{type(failure).__name__}: {failure}"
        offers: list = [None] * npes
        dist.all_gather_object(offers, (nbytes, handle, error), group=group)
        bad = [
            f"rank {peer}: {error}"
            for peer, (_, _, error) in enumerate(offers)
            if error
        ]
        if bad:
            raise PeerMemoryError(
                "peer memory preparation failed on " + "; ".join(bad)
            ) from failure

        addresses, failure = [], None
        try:
            for peer, (size, handle, _) in enumerate(offers):
                if size != nbytes:
                    raise RuntimeError(
                        f"rank {peer} offers {size} bytes, this rank {nbytes}: "
                        "the ranks build their buffers in different orders"
                    )
                if peer == self.rank:
                    addresses.append(self.local)
                else:
                    base = _open(handle)
                    self._opened.append(base)
                    addresses.append(base)
            self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)
        except Exception as err:  # Every rank must still reach the agreement.
            failure = err
        ok = torch.tensor([int(failure is None)], dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if not ok.item():
            raise PeerMemoryError(
                f"peer memory handshake failed on {'this' if failure else 'another'} rank"
            ) from failure

    def close(self) -> None:
        """Drop the buffer, keeping its memory and peer mappings in ``_RETIRED``
        (idempotent)."""
        if self.local:
            _RETIRED.append((self.local, self._opened))
            self.bytes, self.local, self._opened = None, 0, []
