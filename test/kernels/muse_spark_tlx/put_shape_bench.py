# SPDX-License-Identifier: Apache-2.0
"""[RO3] The put shapes of ex2's ``rz`` partials, at TP8 (``torchrun --nproc-per-node 8``). Information only.

Each of ``--ctas`` producer CTAs (8 waves) holds one ex2 tile, ``[16 rows, 32 word pairs]`` (4 KiB), and puts it as
zero-sentinel ``dwordx2`` stores (``mailbox._zs_put2_pinned``, system scope) ``--iters`` times:

* ``col``: RO3 off (TR1b) - the tile in L_EP2 (lane = row), the whole tile to one peer (the column owner, ``cta % 8``);
* ``lanes``: L_EP2, each lane to its row's owner (``Peers.translate_lanes``; the old RO shape);
* ``masked``: L_EP2, 8 stores, each masked to the lanes whose row owner is that peer;
* ``ro3``: re-laid out to L_RO3 (rows 2 w, 2 w + 1 in wave w), each lane to its row's owner (the RO3 cut).

Row owner: ``row // 2`` at ``--rows 16``, ``min(row, 7)`` at ``--rows 8``. Prints, per shape, the launch time (all
ranks putting at once) for one put round and for ``--iters`` rounds, median over ``--reps`` launches.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.muse_spark.muse_tlx.kernels.glayouts import pin
from sgl_amd_mono.muse_spark.muse_tlx.kernels.mailbox import _zs_put2_pinned, load_peers
from sgl_amd_mono.muse_spark.muse_tlx.kernels.muse_spark.moe_experts import L_EP2, L_RO3, _sl, ar, cvt

_M, _PAIRS, _WORLD = 16, 32, 8
M, PAIRS, WORLD = tl.constexpr(_M), tl.constexpr(_PAIRS), tl.constexpr(_WORLD)
SHAPES = ("col", "lanes", "masked", "ro3")


@triton.jit
def _owner(row, R16: tl.constexpr):
    if R16:
        return row // 2
    else:
        return tl.minimum(row, WORLD - 1)


@triton.jit
def _put_kernel(buf, bases, ITERS, RANK: tl.constexpr, SHAPE: tl.constexpr, R16: tl.constexpr,
                NCTA: tl.constexpr):
    cta = tl.program_id(0)
    peers = load_peers(bases, RANK, cta * 0, WORLD)
    words = buf.to(tl.pointer_type(tl.int32), bitcast=True)
    for it in range(ITERS):
        mm = ar(M, _sl(1, L_EP2))[:, None]
        p = ar(PAIRS, _sl(0, L_EP2))[None, :]
        lo = pin(mm * 4096 + p * 2 + it + 1, L_EP2)
        hi = pin(mm * 4096 + p * 2 + it + 2, L_EP2)
        # [row][source rank][cta][pair]: a word pair of its own per (source, cta, row, pair) on every peer.
        at = pin(((mm * WORLD + RANK) * NCTA + cta) * (2 * PAIRS) + 2 * p, L_EP2)
        # Rows past the launch's (rows 8 .. 15 at 8 rows) have no pick: masked, as ex2's.
        live = pin(tl.broadcast_to((mm < 8) | R16, [M, PAIRS]), L_EP2)
        if SHAPE == 0:
            ptrs = peers.translate(words + at, cta % WORLD).to(tl.pointer_type(tl.int64), bitcast=True)
            _zs_put2_pinned(ptrs, lo, hi, live, L_EP2)
        elif SHAPE == 1:
            own = pin(tl.broadcast_to(_owner(mm, R16), [M, PAIRS]), L_EP2)
            ptrs = peers.translate_lanes(words + at, own).to(tl.pointer_type(tl.int64), bitcast=True)
            _zs_put2_pinned(ptrs, lo, hi, live, L_EP2)
        elif SHAPE == 2:
            own = pin(tl.broadcast_to(_owner(mm, R16), [M, PAIRS]), L_EP2)
            for q in tl.static_range(WORLD):
                ptrs = peers.translate(words + at, q).to(tl.pointer_type(tl.int64), bitcast=True)
                _zs_put2_pinned(ptrs, lo, hi, pin((own == q) & live, L_EP2), L_EP2)
        else:
            lo2 = cvt(lo, L_RO3)
            hi2 = cvt(hi, L_RO3)
            m2 = ar(M, _sl(1, L_RO3))[:, None]
            p2 = ar(PAIRS, _sl(0, L_RO3))[None, :]
            at2 = pin(((m2 * WORLD + RANK) * NCTA + cta) * (2 * PAIRS) + 2 * p2, L_RO3)
            own = pin(tl.broadcast_to(_owner(m2, R16), [M, PAIRS]), L_RO3)
            ptrs = peers.translate_lanes(words + at2, own).to(tl.pointer_type(tl.int64), bitcast=True)
            _zs_put2_pinned(ptrs, lo2, hi2, pin(tl.broadcast_to((m2 < 8) | R16, [M, PAIRS]), L_RO3), L_RO3)


class _Gfx950:
    """A stand-in Triton driver for gfx950 (``--compile-only``: no device)."""

    def __init__(self):
        from triton.backends.compiler import GPUTarget
        self.target = GPUTarget("hip", "gfx950", 64)

    def get_current_device(self):
        return 0

    def get_current_stream(self, device=None):
        return 0

    def get_current_target(self):
        return self.target

    def get_active_torch_device(self):
        return torch.device("cpu")

    def __getattr__(self, name):
        raise AttributeError(f"stand-in driver: {name}")


def compile_only():
    """Compile every shape at both row counts on the CPU; print instruction counts and spills."""
    import re
    triton.runtime.driver.set_active(_Gfx950())
    buf = torch.zeros(16, dtype=torch.uint8)
    bases = torch.zeros(_WORLD, dtype=torch.int64)
    for rows in (16, 8):
        for s, name in enumerate(SHAPES):
            k = _put_kernel.warmup(buf, bases, 1, RANK=0, SHAPE=s, R16=rows == 16, NCTA=64, num_warps=8, grid=(64, ))
            asm = k.asm["amdgcn"]
            n = len([ln for ln in asm.splitlines() if re.match(r"^\t[a-z_]", ln)])
            meta = {m: (re.findall(r"\." + m + r":\s*(\d+)", asm) or ["?"])[0]
                    for m in ("vgpr_count", "vgpr_spill_count", "private_segment_fixed_size")}
            stores = asm.count("global_store_dwordx2")
            print(f"PSBC rows={rows} {name:7s} insns {n:5d} dwordx2 stores {stores:3d} {meta}")


def main():
    if "--compile-only" in sys.argv:
        compile_only()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctas", type=int, default=64)
    ap.add_argument("--iters", type=int, default=64)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--rows", type=int, default=16, choices=(8, 16))
    args = ap.parse_args()
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.new_group(backend="gloo")
    nbytes = _M * _WORLD * args.ctas * 2 * _PAIRS * 4
    pb = PeerBuffer(nbytes, group, rank, _WORLD, dev)
    buf = pb.bytes
    res = {}
    for s, name in enumerate(SHAPES):
        for iters in (1, args.iters):
            times = []
            for r in range(args.reps + 3):
                dist.barrier()
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                _put_kernel[(args.ctas, )](buf, pb.addresses, iters, RANK=rank, SHAPE=s, R16=args.rows == 16,
                                           NCTA=args.ctas, num_warps=8)
                b.record()
                torch.cuda.synchronize()
                if r >= 3:
                    times.append(a.elapsed_time(b) * 1e3)
            t = torch.tensor(times, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)  # the slowest rank of each launch
            res[(name, iters)] = t.median().item()
    dist.barrier()
    if rank == 0:
        print(f"put_shape_bench rows={args.rows} ctas={args.ctas} iters={args.iters} reps={args.reps} "
              f"(us, launch time, max over ranks, median over reps)")
        for name in SHAPES:
            one, many = res[(name, 1)], res[(name, args.iters)]
            print(f"PSB {name:7s} 1 round {one:8.2f}   {args.iters} rounds {many:9.2f}   "
                  f"per round {(many - one) / (args.iters - 1):7.3f}")
    pb.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
