# SPDX-License-Identifier: Apache-2.0
"""One rank's worker for ``test_muse_spark_tlx_fault.py``: served Muse Spark TLX steps
(sliding layer 1, then full layer 2, one decode row) in a loop, every wait under a short
deadline.

With ``SGLANG_AMD_MONO_FAULT_INJECT=rank:1:after``, that rank's runner skips its launch
after ``after`` launches (``runner.fault_skip``): its peers wait for its pairs at that
launch's tag, which never come, and stop at the deadline; the faulted rank's own next
launch waits for theirs and stops too. Each completed step appends a line to this rank's
progress file.

The deadline is compiled into the polls (``set_deadline`` before the build), and Triton's
cache does not key it: run under a ``TRITON_CACHE_DIR`` of its own.
"""

import argparse
import os
import time
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
from common import FULL, MAX_PAGES, SLIDING, Case, Model, inputs, place

from sgl_amd_mono.muse_spark.muse_tlx import runner as R


def _no_core():
    """Keep this rank's deliberate GPU trap from dumping a core, whatever the host's
    ``core_pattern``; refuse to run where that fails."""
    import ctypes

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE = 4
        raise SystemExit(
            f"prctl(PR_SET_DUMPABLE, 0) failed: errno {ctypes.get_errno()}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, required=True)
    ap.add_argument("--init-file", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--progress-dir", required=True)
    args = ap.parse_args()
    _no_core()
    rank = args.rank
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    # a file init method: a port picked in advance can be taken before rank 0 listens on it
    dist.init_process_group("nccl", init_method=f"file://{args.init_file}", rank=rank, world_size=args.world_size)  # fmt: skip
    cpu = dist.new_group(backend="gloo")
    model = Model(rank, dev)
    runner = model.runner(cpu)
    runner.set_deadline(args.deadline)  # before the build: the polls compile it in
    for full in (False, True):
        key = (full, 1, 1, True, False)
        runner._compile(key)
        runner._compiled.add(key)
    torch.cuda.synchronize()
    dist.barrier(group=cpu)
    runner.bind(
        SimpleNamespace(forward_metadata=None, max_num_pages=MAX_PAGES), model.pool()
    )
    torch.cuda.synchronize()
    # every rank is built and bound: the first launch's waits are a steady state's
    dist.barrier(group=cpu)
    case = place(Case("decode1", [5000], 1), 5, dev)
    runner.backend.forward_metadata = case.meta()
    batch = case.batch()
    h, a = inputs(case, 6, dev)
    path = os.path.join(args.progress_dir, f"rank{rank}.log")
    with open(path, "a", buffering=1) as progress, mock.patch.object(R, "whole_rows", lambda *x: True):  # fmt: skip
        for step in range(args.steps):
            s, x = h.clone(), a.clone()
            for i in (SLIDING, FULL):
                s, x = runner.launch(
                    i=i, rows=1, q_len=1, positions=None, forward_batch=batch,
                    stream=s, attn_input=x, pre_norm_dtype=None,
                )  # fmt: skip
            runner.end_step()
            torch.cuda.synchronize()
            progress.write(
                f"{step} {time.time()}\n"
            )  # wall clock: the harness times the stop
    dist.barrier(group=cpu)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
