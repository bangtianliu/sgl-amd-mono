# SPDX-License-Identifier: Apache-2.0
"""A stall on one rank stops every rank's Muse Spark TLX launch (RFC #43949 section 8).

``SGLANG_AMD_MONO_FAULT_INJECT=1:1:after`` makes rank 1's runner skip its launch after
``after`` launches (host side, ``runner.fault_skip``; the kernels are unchanged): the
other ranks wait for its pairs, which never come, and stop at the polls' deadline; rank 1's
next launch waits for theirs and stops too. Every rank must exit nonzero within the
deadline (plus slack) of the first, without finishing its steps; none may hang. The
harness spawns and waits for each rank itself (``muse_spark_tlx/check_fault.py``): a
torchrun-style launcher tears the group down when a rank dies, which would hide whether
each rank stopped on its own."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch

try:
    from sglang.test.test_utils import CustomTestCase
except ImportError:  # the checks themselves import no SGLang
    CustomTestCase = unittest.TestCase

CHECKS = Path(__file__).with_name("muse_spark_tlx")
TP = 8  # the launch is built for TP8 only
STEPS = (
    6  # a clean run's steps (two launches each); more than the latest injected `after`
)
DEADLINE_S = 4.0  # every wait's deadline, compiled into the polls
# host slack over one deadline for a rank to see its wait time out, trap and exit
STOP_MARGIN_S = 15.0
HANG_S = 900  # the hang limit: the build and bind come first


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


def _tlx() -> bool:
    try:
        import triton.language.extra.tlx  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipIf(_gfx950_gpus() < TP, "needs 8 gfx950 GPUs")
@unittest.skipUnless(_tlx(), "needs a Triton with TLX")
class TestMuseSparkTlxFailStop(CustomTestCase):
    def _spawn(self, fault):
        """One worker a rank, each waited for on its own: per-rank stop time (wall clock;
        absent for a rank killed at the hang limit), return code and completed steps'
        times."""
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        env = {
            **os.environ,
            # the deadline is compiled in and Triton's cache does not key it
            "TRITON_CACHE_DIR": str(work / "triton"),
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
        }
        env.pop("SGLANG_AMD_MONO_FAULT_INJECT", None)
        if fault:
            env["SGLANG_AMD_MONO_FAULT_INJECT"] = fault  # rank:site:after
        procs = {
            r: subprocess.Popen(
                [
                    sys.executable,
                    str(CHECKS / "check_fault.py"),
                    "--rank",
                    str(r),
                    "--world-size",
                    str(TP),
                    "--init-file",
                    str(work / "init"),
                    "--steps",
                    str(STEPS),
                    "--deadline",
                    str(DEADLINE_S),
                    "--progress-dir",
                    str(work),
                ],
                env=env,
                cwd=CHECKS,
            )  # fmt: skip
            for r in range(TP)
        }
        t0 = time.time()
        stop = {}
        while len(stop) < TP and time.time() - t0 < HANG_S:
            for r, p in procs.items():
                if r not in stop and p.poll() is not None:
                    stop[r] = time.time()
            time.sleep(0.1)
        for r, p in procs.items():
            if r not in stop:
                p.kill()
                p.wait()
        done = {}
        for r in range(TP):
            f = work / f"rank{r}.log"
            done[r] = [float(line.split()[1]) for line in open(f)] if f.exists() else []
        return stop, {r: procs[r].returncode for r in range(TP)}, done

    def test_clean_run_finishes_every_rank(self):
        stop, rc, done = self._spawn(None)
        self.assertEqual(set(stop), set(range(TP)), "a rank hung on the clean run")
        for r in range(TP):
            self.assertEqual(rc[r], 0, f"rank {r} clean exit {rc[r]}")
            self.assertEqual(len(done[r]), STEPS, f"rank {r} ran {len(done[r])} steps")

    def test_a_stalled_rank_stops_every_rank(self):
        # rank 1 skips a full layer's launch (after 3: step 1's second) or a sliding
        # layer's (after 6: step 3's first)
        for after in (3, 6):
            with self.subTest(after=after):
                stop, rc, done = self._spawn(f"1:1:{after}")
                hung = sorted(set(range(TP)) - set(stop))
                self.assertFalse(hung, f"after {after}: ranks {hung} hung")
                # rank 1's last step before the stall: from it, every rank's next wait
                # times out within one deadline
                stalled = done[1][-1]
                for r in range(TP):
                    self.assertNotEqual(rc[r], 0, f"after {after}: rank {r} exited 0")
                    self.assertGreaterEqual(len(done[r]), after // 2, f"after {after}: rank {r} ran {len(done[r])} steps")  # fmt: skip
                    self.assertLess(len(done[r]), STEPS, f"after {after}: rank {r} finished its steps")  # fmt: skip
                    self.assertLessEqual(
                        stop[r] - stalled, DEADLINE_S + STOP_MARGIN_S,
                        f"after {after}: rank {r} stopped {stop[r] - stalled:.1f} s after rank 1's last step",
                    )  # fmt: skip
                print(f"after {after}: steps {[len(done[r]) for r in range(TP)]}, rc {[rc[r] for r in range(TP)]}, stopped {[round(stop[r] - stalled, 1) for r in range(TP)]} s after rank 1's last step", flush=True)  # fmt: skip


if __name__ == "__main__":
    unittest.main()
