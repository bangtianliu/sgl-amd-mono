# SPDX-License-Identifier: Apache-2.0
"""The Muse Spark TLX decode layer launch against SGLang's ops, at TP8 (RFC #43949).

Each check runs under torchrun (``muse_spark_tlx/check_*.py``), on synthetic weights in
SGLang's layouts packed and sliced by ``MuseTlxRunner``, FP8 e4m3 KV in 16-key pages:

* ``check_layer``: per width (one-token decode requests), a
  sliding and a full layer's launch against a torch transcription of SGLang's ops; each
  request of a multi-request launch against itself launched alone; the FP8 K / V rows
  against SGLang's write of the launch's BF16 rows.
* ``check_graph``: the served chain of a step captured in a CUDA graph at each width,
  replayed interleaved across the widths, bit for bit the eager step.

The PR run (``MONO_CI_QUICK_KERNELS=1``) samples the widths 1, 8 and 16;
the nightly sweeps 1, 2, 4, 8 and 16."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch

try:
    from sglang.test.test_utils import CustomTestCase
except ImportError:  # the checks themselves import no SGLang
    CustomTestCase = unittest.TestCase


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


CHECKS = Path(__file__).with_name("muse_spark_tlx")
QUICK = os.environ.get("MONO_CI_QUICK_KERNELS", "0") == "1"
WIDTHS = "1,8,16" if QUICK else "1,2,4,8,16"


@unittest.skipIf(_gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
@unittest.skipUnless(_tlx(), "needs a Triton with TLX")
class TestMuseSparkTlxLayer(CustomTestCase):
    def _check(self, module: str, *args: str) -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node=8",
            "--master-port=29618",
            str(CHECKS / f"{module}.py"),
            *args,
        ]
        result = subprocess.run(cmd, timeout=3600)
        self.assertEqual(result.returncode, 0, f"{module} {' '.join(args)} at TP8")

    def test_layer_launch_against_sglang(self):
        self._check(
            "check_layer", "--widths", WIDTHS, "--bf16-rows", "16", "--verify", "0"
        )

    def test_graph_replay_across_widths(self):
        self._check("check_graph", "--widths", WIDTHS, "--verify", "0")


if __name__ == "__main__":
    unittest.main()
