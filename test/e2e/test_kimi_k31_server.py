"""Kimi-K3.1 with --enable-amd-monokernel on MI35x, TP8, with DFLASH.

The server runs one request a step, so every verify step is one request's and
takes Kimi-K3's launches. The startup line is checked first, because without it
every other test could pass on the normal path alone. Then the tokens of covered
steps are scored again by the normal prefill path (KL consistency), and a short
GSM8K run looks for gross failures. A fault on one rank stops the launches before
any token of the failed step is sent.

The kernel checks (``test/kernels``) cover the launches' own outputs; this file
covers what only a server shows: that the routing is live, that the tokens are
right, and that a failed wait is fail-stop.
"""

import unittest

import _base as std
from kimi_k31_server import ARGS, ENV, MODEL
from sglang.test.test_utils import CustomTestCase

# The checkpoint is ~1.56 TB; loading it from the node's disk takes a while.
RECIPE = std.Recipe(MODEL, ENV, ARGS, launch_timeout=3600)
# Provisional, for gross failures only: Kimi-K3 scores 0.975 to 0.990 on its
# recipe. Set it from the first runs of this one.
GSM8K_BOUND = 0.93

WAIVED = {
    "CheckMode": "kimi_k3.check scores K1 under SGLANG_AMD_MONO_CHECK, but no "
    "serving test runs it yet",
}


@unittest.skipIf(std.gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
class TestMonokernelKimiK31(
    std.Routes, std.MatchesPrefill, std.Serving, CustomTestCase
):
    recipe = RECIPE
    launch_args = ("--watchdog-timeout", "600")
    # one request a step
    routes = (std.Route("target_verify", [1], tokens=None, spec="kimi_k31_hip"),)
    # decode against prefill on short prompts, mean KL (Kimi-K3's bound)
    kl_bound = 0.03
    kl_new_tokens = 32

    def test_gsm8k(self):
        # The client sends two at a time to keep the queue full; the server
        # serialises them, so every verify step is covered.
        metrics = std.gsm8k(
            MODEL, style="few_shot", shots=5, parallel=2, max_tokens=512
        )
        self.assertGreater(metrics["score"], GSM8K_BOUND, metrics)


@unittest.skipIf(std.gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
class TestMonokernelKimiK31Fault(std.Fault, CustomTestCase):
    recipe = RECIPE
    # Rank 1 stalls at its first wait of a verify step once 100 have run: past
    # startup, and the request's 1024 tokens take 171 steps or more (6 a step at
    # most). The epoch counts steps here, not launches (see test_kimi_k3_server).
    # At the deadline, half the watchdog, it stops, and its peers stop on its flag.
    fault = std.FaultInject("1:1:100", watchdog_s=120, kernel=r"k3_mono_")


if __name__ == "__main__":
    unittest.main()
