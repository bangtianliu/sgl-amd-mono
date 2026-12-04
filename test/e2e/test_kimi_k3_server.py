"""Kimi-K3 with --enable-amd-monokernel on MI35x, TP8, across the switch point.

The runtime serves one width here: a DSpark verify step of 8 rows at one
request in flight. The server runs one request a step, so every decode step is
that width and the launches cover all of them. That is deliberate. A second
running request makes a 16-row step, which is wider than MAX_ROWS, and those
steps take the standard path -- enough of them to average away a fault the
launches have. The startup line is checked first, because without it every
other test could pass on the normal path alone. Then a short GSM8K run for
gross failures, and the tokens of covered steps scored again by the normal
prefill path (KL consistency). A fault on one rank stops the launches before any
token of the failed step is sent.

The kernel checks (``test/kernels/kimi_k3``) cover the launch's own outputs;
this file covers what only a server shows: that the routing is live, that the
tokens are right, and that a failed wait is fail-stop.
"""

import unittest

import _base as std
from kimi_k3_server import ARGS, ENV, MODEL
from sglang.test.test_utils import CustomTestCase

# the server: kimi_k3_server's
RECIPE = std.Recipe(MODEL, ENV, ARGS)
# Both paths score 0.975 to 0.990 on this recipe, over three samples each, so
# the bound is for gross failures and not for a regression of a question or
# two. It does bite: a conv hand-off that was wrong for every covered layer
# scored 0.870 to 0.915 here, while the same fault at --max-running-requests 2
# scored 0.980 and passed.
GSM8K_BOUND = 0.95

WAIVED = {
    "CheckMode": "kimi_k3.check scores K1 under SGLANG_AMD_MONO_CHECK, but no "
    "serving test runs it yet",
}


@unittest.skipIf(std.gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
class TestMonokernelKimiK3(std.Routes, std.MatchesPrefill, std.Serving, CustomTestCase):
    recipe = RECIPE
    launch_args = ("--watchdog-timeout", "600")
    # The runtime serves whole requests only, so DSpark's 8 tokens a request
    # leave batch size 1.
    routes = (std.Route("target_verify", [1], tokens=8),)
    # decode against prefill on short prompts, mean KL
    kl_bound = 0.03
    kl_new_tokens = 32

    def test_gsm8k_across_the_switch(self):
        # The server runs one request a step, so every decode step is covered
        # and nothing the launches get wrong is averaged with the standard
        # path. The client still sends two at a time, which keeps the queue
        # full; the server serialises them.
        metrics = std.gsm8k(
            MODEL, style="few_shot", shots=5, parallel=2, max_tokens=512
        )
        self.assertGreater(metrics["score"], GSM8K_BOUND, metrics)


@unittest.skipIf(std.gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
class TestMonokernelKimiK3Fault(std.Fault, CustomTestCase):
    recipe = RECIPE
    # Past startup, which is 10 steps here, rank 1 stalls at its first wait. At
    # the deadline, half the watchdog, it stops. Its peers then stop on its
    # flag. The count is steps, not launches: this model bumps its epoch once a
    # forward, where DeepSeek-V4.1 advances it once a launch.
    fault = std.FaultInject("1:1:10", watchdog_s=20)


if __name__ == "__main__":
    unittest.main()
