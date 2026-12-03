"""Kimi-K3.1 with --enable-amd-monokernel on MI35x, TP8, with DFLASH.

The server runs one request a step, so every verify step is one request's and
takes Kimi-K3's launches. The startup line is checked first, because without it
every other test could pass on the normal path alone. Then the tokens of covered
steps are scored again by the normal prefill path (KL consistency), and a short
GSM8K run looks for gross failures.

The kernel checks (``test/kernels``) cover the launches' own outputs; this file
covers what only a server shows: that the routing is live and that the tokens
are right.
"""

import os
import re
import tempfile
import unittest
from pathlib import Path

import torch
from kimi_k31_server import ARGS, ENV, MODEL
from sglang.test.few_shot_gsm8k import run_eval as run_eval_few_shot_gsm8k
from sglang.test.kl_test_utils import (
    test_input_output_logprobs_match_helper as assert_logprobs_match,
)
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

# The checkpoint is ~1.56 TB; loading it from the node's disk takes a while.
LAUNCH_TIMEOUT = 3600
# Provisional, for gross failures only: Kimi-K3 scores 0.975 to 0.990 on its
# recipe. Set it from the first runs of this one.
GSM8K_BOUND = 0.93
# Decode against prefill on short prompts, mean KL (Kimi-K3's bound).
KL_BOUND = 0.03
# The startup line that says the routing is live: one request a step.
RUNS = re.compile(
    r"monokernel kimi_k31_hip on gfx950 runs target_verify steps of batch size "
    r"\[1\] x \d+ tokens"
)


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


@unittest.skipIf(_gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
class TestMonokernelKimiK31(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = tuple(
            tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")
        )
        cls.process = popen_launch_server(
            MODEL,
            DEFAULT_URL_FOR_TEST,
            timeout=LAUNCH_TIMEOUT,
            other_args=ARGS + ["--enable-amd-monokernel", "--watchdog-timeout", "600"],
            env={**os.environ, **ENV},
            return_stdout_stderr=cls.logs,
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)
        for log in getattr(cls, "logs", ()):
            log.close()

    def test_the_tested_batches_run_the_monokernels(self):
        # Routing is fixed at startup; without this the tests below could pass
        # on the normal path alone.
        log = "".join(Path(f.name).read_text() for f in self.logs)
        self.assertRegex(log, RUNS)

    def test_covered_steps_match_prefill(self):
        # The layer launch folds the residual add in, so a wrong seam is a
        # silent numerical error: only scoring the same tokens the other way
        # finds it.
        assert_logprobs_match(
            DEFAULT_URL_FOR_TEST,
            {MODEL: {"kl_div": KL_BOUND}},
            MODEL,
            max_new_tokens=32,
            trust_remote_code=True,
        )

    def test_gsm8k(self):
        # The client sends two at a time to keep the queue full; the server
        # serialises them, so every verify step is covered.
        metrics = run_eval_few_shot_gsm8k(
            type(
                "Args",
                (),
                {
                    "num_shots": 5,
                    "data_path": None,
                    "num_questions": 200,
                    "max_new_tokens": 512,
                    "parallel": 2,
                    "host": "127.0.0.1",
                    "port": int(DEFAULT_URL_FOR_TEST.split(":")[-1]),
                },
            )()
        )
        self.assertGreater(metrics["accuracy"], GSM8K_BOUND, metrics)


if __name__ == "__main__":
    unittest.main()
