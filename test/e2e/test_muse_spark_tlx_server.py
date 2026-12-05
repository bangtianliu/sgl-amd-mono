"""Muse Spark with the TLX monokernel (``SGLANG_AMD_MONO_MUSE_IMPL=tlx``) and
--enable-amd-monokernel on gfx950, TP8, plain decode: the startup line that says
decode steps of 1 to 16 requests run the TLX launches; the tokens of covered steps
scored again by the normal prefill path (KL consistency) at 1, 3, 8, 9 and 16 rows
(graphs 1, 4, 8 and 16, pad rows at 3 and 9); and a short GSM8K run with more
requests than the largest width, so the batch steps past 16 rows (the model's own
forward) and back as it fills and drains.

The checkpoint is not staged on the CI nodes: run this by hand on 8 gfx950 GPUs
with ``MUSE_SPARK_MODEL_PATH`` set.
"""

import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import requests
import torch
from muse_spark_tlx_server import ARGS, ENV, MODEL
from sglang.test.kl_test_utils import (
    test_input_output_logprobs_match_helper as assert_logprobs_match,
)
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

# The checkpoint is ~470 GB, and the build compiles every launch variant at startup.
LAUNCH_TIMEOUT = 3600
# The normal path scores 0.980 at 1, 8 and 16 requests (Meta's stack, the same
# sampling), the monokernel 0.985 to 1.000 (0.985 here at 20); 0.95 is three
# standard errors (200 questions) under the normal path, for gross failures.
GSM8K_BOUND = 0.95
# Decode vs prefill mean KL at 1/3/8/9/16 rows (MI355X, fbtriton): normal path
# 0.012/0.010/0.017/0.013/0.036, monokernel 0.005/0.011/0.013/0.010/0.031, each
# the same in a second run. The 16-row figure is carried by one LongBench prompt
# (the tenth) that scores 0.18 to 0.25 on either path, alone or batched. About
# twice the normal path's worst batch.
KL_BOUND = 0.07
# The startup line that says the routing is live.
RUNS = re.compile(
    r"monokernel muse_spark_tlx on gfx950 runs decode steps of batch size "
    r"\[1, 2, 4, 8, 16\]"
)


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


@unittest.skipIf(_gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
class TestMonokernelTlxDecode(CustomTestCase):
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

    def test_the_decode_steps_run_the_tlx_launches(self):
        # Routing is fixed at startup; without this the tests below could pass
        # on the normal path alone.
        log = "".join(Path(f.name).read_text() for f in self.logs)
        self.assertRegex(log, RUNS)

    def test_covered_steps_match_prefill(self):
        # The layer launch folds the residual add in, so a wrong seam is a silent
        # numerical error: only scoring the same tokens the other way finds it.
        # One graph per batch: 1, 3, 8, 9 and 16 rows.
        for rows in (1, 3, 8, 9, 16):
            requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache").raise_for_status()
            assert_logprobs_match(
                DEFAULT_URL_FOR_TEST,
                {MODEL: {"kl_div": KL_BOUND}},
                MODEL,
                max_samples=rows,
                max_new_tokens=512,
            )

    def test_gsm8k_past_the_largest_width(self):
        # 20 requests at a time: the batch steps past 16 rows as it fills (the
        # model's own forward) and back as it drains. The model's recommended
        # sampling: temperature 1, top-p 1, reasoning effort xhigh.
        metrics = run_sgl_eval(
            SimpleNamespace(
                base_url=DEFAULT_URL_FOR_TEST,
                model=MODEL,
                eval_name="gsm8k",
                num_examples=200,
                num_threads=20,
                max_tokens=30000,
                temperature=1.0,
                top_p=1.0,
                seed=42,
                chat_template_kwargs={"reasoning_effort": "xhigh"},
            )
        )
        print(f"{metrics=}")
        self.assertGreater(metrics["score"], GSM8K_BOUND)


if __name__ == "__main__":
    unittest.main()
