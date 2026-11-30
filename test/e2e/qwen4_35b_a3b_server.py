"""Qwen4-35B-A3B BF16 TP1 server for the monokernel test.

The whole model runs on one MI355X (105 GB of weights), so a decode step has no
all-reduce. Decode graphs cover batch sizes 1 through 8, the widths the kernels
serve. The model path is the BF16 checkpoint.
"""

import os

MODEL = os.environ.get("QWEN4_35B_A3B_MODEL_PATH", "/data/Qwen4-35B-A3B-1118")
ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_USE_AITER_UNIFIED_ATTN": "1",
    "AITER_FLYDSL_FORCE": "1",
    "AITER_ONLINE_TUNE": "0",
    "SGLANG_MAMBA_SSM_DTYPE": "bfloat16",
}
ARGS = [
    "--trust-remote-code",
    "--tp-size",
    "1",
    "--attention-backend",
    "aiter",
    "--max-running-requests",
    "16",
    "--disable-radix-cache",
    # the monokernel's index selection covers 294,848 tokens; the checkpoint allows 1M
    "--context-length",
    "262144",
    "--model-loader-extra-config",
    '{"enable_multithread_load": true}',
    "--cuda-graph-config",
    '{"decode":{"backend":"full","max_bs":8,"bs":[1,2,3,4,5,6,7,8]}}',
    "--watchdog-timeout",
    "1200",
]
