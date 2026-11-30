"""Qwen4-35B-A3B BF16 TP1 server with EAGLE MTP for the verify monokernel.

The draft is the NEXTN layer the checkpoint ships; SGLang points EAGLE at it. A
3-step, topk-1, 4-token chain makes a verify step 4 rows a request, so decode
graphs at batch sizes 1 to 6 are the widths 4 to 24 the kernels serve (7 and 8 run
SGLang's forward in both arms). The arms differ only by the monokernel flag that
bench_server.py adds.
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
    "--speculative-algorithm",
    "EAGLE",
    "--speculative-num-steps",
    "3",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "4",
    "--model-loader-extra-config",
    '{"enable_multithread_load": true}',
    "--cuda-graph-config",
    '{"decode":{"backend":"full","max_bs":8,"bs":[1,2,3,4,5,6,7,8]}}',
    "--watchdog-timeout",
    "1200",
]
