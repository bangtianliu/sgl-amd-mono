"""The Muse Spark server the TLX monokernel's serving test launches: gfx950, TP8,
plain decode (no speculative decoding), FP8 KV cache in 16-key pages.

This uses the cookbook's MI355X TP8/EP8 backend and cache settings with
speculative decoding disabled. The checkpoint is not staged on
the CI nodes, so the test is run by hand (``MUSE_SPARK_MODEL_PATH``).
"""

import os

MODEL = os.environ.get(
    "MUSE_SPARK_MODEL_PATH", "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4"
)
ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_USE_AITER_UNIFIED_ATTN": "1",
    "MUSE_MOE_BACKEND": "flydsl",
}
# Without --enable-amd-monokernel, so a test can launch the normal path too.
ARGS = [
    "--tp-size",
    "8",
    "--ep-size",
    "8",
    "--attention-backend",
    "aiter",
    "--page-size",
    "16",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--context-length",
    "32768",
    # the expert slices (47.8 GiB a rank) live outside the static fraction; the
    # normal path runs at the same fraction so both arms size the KV cache alike
    "--mem-fraction-static",
    "0.72",
    "--max-running-requests",
    "128",
    "--swa-full-tokens-ratio",
    "0.2",
    "--reasoning-parser",
    "muse",
    "--tool-call-parser",
    "muse",
]
