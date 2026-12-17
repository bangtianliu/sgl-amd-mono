# TLX Muse Spark layer kernels

The TLX kernels the runner (`../runner.py`) launches: one persistent launch runs a whole Muse Spark
decoder layer of one TP8 rank (MXFP4 experts on layers 1-60, BF16 experts on layers 0 and 61), for up
to 16 one-token decode requests or up to two verifies of 8 rows. They are designed and implemented in
TLX, with TokenSpeed's Gluon monokernel for Muse Spark (tokenspeed-kernel-amd) as the reference
implementation, and are a derived work under its MIT licence (below and `LICENSE-tokenspeed`).

| file | contents |
| --- | --- |
| `plan.py`, `schedule.py` | the static work plan of a launch (stages, task placement, mailbox regions) and its device-side view |
| `mailbox.py` | the tagged-pair mailboxes the CTAs and ranks hand values through |
| `code_warm.py` | the stage that warms the launch's own code into every XCD's L2 |
| `bf16.py`, `mx.py`, `fp8.py`, `weights.py` | the GEMV building blocks, FP8 e4m3 conversion in integer ops, and the host-side weight layouts |
| `_tlx.py`, `glayouts.py`, `_scheduling.py`, `sched_barrier.ll` | TLX helpers: pinned layouts, barriers, wave-uniform values |
| `muse_spark/layer.py` | the layer kernel, its plan (`layer_plan`) and its launcher (`launch_layer`) |
| `muse_spark/*.py` | the layer's stages: qkvg, attention, attn_tail, moe_route, moe_pool, moe_experts, moe_ep (the BF16 experts of layers 0 and 61), moe_tail |
| `muse_spark/dims.py` | the model's sizes on one rank, and the switches that several stages read |

The runner imports `muse_spark.layer` (`launch_layer`, `layer_plan`, `served_multi_req`), `weights`
(`bf16_tiles`) and `mailbox` (`MAX_RETRIES`, the polls' retries before a trap, which the runner sets
from the server's deadline before it compiles; it is not in Triton's cache key, so clear the cache
when the deadline changes). The code is TLX (fbtriton or uTLX) and imports only on a GPU image.

Triton's cache key does not see the values that `@triton.constexpr_function` helpers read from the
environment. So when the runner builds the kernels, after the model loads, importing this package
(`__init__.py`) sets `TRITON_CACHE_DIR` to a `ckey-<16 hex digits>` subdirectory of the cache
directory (`TRITON_CACHE_DIR`, or `~/.triton/cache` when that is unset). This holds for the rest of
the server process, so every Triton kernel compiled after it goes there too: SGLang's, and on Meta's
stack Meta's TLX kernels. The digest covers the value of every environment variable whose name
starts with `TLX_` (and `UTLX_FIXUPS`, which normal runs do not set), and the `.py` and `.ll` files
of `muse_tlx`. So two `TLX_*` switch sets, or two source trees, never share a compiled variant, and
the first start with a new set or new sources compiles every kernel cold. That can take several
minutes or more. `TLX_CKEY=0` turns this off; then do not share one cache directory between switch
sets. The `.md` files and the comment lines of `../tlx_v2.env` are not in the digest. Each `TLX_*`
switch is described next to the code that reads it; `../tlx_v2.env` holds the measured set.

pre-commit skips this directory: the kernels keep their own formatting.

## Licence

The kernels in this directory are derived from tokenspeed-kernel-amd and are distributed under its
MIT licence (`LICENSE-tokenspeed`):

```text
MIT License

Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
