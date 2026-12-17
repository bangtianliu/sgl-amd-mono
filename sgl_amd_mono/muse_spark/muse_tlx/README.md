# Muse Spark TLX decode monokernel on gfx950

`sgl_amd_mono/muse_spark/muse_tlx/` is an alternative, opt-in implementation of the Muse Spark
target spec, designed and implemented in TLX. It runs every layer of a decode step of 1 to 16
running requests, and of a DFlash2 verify step of one or two requests, as one persistent launch
each. A launch covers q | k | v | gate, the KV write and attention, o_proj and its TP all-reduce,
the residual gate, router and top-8, the pooler, the experts (MXFP4 on layers 1-60, BF16 on layers
0 and 61), the unpooler and the FFN boundary. Prefill, extend, decode batches of more than 16
requests and verify steps of more than two requests run SGLang's own code. TokenSpeed's Gluon
monokernel for Muse Spark is the reference implementation of the kernels and of the MXFP4 expert
layout that `experts.py` prepares for them (MIT, see `kernels/README.md`).

This is version 2. Version 1 is commit b326b96e. [Version 2](#version-2) says what changed.

| | |
| --- | --- |
| Model | `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` |
| GPU | gfx950 (MI350X, MI355X) |
| Parallelism | TP8, EP8; at the first forward each rank builds TP8 slices of every expert for the kernels (47.8 GiB a rank) |
| Widths | 1, 2, 4, 8 and 16 rows; 3, 5-7 and 9-15 requests replay the next width's graph with padded rows; a DFlash2 verify of 8 rows a request, for one or two requests |
| KV cache | `--kv-cache-dtype fp8_e4m3 --page-size 16` (or bf16 in 64-key pages), aiter backend |
| Compiles | every width at startup, none while serving. A serve-time compile of this monokernel is logged as an error: `Muse Spark TLX monokernels: rank R compiled N launch variants while serving`. SGLang also logs warnings `Triton kernel 'K' took T s to compile after serving started` for kernels outside this monokernel, mostly on an empty Triton cache; they are not this error. |
| Triton | one with TLX: fbtriton, or upstream Triton with uTLX (triton-ext); DFlash2 verify needs upstream Triton with uTLX for now (see [Known limits](#known-limits)) |

## Enable

Install this branch into the server's Python environment from a directory of its own, and run the
commands below from that checkout. On Meta's stack, the server's environment is a container of
the kit's image: start it first (see [On Meta's TLX SGLang stack](#on-metas-tlx-sglang-stack)) and
run these commands in its shell:

```bash
git clone -b muse-tlx-monokernel-v2 https://github.com/bangtianliu/sgl-amd-mono.git sgl-amd-mono-tlx
cd sgl-amd-mono-tlx
pip install --no-deps --no-build-isolation -e .
(cd /tmp && python3 -c 'import sgl_amd_mono; print(sgl_amd_mono.__file__)')
```

The last command must print a path in `sgl-amd-mono-tlx`. SGLang's ROCm images for gfx950 and the
images built on them, such as the image of Meta's run kit and the sgl-amd-mono CI image (both
below), already hold a pinned sgl-amd-mono in `/sgl-workspace/sgl-amd-mono` (their working
directory is `/sgl-workspace`). The install replaces it in the Python environment.

The default Muse Spark monokernel is unchanged: FlyDSL (`muse_spark/spec.py`). The TLX
implementation runs only when both are set:

- `SGLANG_AMD_MONO_MUSE_IMPL=tlx`, the explicit switch: `flydsl` (the default, also when unset)
  or `tlx`; any other value is an error at startup;
- `--enable-amd-monokernel`.

Put the switches of version 2 (`tlx_v2.env`, see [Version 2](#version-2)) in the server's
environment too. The DFlash2 draft spec is the same for both implementations. Without TLX in the
server's Triton the spec refuses the setup and names the reason at startup.

sgl-amd-mono `main` has a plain-decode form of this package
([#321](https://github.com/sgl-project/sgl-amd-mono/pull/321)). It is selected with
`--enable-amd-monokernel tlx`, refuses speculative decoding and runs layers 0 and 61 on SGLang.
It does not read `SGLANG_AMD_MONO_MUSE_IMPL`, so with `main` installed the commands below run
FlyDSL. This branch keeps the `SGLANG_AMD_MONO_MUSE_IMPL=tlx` switch.

When the monokernel runs, each rank logs a line with `monokernel muse_spark_tlx on gfx950 runs` at
startup (FlyDSL's line names `muse_spark_hip`). In plain decode the message goes on with
`decode steps of batch size [1, 2, 4, 8, 16]`, and in DFlash2 verify with
`target_verify steps of batch size [1, 2] x 8 tokens`. If the setup is refused, the server stops
at startup and names each reason.

| file | contents |
| --- | --- |
| `spec.py` | the `MonoSpec`, its refusal reasons and the forward (the FlyDSL spec's `_Built` over this runner) |
| `runner.py` | buffers, peer mailboxes, the expert-slice build, compiles and launches of one rank |
| `step_prep.py` | one kernel for a step's row lengths, KV write slots, page tables and the first launch's owned columns |
| `pack.py` | the dense weights packed for the launch |
| `experts.py` | each rank's TP8 slices of every expert, in the kernels' MXFP4 layout |
| `check.py` | check mode's ULP counts (`SGLANG_AMD_MONO_CHECK=1`) |
| `tlx_v2.env` | the switches that version 2 was measured with |
| `kernels/` | the vendored TLX layer kernels (see `kernels/README.md`) |

## Version 2

Version 2 serves the same steps as version 1, with the same spec and the same switch. Most of its
changes are behind 50 new `TLX_*` switches and `SGLANG_AMD_MONO_MUSE_TLX_F2P`. They are off by
default, except `TLX_MWT` (on: version 1's warm of the next layer's weights) and `TLX_CKEY` (on:
the Triton cache key, see [Triton cache](#triton-cache)). `TLX_CMV_BASE` and `TLX_LRBM` only set
values for `TLX_CMV` and `TLX_LRB`. `tlx_v2.env` sets the measured values. A few changes have no
switch:

- At 3-8 rows and 33-44 distinct experts, the lanes of the w2 GEMM take their expert slots in
  order of readiness. This is a permutation of the slots, so it is bit-exact.
- The attention merge polls its lse values and partial outputs in one spin. The math is the same.
- On a uTLX build without triton-ext #198, a few loads and stores are asm. The package selects
  this path at import.
- Two layout pins in the w2 GEMM change, so that fbtriton compiles the 2-, 4- and 16-row decode
  launches. Upstream Triton with uTLX generates the same code as before.

`tlx_v2.env` turns on these changes:

- **Attention.** An attention split does not prefetch past its last key. In a verify of one
  request, the code warm of a sliding layer moves off the attention CTAs. In sliding-window verify
  launches of 8 or 16 rows, the launch's own tokens are a separate attention part, so a request's
  attention is the same alone and batched (all three: `TLX_LS8=o`). Past 8 rows, full-attention
  verify launches merge the splits by pairs of q heads (`TLX_MGP=2`).
- **q | k | v and gate.** A gate task that follows a q | k | v task on the same CTA reuses its
  input rows in LDS (`TLX_XL`).
- **MoE input and expert GEMMs.** The pool loads its input straight into LDS (`TLX_PXL`). The w13
  GEMM polls its input flags on the scalar path (`TLX_CW`). At 3-8 rows, the lone lanes of the w2
  GEMM do less work and compute their row picks early (`TLX_LS2`, `TLX_PKE`). The w2 GEMM gathers
  its rows with fewer layout conversions (`TLX_PKC`). Past 8 rows, the w13 GEMM's output is
  slot-major; the w2 GEMM stores scale bytes as bytes and reads its row picks from a packed table;
  and its second batch skips the lanes whose w13 work ends last (`TLX_H1R`, `TLX_BP16`,
  `TLX_RPV=5`, `TLX_LRB`).
- **MoE combine and unpool.** At 3-8 rows the combine moves off the lone w2 lanes (`TLX_CMV`). At
  8 and 16 rows each rank combines whole rows (`TLX_RO3`, `TLX_RO3D`). Combined rows go to unpool
  as 4-byte zero-sentinel words, with fewer round trips (`TLX_CZ2=2`, `TLX_CMB1`, `TLX_UPX1`,
  `TLX_UPX4`, `TLX_UPH`, `TLX_CBH`, `TLX_ZX16`). `TLX_CBH` acts on upstream Triton with uTLX
  only.
- **Between launches.** Up to 8 rows, every rank keeps whole residual rows (`TLX_TLF`). In verify
  launches, the warm of the next layer's q | k | v weights into the MALL runs on idle CTAs, and
  each warm task warms what its own XCD reads (`TLX_MWR`, `TLX_MWX`, `TLX_XMW`).
- **Layers 0 and 61.** Their BF16 experts are split by columns over the 8 ranks (`TLX_BCS`).
- **Last layer.** The launch computes the final norm (`SGLANG_AMD_MONO_MUSE_TLX_F2P=1`).

Two of these change the order of floating-point sums: `SGLANG_AMD_MONO_MUSE_TLX_F2P=1`, and
`TLX_LS8=o` in verify launches. The others give the same bits as with the switch off.

Load the file into the server's environment:

- in a shell: `set -a; . sgl_amd_mono/muse_spark/muse_tlx/tlx_v2.env; set +a`;
- with Docker: `docker run --env-file sgl_amd_mono/muse_spark/muse_tlx/tlx_v2.env ...`.

Keep every line, also the lines that repeat a default or have no effect in this setup, so that a
run matches the measured one. For example, `TLX_OUTN` acts only with the next-layer q | k | v
hand-off, which is off. Other combinations of the switches were not measured.

### Triton cache

When the runner builds the kernels, after the model loads, it sets `TRITON_CACHE_DIR` to a
`ckey-<16 hex digits>` subdirectory of the cache directory (the variable's earlier value; when the
variable is unset, SGLang sets it at import to `$SGLANG_CACHE_DIR/triton`, by default
`~/.cache/sglang/triton`). This holds for the rest of the server process, so every Triton kernel
compiled after it goes there too: SGLang's, and on Meta's stack Meta's TLX kernels. The digest
covers the value of every environment variable whose name starts with `TLX_` other than `TLX_CKEY`
(and `UTLX_FIXUPS`, which normal runs do not set), and the package's `.py` and `.ll` files. So two
`TLX_*` switch sets, or two source trees, never share a compiled variant, and the first start with a
new set or new sources compiles every kernel cold. With `TLX_CKEY=0`, the runner uses the cache
directory itself, without a `ckey-` subdirectory; then use one cache directory per switch set. The
`.md` files and the comment lines of `tlx_v2.env` are not in the digest.

A server start on an empty Triton cache is slow. On 8 x MI350X with Meta's stack, version 2's
first server start took 15 to 16 minutes until the server was ready, about 11 minutes of it in the
build of the five widths. A later server start on the filled Triton cache took 2.5 to 5 minutes.

## Serve

```bash
set -a; . sgl_amd_mono/muse_spark/muse_tlx/tlx_v2.env; set +a
SGLANG_USE_AITER=1 SGLANG_USE_AITER_UNIFIED_ATTN=1 MUSE_MOE_BACKEND=flydsl \
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  SGLANG_AMD_MONO_MUSE_IMPL=tlx \
python3 -m sglang.launch_server \
  --model-path amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  --tp-size 8 --ep-size 8 --attention-backend aiter --page-size 16 --kv-cache-dtype fp8_e4m3 \
  --context-length 32768 --mem-fraction-static 0.72 --max-running-requests 128 \
  --swa-full-tokens-ratio 0.2 --prefill-decode-interval 20 --scheduler-recv-interval 20 \
  --tokenizer-worker-num 4 --reasoning-parser muse --tool-call-parser muse \
  --admin-api-key repro \
  --enable-amd-monokernel
```

This command is plain decode (no speculative decoding). For DFlash2, see
[DFlash2 verify](#dflash2-verify). Keep the admin key `repro`: the benchmark client sends it when it
flushes the prefix cache (see [Reproduce](#reproduce)). The baseline is the same command without
`tlx_v2.env`, `SGLANG_AMD_MONO_MUSE_IMPL=tlx` and `--enable-amd-monokernel`, started from a new
shell (`set -a` exports the switches). Both use `--mem-fraction-static 0.72`, because the expert
slices (47.8 GiB a rank) live outside the static fraction. The startup log names every reason when a
setup is refused. A run in check mode (`SGLANG_AMD_MONO_CHECK=1`, eager) compares each kernel layer
with SGLang's. The serving test (`test/e2e/test_muse_spark_tlx_server.py`, run by hand: the
checkpoint is not on the CI nodes) launches the server with the flags in
`test/e2e/muse_spark_tlx_server.py` and `--enable-amd-monokernel --watchdog-timeout 600`. It leaves
out the scheduler, tokenizer and admin flags of this command. It passes its shell's environment on,
so load `tlx_v2.env` first to test version 2's switches.

### On Meta's TLX SGLang stack

The same package also serves plain decode on Meta's stack: SGLang `zztbit/sglang` branch
`muse-fbtriton-tlx` in the image its run kit builds (`benchmark/muse_fbtriton_tlx/`), with the
package installed into it. On fbtriton, DFlash2 verify does not compile yet (see
[Known limits](#known-limits)).

**Current build:** `muse-fbtriton-tlx` at 172673f4, in the image of its Dockerfile (fbtriton
6f4f919e). This is the setup of the version 2 measurement (see [Results](#results)).

The kit's `serve.sh` runs the server as the container's command, so there is no shell in which to
install this branch first. Instead, start the kit's image with the devices and mounts of `serve.sh`,
one more mount for the Triton cache, and a command that waits. Then open a shell in it. If a
container that `serve.sh` started still runs (`muse-tlx`, `muse-stock` or `muse-control`), remove it
first with `docker rm -f`: it holds port 30000 and all 8 GPUs.

```bash
export MODEL_DIR=/path/to/Muse-Spark-Open-816B-A42B-Quark-MXFP4   # revision 17159bf7
export DATA_DIR=/path/to/data            # holds ShareGPT_V3_unfiltered_cleaned_split.json
export CACHE_DIR=/path/to/triton-cache   # the Triton cache, kept between containers
docker run -d --name muse-tlx-v2 --network host --ipc host --pids-limit -1 \
  --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined \
  -v "$MODEL_DIR":/models/mxfp4:ro -v "$DATA_DIR":/data \
  -v "$CACHE_DIR":/triton-cache -e TRITON_CACHE_DIR=/triton-cache \
  muse-fbtriton-tlx sleep infinity
docker exec -it muse-tlx-v2 bash
```

`MODEL_DIR` and `DATA_DIR` are the same as for `serve.sh`; the full checkpoint revision is
17159bf7d2e7d6c79961efe1530ff40aea608ae2. `CACHE_DIR` keeps the Triton cache on the host, so that a
later server start finds it, even in a new container (see [Triton cache](#triton-cache)).
`muse-fbtriton-tlx` is the image tag that the kit's README gives to the `docker build` of its
`Dockerfile` (the same name as the SGLang branch). In that shell, run the commands of
[Enable](#enable) (the `git clone` needs github.com from the container; behind a proxy, first run
`export https_proxy=...` in that shell), then start the server:

```bash
set -a; . sgl_amd_mono/muse_spark/muse_tlx/tlx_v2.env; set +a
SGLANG_USE_AITER=1 SGLANG_USE_AITER_UNIFIED_ATTN=1 MUSE_MOE_BACKEND=flydsl \
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  SGLANG_TLX_MOE_FRONT=1 SGLANG_TLX_ROUTER_GEMM=1 SGLANG_TLX_PREFILL_ATTN=1 \
  SGLANG_TLX_PAGED_DECODE=1 SGLANG_TLX_QKV=1 SGLANG_TLX_QK_NORM_ROPE=1 \
  SGLANG_TLX_RMSNORM_GATE=1 SGLANG_TLX_NORM_RESIDUAL_NORM=1 SGLANG_TLX_MM=1 \
  SGLANG_TLX_ALL_REDUCE=1 SGLANG_MUSE_TLX_UNIT_ORDER=count SGLANG_TLX_MOE_SORT_QUANT=1 \
  SGLANG_TLX_QKV_ROWS=1-64 SGLANG_TLX_PAGED_DECODE_FULL_MAX_ROWS=1073741824 \
  SGLANG_TLX_RMSNORM_GATE_MIN_ROWS=1 SGLANG_TLX_ALL_REDUCE_MAX_ROWS=64 \
python3 -m sglang.launch_server \
  --model-path /models/mxfp4 \
  --tp-size 8 --ep-size 8 --attention-backend aiter --page-size 16 --kv-cache-dtype fp8_e4m3 \
  --context-length 32768 --mem-fraction-static 0.72 --max-running-requests 128 \
  --swa-full-tokens-ratio 0.2 --prefill-decode-interval 20 --scheduler-recv-interval 20 \
  --tokenizer-worker-num 4 --reasoning-parser muse --tool-call-parser muse \
  --admin-api-key repro --port 30000 \
  --enable-amd-monokernel
```

These are the flags and the switches of the kit's `serve.sh tlx` at 172673f4, with four changes:

1. Use `--mem-fraction-static 0.72`, not 0.86. The expert slices (47.8 GiB a rank) live outside
   the static fraction. With aiter and a context length above 8192, SGLang multiplies the value
   by 0.85 (unless `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION` is set), so the server runs at
   0.612 (0.86 becomes 0.731).
2. Leave out `SGLANG_TLX_MONOKERNEL` and `SGLANG_TLX_MONOKERNEL_WIDTHS` (the `tlx.ops` monokernel
   of facebookexperimental/triton#5665). This monokernel replaces it: it runs layers 0-61 at batch
   sizes 1-16.
3. Leave out `SGLANG_MUSE_TLX_TPMOE` and `SGLANG_MUSE_TLX_K2`. Both act only in decode steps of
   layers 1-60. At batch sizes 1-16 this monokernel runs those steps itself, so there they would
   only add TPMOE's tensor-parallel copy of the experts, about 51 GB a GPU (the README of
   `muse-fbtriton-tlx`). Decode batches of more than 16 requests run on SGLang's path without
   TPMOE and K2. We did not run TPMOE or K2 together with this monokernel. The results cover batch
   sizes 1-16.
4. Add `tlx_v2.env` (it also sets `SGLANG_AMD_MONO_MUSE_IMPL=tlx`) and `--enable-amd-monokernel`.

The container also differs from the one of `serve.sh`: `TRITON_CACHE_DIR=/triton-cache` on a host
directory moves only the Triton cache, and the server runs in a shell of the container, from the
clone, after the install of this branch. To restart the server in this container, stop it and run
the block above again in the same shell. The clone and its install live in the container: to start
in a new container, first run `docker rm -f muse-tlx-v2`, then the `docker run` block, the commands
of [Enable](#enable) and the block above again. When you are done, remove the container with
`docker rm -f muse-tlx-v2`.

**Older build** (version 1's results below): the kit's image built at SGLang c8749c00 (a commit that
is not in the public zztbit/sglang repository) with fbtriton 0e44fb48, and the kit's `serve.sh` at
559294a7. That `serve.sh` adds 11 `SGLANG_TLX_*` switches to the command in [Serve](#serve) without
`tlx_v2.env`, all `=1`: `SGLANG_TLX_MOE_A16W4`, `SGLANG_TLX_MOE_FRONT`, `SGLANG_TLX_ROUTER_GEMM`,
`SGLANG_TLX_PREFILL_ATTN`, `SGLANG_TLX_PAGED_DECODE`, `SGLANG_TLX_QKV`, `SGLANG_TLX_QK_NORM_ROPE`,
`SGLANG_TLX_RMSNORM_GATE`, `SGLANG_TLX_NORM_RESIDUAL_NORM`, `SGLANG_TLX_MM`,
`SGLANG_TLX_ALL_REDUCE`. They select Meta's kernels for the steps the monokernel does not run.
Upstream SGLang has none of them. The runner reads only `SGLANG_TLX_MOE_A16W4`, as Meta's `tlx_ops`
does: when it is on, SGLang's MoE reads the stored MXFP4 experts, so they stay on the device.

### DFlash2 verify

Use the MI355X DFlash2 command (TP8, EP8) of the SGLang cookbook at SGLang 9e29fd26, with its
"Monokernels (low concurrency)" block, in an image with upstream Triton and uTLX, for example the
sgl-amd-mono CI image `rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261204` (its SGLang is 9e29fd26). The
cookbook at 9e29fd26 names the image `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106`; we measured
in the CI image. On fbtriton, DFlash2 verify does not compile yet (see
[Known limits](#known-limits)). Add `tlx_v2.env` (it also sets `SGLANG_AMD_MONO_MUSE_IMPL=tlx`).
The measured command:

```bash
set -a; . sgl_amd_mono/muse_spark/muse_tlx/tlx_v2.env; set +a
SGLANG_USE_AITER=1 SGLANG_USE_AITER_UNIFIED_ATTN=1 MUSE_MOE_BACKEND=flydsl \
python3 -m sglang.launch_server \
  --model-path amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  --tp-size 8 --ep-size 8 --attention-backend aiter --page-size 16 --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.85 --max-running-requests 2 --swa-full-tokens-ratio 0.3 \
  --prefill-decode-interval 64 --scheduler-recv-interval 20 --tokenizer-worker-num 4 \
  --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2 \
  --speculative-draft-attention-backend triton --speculative-num-draft-tokens 8 \
  --speculative-draft-window-size 2048 --reasoning-parser muse --tool-call-parser muse \
  --watchdog-timeout 1800 \
  --enable-amd-monokernel --cuda-graph-max-bs-decode 2 \
  --schedule-policy shortest-prefill-first --stream-interval 40
```

This is the "Command" block of the cookbook's section "MI355X deployment measured with SemiAnalysis
InferenceX" at 9e29fd26
([`MuseSparkOpen.mdx`](https://github.com/sgl-project/sglang/blob/9e29fd260f8b5ef8c5fca4d19b9599a46f1f4826/docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx)),
with the values of its monokernel block in place and without `--host` and `--port`. The block caps
the server at 2 running requests (`--max-running-requests 2 --cuda-graph-max-bs-decode 2`). A
launch takes the verify of one or two requests, 8 rows each. The FlyDSL baseline is the same
command without `tlx_v2.env`, started from a new shell (`set -a` exports the switches).

The cookbook's recipe has changed since
([sgl-project/sglang#56104](https://github.com/sgl-project/sglang/pull/56104)): it now names a
newer image, adds `SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV=0` and other values to the monokernel
block, and at concurrency 1-7 runs one request at a time (`--max-running-requests 1`). We did not
measure that recipe. To reproduce the table, use the command above, with the Rust tree core as
described below.

The command sets no context length, so the model's own context (1,048,576 tokens) applies. With
aiter and a context above 8192 tokens, SGLang multiplies `--mem-fraction-static` by 0.85 (item 1 in
[On Meta's TLX SGLang stack](#on-metas-tlx-sglang-stack)), so the server runs at 0.7225, and the
expert slices fit outside that fraction.

Every DFlash2 server we measured, FlyDSL and TLX, ran SGLang's Rust radix-tree core: each rank logs
`Tree Core: RustUnifiedTreeCore`, and none logs `Using the Python TreeCore`. SGLang in the image is
a source checkout with the sources of that core and no build of it. With `SGLANG_RUST_BUILD_MODE`
unset, each rank of such a checkout checks the Rust toolchain at startup, also when a built module
is present, with a 10 s limit, and uses the Python tree core when the check fails, for example
under compile load. So we built the module once in that image from its SGLang source (crate
`rust/sglang-radix-tree`) and mounted the file read-only at
`/sgl-workspace/sglang/python/sglang/srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so`,
with `SGLANG_RUST_BUILD_MODE=never`, so that each rank loads it without the check. To build it, run
the build command of the image's `rust/sglang-radix-tree/README.md` in that directory
(`cargo build --release --locked --features python-extension`, with the LibTorch variables given
there). The module is `target/release/libmem_cache.so`.

## Reproduce

Speed: the random 8K-in / 1K-out workload. For each server start (on Meta's stack, see below):

1. A warm-up pass at each concurrency C to be measured (the warm-up pass of the kit's `bench.sh`):

   ```bash
   cd /tmp   # not /sgl-workspace: its sglang/ checkout hides the installed sglang
   C=1   # the concurrency of this pass
   python3 -m sglang.benchmark.serving --backend sglang \
     --host 127.0.0.1 --port 30000 --dataset-name random \
     --random-input-len 8192 --random-output-len 128 --random-range-ratio 0.8 \
     --num-prompts $((2 * C)) --max-concurrency $C --seed 2
   ```

2. Then at each concurrency, one untimed run, then the timed runs. A run is the command below. At
   concurrency C, it sends 4C warm-up requests, flushes SGLang's prefix cache, and then sends the
   4C requests that it measures. The untimed run is a full run whose numbers you discard; it keeps
   most of SGLang's serve-time compiles out of the numbers.

   ```bash
   cd /tmp   # not /sgl-workspace: its sglang/ checkout hides the installed sglang
   C=1   # the concurrency of this run
   SGLANG_ADMIN_API_KEY=repro python3 -m sglang.benchmark.serving --backend sglang \
     --host 127.0.0.1 --port 30000 --dataset-name random \
     --random-input-len 8192 --random-output-len 1024 --random-range-ratio 0.8 \
     --num-prompts $((4 * C)) --warmup-requests $((4 * C)) --max-concurrency $C \
     --seed 1 --flush-cache
   ```

Plain decode: three timed runs; report the median TPOT. DFlash2 verify: five timed runs; see
[its results](#dflash2-verify-on-mi355x-upstream-sglang) for the metric.

On an empty Triton cache (see [Triton cache](#triton-cache); with `TLX_CKEY` on, a new switch set or
new sources also start in an empty `ckey-` subdirectory), some Triton kernels outside this
monokernel compile during the first runs (the warnings in the Compiles row at the top). So on an
empty Triton cache, first do steps 1 and 2 at every concurrency once and discard the numbers; that
fills the Triton cache. Then do steps 1 and 2 again and report these numbers, in the same server
start or in a new server start on the same Triton cache.

`--flush-cache` calls the server's `/flush_cache`. When the server sets `--admin-api-key`, this
call needs that key: the client sends the value of `SGLANG_ADMIN_API_KEY` (`repro` in step 2). The
DFlash2 command sets no admin key, so with DFlash2 the flush needs no key.

The random workload takes its prompt text from `ShareGPT_V3_unfiltered_cleaned_split.json`.
Without `--dataset-path`, the client downloads that file from Hugging Face; to use a local copy,
add `--dataset-path` with its path.

**On Meta's stack** (see [On Meta's TLX SGLang stack](#on-metas-tlx-sglang-stack)), run the client
in the server's container. Unless `--tokenizer` is given, the client loads its tokenizer from the
path that the server reports at `/model_info`, here `/models/mxfp4`, which exists only in the
container; `--model` does not change this. To do steps 1 and 2 by hand, open a second shell with
`docker exec -it muse-tlx-v2 bash` and add
`--dataset-path /data/ShareGPT_V3_unfiltered_cleaned_split.json` to both commands. The `cd /tmp` at
the top of both blocks matters there: the shell starts in the image's working directory,
`/sgl-workspace`, whose `sglang/` checkout hides the installed `sglang.benchmark` (the client stops
with `No module named sglang.benchmark.serving`).

The kit's `bench.sh` does steps 1 and 2 in the container, from `/tmp`. It reads the prompt text
from `/data/ShareGPT_V3_unfiltered_cleaned_split.json` and sends the admin key `repro`. After
step 2 it also times five 8K prefills, which our table does not use. In a second terminal on the
host, from the root of your `zztbit/sglang` checkout (where you built the image), wait for the
server (if the server stops at startup, this loop does not end) and run `bench.sh`:

```bash
until curl -sf -m 60 127.0.0.1:30000/health_generate >/dev/null; do sleep 10; done
# Only on an empty Triton cache: the call that fills it. Discard its numbers.
docker exec -i -e CONCS="1 2 4 8 16" -e RUNS=4 muse-tlx-v2 bash -s -- tlx-v2-fill \
  < benchmark/muse_fbtriton_tlx/bench.sh
# The measured call.
docker exec -i -e CONCS="1 2 4 8 16" -e RUNS=4 muse-tlx-v2 bash -s -- tlx-v2 \
  < benchmark/muse_fbtriton_tlx/bench.sh
```

The last argument of each call is a label: it names the result files. The default `CONCS` of
`bench.sh` also runs 32 and 64. `bench.sh` has no untimed run, so `RUNS=4` makes four runs at each
concurrency; treat run 1 as the untimed run. The summary that `bench.sh` prints counts all four
runs, so compute the medians of runs 2-4 with the code below: the median TPOT and the median output
tokens/s per GPU (`output_throughput` / 8). Each run writes its result to
`/data/results/tlx-v2_c<C>_r<R>.jsonl` in the container (`$DATA_DIR/results` on the host). The
client appends to these files, and the code reads the last line of each file.

```bash
docker exec -i muse-tlx-v2 python3 - <<'PY'
import json, statistics as st
for c in (1, 2, 4, 8, 16):
    runs = [json.loads(open(f"/data/results/tlx-v2_c{c}_r{r}.jsonl").readlines()[-1])
            for r in (2, 3, 4)]
    print(f"c={c}: median TPOT {st.median(r['median_tpot_ms'] for r in runs):.2f} ms, "
          f"{st.median(r['output_throughput'] for r in runs) / 8:.1f} output tokens/s per GPU")
PY
```

Accuracy: [sgl-eval](https://github.com/sgl-project/sgl-eval) 0.1.3, from its own virtualenv,
with the model's recommended sampling. The chat template reads `reasoning_effort`. Version 2's
scores in [Results](#results) used 16 threads, as in the command below; version 1's scores at
concurrency C used C threads. On Meta's stack the server serves the checkpoint as `/models/mxfp4`.
SGLang's chat completions endpoint, which sgl-eval uses, does not check the model name of a request,
so the command works there as it is.

```bash
sgl-eval run gsm8k --base-url http://127.0.0.1:30000/v1 \
  --model amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  --num-examples 200 --num-threads 16 --temperature 1.0 --top-p 1.0 --seed 42 \
  --chat-template-kwarg reasoning_effort=xhigh --max-tokens 30000
```

## Results

### Version 2

#### DFlash2 verify on MI355X, upstream SGLang

The sgl-amd-mono CI image (`rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261204`: SGLang 9e29fd26, Triton
b7ddcf86 with uTLX), 8 x MI355X, the command in [DFlash2 verify](#dflash2-verify). FlyDSL, this
package's default implementation, against TLX version 2 with `tlx_v2.env`. Each server start ran
the steps in [Reproduce](#reproduce) at concurrency 1 and 2, with 5 timed runs at each. The metric
is milliseconds per verify step: the median TPOT times the accept length. A start's value is the
median of its runs. The table gives the median of these values over 8 FlyDSL and 7 TLX server
starts.

At concurrency 2, a start counts only the runs whose first prefill after the cache flush holds the
run's first prompt alone, and its value is the median of those runs. In the server log, find the
first `Prefill batch` line with `#cached-token: 0` after the flush. A counted run has
`#new-seq: 1` there, and its `#new-token` equals the first prompt's length (the `#new-token` of
that line in the first timed run at concurrency 1). In the other runs the second prompt was
prefilled first, or both together. The order decides whether the other request's prefill counts
in a request's TTFT or in its TPOT, so it changes the median TPOT but not the time of a verify
step. Every start had counted runs.

| concurrency | FlyDSL ms/step | TLX version 2 ms/step | change |
| --- | --- | --- | --- |
| 1 | 5.5419 | 5.2756 | -4.81% |
| 2 | 8.2349 | 7.8044 | -5.23% |

GSM8K (sgl-eval 0.1.3, 200 examples, 16 threads, the settings in [Reproduce](#reproduce) but
`--max-tokens 32768`), one server start each with the command above: TLX version 2 0.990, FlyDSL
0.985.

The measured checkout had the code of commit d75c33b5, before the fbtriton fix, with older
comments and docstrings. The fix does not change the code that upstream Triton with uTLX generates.

#### Plain decode on Meta's TLX stack, MI350X

The current build above, with this branch's code: 8 x MI350X, checkpoint revision 17159bf7,
`tlx_v2.env`, `--mem-fraction-static 0.72`, FP8 KV cache, the workload above. One server ran the
kit's `bench.sh` warm-up pass at each concurrency (2C requests, 8K in and 128 out), then
concurrencies 1, 2, 4, 8 and 16 in that order, each with one untimed run and three timed runs, and
then GSM8K. An earlier server start with the same switches and sources had filled its Triton cache.
Its runs, on an empty Triton cache, are not reported: a few of SGLang's Triton kernels compiled
during two of its three timed runs at concurrency 4. Median TPOT in ms, median of 3 runs; at each
concurrency the TPOTs of the three runs differ by at most 0.5%. Output tokens/s per GPU: the median
of the same 3 runs, over 8 GPUs. The measured checkout had the code of commit 26accf35 with older
comments and docstrings.

| concurrency | TLX + version 2 TPOT (ms) | output tokens/s per GPU |
| --- | --- | --- |
| 1 | 3.33 | 35.8 |
| 2 | 3.83 | 59.6 |
| 4 | 5.03 | 93.2 |
| 8 | 7.05 | 132.1 |
| 16 | 11.12 | 166.4 |

GSM8K (sgl-eval 0.1.3, 200 examples, the settings above, 16 threads): 0.990. No baseline runs in
this measurement. Version 1's table below is on the older build, so the two tables are not an A/B
comparison. Meta's own numbers for its TLX stack use TPMOE, K2, the `tlx.ops` monokernel of
facebookexperimental/triton#5665 at batch sizes 1-8 and `--mem-fraction-static 0.86`, so they are
not an A/B with this table either.

### Version 1 results

These were measured on earlier commits than b326b96e, without `tlx_v2.env`. On those commits,
layers 0 and 61 ran SGLang's code. Version 1's README says that b326b96e does too, but its code runs
them in the launch by default (`SGLANG_AMD_MONO_MUSE_BF16_MONO=1`), as version 2 does.

Version 1's README advised FlyDSL for DFlash2 verify. That came from a measurement made before
two-request verify ran in the launch, when one-request verify was also slower than FlyDSL. In
DFlash2 verify on MI355X, version 2 is faster than FlyDSL at concurrency 1 and 2 (above).

#### Upstream SGLang

From version 1's README. SGLang 9e29fd26 in the sgl-amd-mono CI image
(`rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261204`, Triton b7ddcf86 with uTLX), against stock SGLang on
the same image and flags. Plain decode, no speculative decoding, 8 GPUs, the workload above.
Median TPOT in ms, median of 3 runs.

| GPU | concurrency | stock TPOT | + TLX monokernel TPOT | TPOT change |
| --- | --- | --- | --- | --- |
| MI350X | 1 | 11.21 | 4.53 | -59.6% |
| MI350X | 8 | 14.48 | 8.78 | -39.4% |
| MI355X | 1 | 8.98 | 4.14 | -53.9% |
| MI355X | 8 | 11.75 | 7.62 | -35.1% |

KL divergence of decode vs prefill logprobs (the e2e test's check) stays under 0.07 at 1, 3, 8, 9
and 16 rows on both GPUs, with the monokernel on and off.
GSM8K (sgl-eval 0.1.3, all 1319 examples, the settings above, 16 threads) on MI355X: 0.9765 stock
vs 0.9727 with the TLX monokernel; paired, the difference is not significant (McNemar p = 0.23).

Per layer, the kernel runs 1.08-1.21x slower on upstream Triton with uTLX than on fbtriton
(widths 1-16, 4K and 32K keys); the gaps are filed as
[triton-lang/triton-ext#196](https://github.com/triton-lang/triton-ext/issues/196).

#### Meta's TLX stack (not comparable with upstream)

Measured on Meta's older build only (above): every number here has Meta's 11 TLX switches on in
both arms, so it says nothing about upstream SGLang. Plain decode, no speculative decoding, 8 x
MI350X, `--mem-fraction-static 0.72` in both arms, FP8 KV cache, the workload above. Median TPOT
in ms, median of 3 runs (at batch size 16, the mean of two such medians). Batch sizes 1-8: commit
f79fed5f, the branch head then, which runs batch sizes above 8 on the standard path. Batch size
16: a 16-row build that was not published. At batch sizes 1-8 neither arm had an untimed run
before its timed runs; at 16 both arms had one. The Meta TLX values at concurrency 1-8 and the
monokernel value at concurrency 4 differ from the table in version 1's README, which took them from
other runs.

| concurrency | Meta TLX TPOT | + TLX monokernel TPOT | TPOT change |
| --- | --- | --- | --- |
| 1 | 8.46 | 3.81 | -55.0% |
| 2 | 10.31 | 4.54 | -56.0% |
| 4 | 11.70 | 6.04 | -48.4% |
| 8 | 14.31 | 8.83 | -38.3% |
| 16 | 18.72 | 16.58 | -11.4% |

GSM8K (sgl-eval 0.1.3, 200 examples, the settings above), Meta TLX vs + TLX monokernel: 0.980 vs
0.990 at c=1 and 0.980 vs 1.000 at c=8 (commit f79fed5f), 0.980 vs 0.985 at c=16 (the 16-row
build).

## Known limits

- **Batch size.** Decode batches of more than 16 requests and verify steps of more than two
  requests run SGLang's own forward.
- **Expert precision.** The experts of layers 1-60 are A4W4 (MXFP4 activations).
- **Memory.** The stored MXFP4 experts (47.8 GiB a rank, about 382 GiB on 8 GPUs) wait in host
  memory from the build until the first forward, so the server needs that much free host memory.
  With `SGLANG_TLX_MOE_A16W4=1` (Meta's older build) they stay on the device. The BF16 expert tiles
  of layers 0 and 61 (about 3 GiB a layer a rank) are made at the build, so they count against the
  static fraction. On Meta's stack at 0.72 (above), the KV cache of version 2 holds 7,895,376 tokens
  (SGLang's max_total_num_tokens, FP8).
- **Numerics.** `SGLANG_AMD_MONO_MUSE_TLX_F2P=1` (every step) and `TLX_LS8=o` (verify launches
  only) change the order of floating-point sums. So version 2 with `tlx_v2.env` is not
  bit-identical to version 1.
- **Version 1 on fbtriton.** On fbtriton 0e44fb48 and 6f4f919e (the current build), version 1
  (b326b96e) compiles only its 1-row decode launch. Its 2-, 4-, 8- and 16-row launches fail with
  "layout reconciliation exceeded iteration limit". At 2, 4 and 16 rows the failure starts at
  commit b55199c2. The 8-row failure was not bisected; version 2 without the fix compiles 8 rows
  on fbtriton 0e44fb48 and 67cb5a08 (fbtriton main). Version 2 has the fix (commit 26accf35): on
  0e44fb48 and 6f4f919e it compiles every plain-decode width, with `tlx_v2.env` and with the
  switches at their defaults.
- **DFlash2 verify on fbtriton.** In our tests on fbtriton 0e44fb48, 6f4f919e and 67cb5a08 (fbtriton
  main), the verify launches of version 2's sliding-window layers still fail to compile with the
  same error. The server compiles them at startup, so with DFlash2 on fbtriton it stops at startup
  with that error. DFlash2 verify needs upstream Triton with uTLX for now. Plain decode does not
  build these launches.
- **Measured.** With `tlx_v2.env`, version 2 was measured end to end in two settings (above), each
  with speed and GSM8K and without KL: DFlash2 verify on MI355X with upstream SGLang, and plain
  decode on 8 x MI350X with Meta's stack. DFlash2 verify with version 2 was not compared with
  FlyDSL on MI350X. Other switch combinations were not measured.
- **Next-layer hand-off.** `SGLANG_AMD_MONO_MUSE_TLX_QNEXT=1` computes the next layer's
  q | k | v in the launch before it. It is in the code, but it is off and was not measured in
  version 2.
