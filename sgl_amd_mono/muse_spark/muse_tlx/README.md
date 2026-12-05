# Muse Spark TLX decode monokernel on gfx950

`sgl_amd_mono/muse_spark/muse_tlx/` is an alternative, opt-in implementation of the Muse Spark
target spec, written in TLX. It runs layers 1-60 of decode steps of 1 to 16 running requests as
one persistent launch each: q | k | v | gate, the KV write and attention, o_proj and its TP
all-reduce, the residual gate, router and top-8, the pooler, the MXFP4 experts, the unpooler and
the FFN boundary. Layers 0 and 61 (bf16 experts), prefill and batches of more than 16 requests
run SGLang's own code. Its kernels, and the MXFP4 expert layout `experts.py` prepares for them,
are based on TokenSpeed's Gluon monokernel for Muse Spark (MIT, see `kernels/README.md`).

| | |
| --- | --- |
| Model | `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` |
| GPU | gfx950 (MI350X, MI355X) |
| Parallelism | TP8, EP8 (the kernels slice the experts MoE TP8 at the first forward) |
| Widths | 1, 2, 4, 8 and 16 rows; 3, 5-7 and 9-15 requests replay the next width's graph with padded rows; a DFlash2 verify of 8 rows a request, for one or two requests |
| KV cache | `--kv-cache-dtype fp8_e4m3 --page-size 16` (or bf16 in 64-key pages), aiter backend |
| Compiles | every width at startup, none while serving (a serve-time compile is logged as an error) |
| Triton | one with TLX: fbtriton, or upstream Triton with uTLX (triton-ext) |

## Enable

The default Muse Spark monokernel is unchanged: FlyDSL (`muse_spark/spec.py`). The TLX
implementation runs only when both are set:

- `SGLANG_AMD_MONO_MUSE_IMPL=tlx`, the explicit switch: `flydsl` (the default, also when unset)
  or `tlx`; any other value is an error at startup;
- `--enable-amd-monokernel`.

The DFlash2 draft spec is the same for both implementations. Without TLX in the server's
Triton the spec refuses the setup and names the reason at startup.

| file | contents |
| --- | --- |
| `spec.py` | the `MonoSpec`, its refusal reasons and the forward (the FlyDSL spec's `_Built` over this runner) |
| `runner.py` | buffers, peer mailboxes, the expert-slice build, compiles and launches of one rank |
| `pack.py` | the dense weights packed for the launch |
| `experts.py` | each rank's TP8 slices of every expert, in the kernels' MXFP4 layout |
| `check.py` | check mode's ULP counts (`SGLANG_AMD_MONO_CHECK=1`) |
| `kernels/` | the vendored TLX layer kernels (see `kernels/README.md`) |

## Serve

```bash
SGLANG_USE_AITER=1 SGLANG_USE_AITER_UNIFIED_ATTN=1 MUSE_MOE_BACKEND=flydsl \
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  SGLANG_AMD_MONO_MUSE_IMPL=tlx \
python3 -m sglang.launch_server \
  --model-path amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  --tp-size 8 --ep-size 8 --attention-backend aiter --page-size 16 --kv-cache-dtype fp8_e4m3 \
  --context-length 32768 --mem-fraction-static 0.72 --max-running-requests 128 \
  --swa-full-tokens-ratio 0.2 --prefill-decode-interval 20 --scheduler-recv-interval 20 \
  --tokenizer-worker-num 4 --reasoning-parser muse --tool-call-parser muse \
  --admin-api-key "$ADMIN_KEY" \
  --enable-amd-monokernel
```

The baseline is the same command without `SGLANG_AMD_MONO_MUSE_IMPL=tlx` and
`--enable-amd-monokernel`. Both use `--mem-fraction-static 0.72`, because the expert slices
(47.8 GiB a rank) live outside the static fraction. This setup differs from the cookbook's
MI355X recipe (TP4, DFlash2): the TLX launches serve TP8 plain decode, no speculative decoding.
The startup log names every reason when a setup is refused. A run in check mode
(`SGLANG_AMD_MONO_CHECK=1`, eager) compares each kernel layer with SGLang's. The serving test
(`test/e2e/test_muse_spark_tlx_server.py`, run by hand: the checkpoint is not on the CI nodes)
launches this command.

### On Meta's TLX SGLang stack

The same package also serves on Meta's stack: SGLang `zztbit/sglang` branch `muse-fbtriton-tlx`
in the image its run kit builds (`benchmark/muse_fbtriton_tlx/`; SGLang c8749c00, fbtriton
0e44fb48), with the package installed into it (`pip install --no-deps -e .`). That kit's
`serve.sh` (559294a7) adds 11 `SGLANG_TLX_*` switches to the command above, all `=1`:
`SGLANG_TLX_MOE_A16W4`, `SGLANG_TLX_MOE_FRONT`, `SGLANG_TLX_ROUTER_GEMM`,
`SGLANG_TLX_PREFILL_ATTN`, `SGLANG_TLX_PAGED_DECODE`, `SGLANG_TLX_QKV`, `SGLANG_TLX_QK_NORM_ROPE`,
`SGLANG_TLX_RMSNORM_GATE`, `SGLANG_TLX_NORM_RESIDUAL_NORM`, `SGLANG_TLX_MM`,
`SGLANG_TLX_ALL_REDUCE`. They select Meta's kernels for the steps the monokernel does not run.
Upstream SGLang has none of them. The runner reads only `SGLANG_TLX_MOE_A16W4`, as Meta's
`tlx_ops` does: when it is on, SGLang's MoE reads the stored MXFP4 experts, so they stay on the
device.

## Reproduce

Speed: the random 8K-in / 1K-out workload, 4C timed requests after 4C warm-up requests at
concurrency C, cache flushed, after one untimed run of the same requests (it keeps SGLang's own
serve-time compiles out of the numbers). Run each arm three times and report the median TPOT.

```bash
SGLANG_ADMIN_API_KEY="$ADMIN_KEY" python3 -m sglang.benchmark.serving --backend sglang \
  --host 127.0.0.1 --port 30000 --dataset-name random \
  --random-input-len 8192 --random-output-len 1024 --random-range-ratio 0.8 \
  --num-prompts $((4 * C)) --warmup-requests $((4 * C)) --max-concurrency $C \
  --seed 1 --flush-cache
```

Accuracy: [sgl-eval](https://github.com/sgl-project/sgl-eval) 0.1.3, from its own virtualenv,
with the model's recommended sampling. The chat template reads `reasoning_effort`. Use
`--num-threads C` at concurrency C.

```bash
sgl-eval run gsm8k --base-url http://127.0.0.1:30000/v1 \
  --model amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  --num-examples 200 --num-threads 8 --temperature 1.0 --top-p 1.0 --seed 42 \
  --chat-template-kwarg reasoning_effort=xhigh --max-tokens 30000
```

## Results

### Upstream SGLang

SGLang 9e29fd26 in the sgl-amd-mono CI image (`rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261204`,
Triton b7ddcf86 with uTLX), against stock SGLang on the same image and flags. Plain decode, no
speculative decoding, 8 GPUs, the workload above. Median TPOT in ms, median of 3 runs.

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

### Meta's TLX stack (not comparable with upstream)

Measured on Meta's stack only (above): every number here has Meta's 11 TLX switches on in both
arms, so it says nothing about upstream SGLang. Plain decode, no speculative decoding, 8 x MI350X,
`--mem-fraction-static 0.72` in both arms, FP8 KV cache, the workload above. Median TPOT in ms,
median of 3 runs; the monokernel arm runs this branch's kernels.

| concurrency | Meta TLX TPOT | + TLX monokernel TPOT | TPOT change |
| --- | --- | --- | --- |
| 1 | 8.56 | 3.81 | -55.5% |
| 2 | 10.22 | 4.54 | -55.6% |
| 4 | 11.54 | 5.96 | -48.4% |
| 8 | 14.27 | 8.83 | -38.1% |
| 16 | 18.72 | 16.58 | -11.4% |

The c=8 monokernel point had no untimed run before it; the others did. GSM8K (sgl-eval 0.1.3, 200
examples, the settings above), Meta TLX vs + TLX monokernel: 0.980 vs 0.990 at c=1, 0.980 vs
1.000 at c=8, 0.980 vs 0.985 at c=16.

## Known limits

- **KV capacity.** The stored MXFP4 experts wait in host memory until the first forward, and
  the KV cache holds 93% of the baseline's tokens; the other 7% goes to the dense packs. On
  Meta's stack with `SGLANG_TLX_MOE_A16W4=1`, SGLang keeps them on the device and the KV cache
  holds 67-68% of the baseline's.
- **Batch size.** Batches of more than 16 requests run SGLang's own forward.
- **Expert precision.** The monokernel's experts are A4W4 (MXFP4 activations).
- **DFlash2 verify is slower than the default.** In the default FlyDSL monokernel's own setting
  (DFlash2 speculative verify, 8 draft tokens), the TLX monokernel takes a verify of one request
  (8 rows) and runs it slower: TPOT 1.07 vs 0.81 ms (MI350X) and 0.92 vs 0.70 ms (MI355X). A
  verify of two requests runs SGLang's own forward. Use the default for DFlash2.
