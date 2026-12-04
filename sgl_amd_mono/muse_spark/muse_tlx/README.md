# Muse Spark TLX decode monokernel on gfx950

`sgl_amd_mono/muse_spark/muse_tlx/` is an alternative, opt-in implementation of the Muse Spark
target spec, written in TLX. It is for serving Muse Spark decode on Meta's TLX SGLang stack
(below), where it runs layers 1-60 of decode steps of 1 to 8 running requests as one persistent
launch each: q | k | v | gate, the KV write and attention, o_proj and its TP all-reduce, the
residual gate, router and top-8, the pooler, the MXFP4 experts, the unpooler and the FFN
boundary. Layers 0 and 61 (bf16 experts), prefill and batches of more than 8 requests run
SGLang's own code. Its kernels, and the MXFP4 expert layout `experts.py` prepares for them, are
based on TokenSpeed's Gluon monokernel for Muse Spark (MIT, see `kernels/README.md`).

| | |
| --- | --- |
| Model | `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` |
| GPU | gfx950, validated on MI350X |
| Parallelism | TP8, EP8 (the kernels slice the experts MoE TP8 at the first forward) |
| Widths | 1, 2, 4, 8 rows; 3 and 5-7 requests replay the next width's graph with padded rows |
| KV cache | `--kv-cache-dtype fp8_e4m3 --page-size 16` (or bf16 in 64-key pages), aiter backend |
| Compiles | every width at startup, none while serving (a serve-time compile is logged as an error) |

## Enable

The default Muse Spark monokernel is unchanged: FlyDSL (`muse_spark/spec.py`). The TLX
implementation runs only when both are set:

- `SGLANG_AMD_MONO_MUSE_IMPL=tlx`, the explicit switch: `flydsl` (the default, also when unset)
  or `tlx`; any other value is an error at startup;
- `--enable-amd-monokernel`.

The DFlash2 draft spec is the same for both implementations.

| file | contents |
| --- | --- |
| `spec.py` | the `MonoSpec`, its refusal reasons and the forward (the FlyDSL spec's `_Built` over this runner) |
| `runner.py` | buffers, peer mailboxes, the expert-slice build, compiles and launches of one rank |
| `pack.py` | the dense weights packed for the launch |
| `experts.py` | each rank's TP8 slices of every expert, in the kernels' MXFP4 layout |
| `check.py` | check mode's ULP counts (`SGLANG_AMD_MONO_CHECK=1`) |
| `kernels/` | the vendored TLX layer kernels (see `kernels/README.md`) |

## Stack

- SGLang: `zztbit/sglang` branch `muse-fbtriton-tlx`, the image its run kit builds
  (`benchmark/muse_fbtriton_tlx/`; SGLang at c8749c00, fbtriton 0e44fb48). Server flags and
  `SGLANG_TLX_*` switches from that kit's `serve.sh` at 559294a7.
- This package, installed into that image: `pip install --no-deps -e .`.
- Meta's 11 TLX switches, all `=1`: `SGLANG_TLX_MOE_A16W4`, `SGLANG_TLX_MOE_FRONT`,
  `SGLANG_TLX_ROUTER_GEMM`, `SGLANG_TLX_PREFILL_ATTN`, `SGLANG_TLX_PAGED_DECODE`,
  `SGLANG_TLX_QKV`, `SGLANG_TLX_QK_NORM_ROPE`, `SGLANG_TLX_RMSNORM_GATE`,
  `SGLANG_TLX_NORM_RESIDUAL_NORM`, `SGLANG_TLX_MM`, `SGLANG_TLX_ALL_REDUCE`. They select
  Meta's kernels for the steps the monokernel does not run. The monokernel reads only
  `SGLANG_TLX_MOE_A16W4`: when it is on, SGLang's MoE reads the stored MXFP4 experts, so they
  stay on the device.

## Serve

```bash
TLX_SWITCHES="SGLANG_TLX_MOE_A16W4=1 SGLANG_TLX_MOE_FRONT=1 SGLANG_TLX_ROUTER_GEMM=1 \
  SGLANG_TLX_PREFILL_ATTN=1 SGLANG_TLX_PAGED_DECODE=1 SGLANG_TLX_QKV=1 SGLANG_TLX_QK_NORM_ROPE=1 \
  SGLANG_TLX_RMSNORM_GATE=1 SGLANG_TLX_NORM_RESIDUAL_NORM=1 SGLANG_TLX_MM=1 SGLANG_TLX_ALL_REDUCE=1"

env $TLX_SWITCHES \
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
MI355X recipe (DFlash2, `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106`): it is Meta's TLX
kit, plain decode, no speculative decoding. The startup log names every reason when a
setup is refused. A run in check mode (`SGLANG_AMD_MONO_CHECK=1`, eager) compares each
kernel layer with SGLang's.

## Reproduce

Speed: the random 8K-in / 1K-out workload, 4C timed requests after 4C warm-up requests at
concurrency C, cache flushed. Run each arm three times and report the median TPOT.

```bash
SGLANG_ADMIN_API_KEY="$ADMIN_KEY" python3 -m sglang.benchmark.serving --backend sglang \
  --host 127.0.0.1 --port 30000 --dataset-name random \
  --random-input-len 8192 --random-output-len 1024 --random-range-ratio 0.8 \
  --num-prompts $((4 * C)) --warmup-requests $((4 * C)) --max-concurrency $C \
  --seed 1 --flush-cache
```

Accuracy: [sgl-eval](https://github.com/sgl-project/sgl-eval) 0.1.3, from its own virtualenv,
with the model's recommended sampling. The chat template reads `reasoning_effort`. Use
`--num-threads 1` for c=1 and `--num-threads 8` for c=8.

```bash
sgl-eval run gsm8k --base-url http://127.0.0.1:30000/v1 \
  --model amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  --num-examples 200 --num-threads 8 --temperature 1.0 --top-p 1.0 --seed 42 \
  --chat-template-kwarg reasoning_effort=xhigh --max-tokens 30000
```

## Results

Against Meta's TLX stack alone: plain decode, no speculative decoding. 8 x MI350X, Meta's 11
TLX switches on in both arms, `--mem-fraction-static 0.72` in both arms, FP8 KV cache, the
random 8K-in / 1K-out workload above. Median TPOT in ms and output tok/s per GPU, median of
3 runs.

| concurrency | Meta TLX TPOT | + TLX monokernel TPOT | TPOT change | Meta TLX tok/s/GPU | + TLX monokernel tok/s/GPU |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.46 | 3.81 | -55.0% | 14.4 | 30.9 |
| 2 | 10.31 | 4.54 | -56.0% | 22.8 | 49.9 |
| 4 | 11.70 | 6.04 | -48.4% | 40.6 | 73.2 |
| 8 | 14.31 | 8.83 | -38.3% | 63.6 | 103.1 |

GSM8K (sgl-eval 0.1.3, 200 examples, the settings above):

| concurrency | Meta TLX | + TLX monokernel |
| --- | --- | --- |
| 1 | 0.980 | 0.985 (earlier build) |
| 8 | 0.980 | 1.000 |

The c=1 monokernel score was measured on an earlier build of these kernels, which ran one
request a launch.

## Known limits

- **KV capacity.** With `SGLANG_TLX_MOE_A16W4=1`, SGLang keeps a second copy of the experts.
  The monokernel arm's KV cache then holds 68% of the baseline's tokens. Without that switch,
  the stored copy waits in host memory until the first forward, and the KV cache is 93% of
  the baseline's. The other 7% goes to the dense packs.
- **Batch size.** Batches of more than 8 requests run Meta's path.
- **Expert precision.** The monokernel's experts are A4W4 (MXFP4 activations); Meta's are A16W4.
- **Accuracy.** Only GSM8K has been checked, on 200 questions.
- **No comparison with the default.** It has not been compared with the default FlyDSL
  monokernel in that kernel's own setting (DFlash2 speculative verify on SGLang main).
- **Speculative verify not measured.** The spec admits a DFlash2 verify of 8 rows for one
  request, but no served speculative-verify path of the TLX implementation has been measured.
