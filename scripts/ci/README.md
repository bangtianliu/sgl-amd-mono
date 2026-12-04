# AMD CI

Three rules name everything the AMD CI runs.

**1. A job is one model.** A red job is that model's own problem.

| Workflow | Jobs |
| --- | --- |
| CPU Tests (`cpu-tests.yml`, every push) | `unit-tests (CPU)` |
| PR Test (AMD) (`pr-test-amd.yml`, the `run-ci` label) | `gate`, `plan`, `test (common)`, `test (<model>)`, `report` |
| Nightly (AMD) (`nightly-amd.yml`) | `plan`, `nightly (common)`, `nightly (<model>)`, `report`; on Saturdays `weekly (...)` |

**2. A job runs checks, and there are seven.** A check has the same name in the job
log, the report, `result.json` and the log files (`CHECKS` in `models.py`).

| Check | Runs |
| --- | --- |
| `unit-tests` | `pytest test/unit`: the Python logic (contract, specs, forward drift, digests) |
| `kernel-tests` | the job's kernel test files (`kernel_tests` in `models.py`; `COMMON_KERNEL_TESTS` in `common`) |
| `kernel-speed` | the kernel timing scripts (`microbench`); shown, not judged |
| `server-startup` | the server with the monokernels on: it starts, logs its routing lines and answers 8 requests |
| `server-tests` | the model's `test/e2e/test_*_server.py` (`e2e_tests`) |
| `server-speed` | median TPOT of a fixed-length load (InferenceX 8k/1k) at every `concurrency` of the model (a loss gates at its `gate_concurrency`): a PR against its base, main against monokernels off |
| `server-accuracy` | sgl-eval (GSM8K; GPQA too with `run-ci-extra`; every benchmark weekly), monokernels on against off |

The nightly and weekly run two more, on the sgl-amd-mono commit baked into the
SGLang image (what a user of that image runs): `image-baked-mono-contract-test` (in `common`) and `image-baked-mono-server-startup` (in
a model's job).

**3. One table says which checks a job runs.**

| Job | unit-tests | kernel-tests | kernel-speed | server-startup | server-tests | server-speed | server-accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `unit-tests (CPU)`, every push | ✓ | | | | | | |
| `common` in a PR | | ✓ | | | | | |
| `common` in the nightly and weekly | ✓ | ✓ | | | | | |
| PR: only the model's tests changed | | ✓ | ✓ | ✓ | ✓ | | |
| PR: shared code changed, or code in more than 3 models | | ✓ | ✓ | ✓ | ✓ | ✓ | |
| PR: the model's own code changed | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| nightly | | ✓ | ✓ | ✓ | ✓ | | |
| weekly | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

- `unit-tests` runs once in each kind of run. A PR: on the CPU job, on every push,
  with no label, against the SGLang and AITER sources of the newest ROCm image
  (AITER's Python sources on the path, nothing built: most modules import it,
  none of these tests runs a kernel). The nightly and weekly: in `common`, in the
  real image on a GPU node, which is the complete run. A test that needs a GPU or
  a ROCm install at import time cannot run on the CPU job: it is excused there,
  and the nightly's `common` is the first to run it.
- A model's job runs them in this order: `[image-baked-mono-server-startup →] server-startup →
  server-tests → kernel-tests → kernel-speed → [server-speed → server-accuracy]`.
- A PR test stops at its first failed check: the checks after it are not run (⏭️),
  and `server-tests` runs with `pytest -x`. The nightly and weekly run every check,
  without `-x`.
- `kernel-tests` sweeps every width in the weekly run only; the others run the
  widths each test picks as representative (`MONO_CI_QUICK_KERNELS=1`).
- `scope.py` (PR) and `models.py nightly|weekly` write each job's list;
  `run_model.py --checks` runs it; `report.py` prints one check table a job, one
  row a check. A check that is not in a job's list is not in its table: in the PR
  comment, a sentence under the job's title says why.

## The structure

```
PR CI
├─ unit-tests (CPU)          every push, no label
│    └─ unit-tests ..................... test/unit/*
└─ with the run-ci label, on the GPU nodes
   ├─ test (common)          shared code
   │    └─ kernel-tests ................ test/kernels/test_guard_*.py, test_compiled_dispatch.py
   └─ test (<model>)         one per model the PR touches; stops at the first failed check
        ├─ server-startup .............. no test file: start the server, 8 requests
        ├─ server-tests ................ test/e2e/test_<model>_server.py
        ├─ kernel-tests ................ test/kernels/test_<model>_*.py
        ├─ kernel-speed ................ test/kernels/<model>/ timing scripts
        ├─ server-speed ................ no test file: load test against the base branch (code changed)
        └─ server-accuracy ............. no test file: GSM8K, monokernels on vs off (the model's own code changed)

Nightly CI                   main + the newest SGLang image; a failed check stops nothing
├─ nightly (common)
│    ├─ image-baked-mono-contract-test . test/unit/test_contract.py of the sgl-amd-mono in the image
│    ├─ unit-tests ..................... test/unit/*
│    └─ kernel-tests ................... the shared-code kernel tests
└─ nightly (<model>)         deepseek_v41, glm53, qwen38_flash_next
     ├─ image-baked-mono-server-startup  the server on the sgl-amd-mono in the image
     ├─ server-startup
     ├─ server-tests ................... test/e2e/test_<model>_server.py
     ├─ kernel-tests ................... test/kernels/test_<model>_*.py
     └─ kernel-speed

Weekly CI (Saturdays) = nightly + the models marked weekly + server-speed + server-accuracy
```

| Test folder | Check | Job |
| --- | --- | --- |
| `test/unit` | `unit-tests` | PR: `unit-tests (CPU)`; nightly and weekly: `common` |
| `test/kernels` | `kernel-tests`, `kernel-speed` | `common` (the 3 shared-code files) and each model's job |
| `test/e2e` | `server-tests` | each model's job |
| none | `server-startup`, `server-speed`, `server-accuracy` | each model's job |

## Running it

- **PR test**: add the `run-ci` label to the PR. The label stays, and every later
  push to the PR runs the test again (cancelling the run on the previous head)
  until a maintainer removes it. Only people with triage access or more can add a
  label, so read a fork PR's code before labelling it, and remove the label if a
  later push needs a second look. Until then each push sets `AMD PR test` to failed
  ("Not run"), from a GitHub-hosted runner, so a PR cannot merge without the test
  once the branch rules require it. Adding the label starts a new run; re-running a
  "Not run" one does not test (the runners check the labels the run started with).
- `run-ci-extra` runs the same and adds GPQA to `server-accuracy` (or tick `extra`
  when running the workflow by hand). GSM8K's short answers cannot show a loss at
  long context; GPQA's long ones can. Use it for a PR that touches attention, the
  KV cache or long sequences.
- Or run the workflow (Actions, "PR Test (AMD)", "Run workflow") with the PR number.
  `models` runs the named models instead of the PR's scope, each with every check;
  `image` pins the SGLang image.
- **Nightly**: Sunday to Friday, on main and the newest SGLang ROCm image: `common`
  and the models marked `nightly` in `models.py` (DeepSeek-V4.1-Flash, GLM-5.3,
  Qwen3.8-Flash-Next). It does not run `server-speed` or `server-accuracy`:
  those run on every PR that changes a model, so between PRs only the SGLang image
  changes, and the other checks catch that the day it does. Run by hand, `models` picks the models
  (list `common` for `unit-tests`, the common `kernel-tests` and
  `image-baked-mono-contract-test`), and `speed` and
  `accuracy` add those two checks. A run from a branch other than `main` has its
  own concurrency group: it waits for the runners, never cancels a scheduled
  nightly waiting to start, nor is cancelled by one.
- **Weekly**: Saturdays, the nightly's models and those marked `weekly`
  (GLM-5.3-Flash, Qwen3.5-397B-A17B, Qwen3.8-2.4T-A95B, Kimi-K3.1, Muse-Spark,
  MiniMax-M3.1-Flash),
  with every check and every benchmark, monokernels on and off. Its off results are
  the reference the nightly and the PR test read until the next one. A run of the
  nightly workflow with `weekly` ticked writes that reference too, from whichever
  branch it runs, so tick it on `main` only. The deprecated DeepSeek-V4-Pro and
  Kimi-K3 run only when dispatched with `models`.

The PR test sets the `AMD PR test` status on the PR's head commit and keeps one PR
comment up to date with the report. Each job's logs are in the run's
`mono-ci-<model>` artifact, named after the check (`server-tests.log`,
`kernel-tests.xml`, `server-speed-on.log`, `server-accuracy-on-gsm8k.log`), next to
`result.json`, whose `checks`
has each check's state, detail and seconds, and `versions` what the job ran on:
the image, the node, the commits of SGLang, sgl-amd-mono (the PR's or main's, its
base, the one baked into the image) and AITER, and the versions of AITER, FlyDSL,
torch, triton, transformers, Python and ROCm (`?` for one it cannot read). The job
log prints them before its checks and the report shows them above each job's
table, so a red run can be compared with a green one. The nightly writes its report to the
run's summary.

The PR test's GPU jobs share the two runners with the nightly and with each
other, so a run can wait hours for one. While it waits or runs, its pending
status says where it stands: `Waiting for a GPU runner: ~N jobs ahead. Will run
...`, then `3/14 done; running <model>; 9 waiting, ~N jobs ahead`. The plan job
sets it, and `queue-status.yml` (every 10 minutes, `queue_status.py`) keeps it
current until the report sets the result. "Ahead" counts the GPU jobs running now
and those queued by older runs; GitHub does not promise to hand queued jobs out
oldest first, so it is an estimate.

The same scheduled pass cancels the scheduled nightly run when a GPU job of it has
waited for a runner more than 12 hours (`NIGHTLY_MAX_QUEUE_HOURS` in
`queue_status.py`) and none of its GPU jobs is running: the nightly's jobs take
about 4.5 GPU hours, so it should end the day it starts, and the next one tests a
newer image. GitHub cancels a whole run, so it waits for a running job to end
rather than kill it. A nightly dispatched by hand and the weekly run are never
cancelled this way.

## The PR test

The CPU job and the GPU jobs are two workflows. `cpu-tests.yml` runs
`unit-tests (CPU)` on every push to a PR, with no label (a `pull_request` run: no
secret, a read-only token; a first-time contributor's run waits for a maintainer's
approval in the Actions tab). It tests against what is inside the newest ROCm
image: its SGLang commit (`image_sglang.py`; `SGLANG_FALLBACK_REF` if Docker Hub
cannot be read), the AITER commit that SGLang's `docker/rocm.Dockerfile` builds,
and the FlyDSL version that AITER pins. Its torch is the version SGLang's metadata
pins, not the image's ROCm build. The job fails when AITER's sources do not import.

The PR test does not wait for it. Each GPU job looks once, as it starts, at the
`unit-tests (CPU)` check of the PR's head (`cpu_result.py`): if it has already
failed, the job stops before it takes a node and says so. Any other state (passed,
still running, waiting for approval, no run) lets the job run, so a PR's status
is both checks: `unit-tests (CPU)` and `AMD PR test`.

The GPU jobs start one after another, so a PR that breaks something fails without
holding both GPU runners for hours:

1. `test (common)` runs the common `kernel-tests`, less the TP4 fault sweep
   (`PR_COMMON_KERNEL_DESELECT`, ~9 minutes), which the nightly runs. A cluster
   job of `common` that never ran (Slurm, the node) does not stop the models: the
   job fails, and the model jobs still run.
2. `test (<model>)`, one job a model. GitHub queues them when `common` ends, so on
   a busy day they wait behind jobs queued in the meantime.

### Which models

`scope.py` maps a PR's changed files to models (`models.py`) and gives each its
checks (the table above). The PR test runs only the models InferenceX still
benchmarks (the "default" models of
<https://inferencex.semianalysis.com/infx/inference>). An entry with `"pr": False`
is not in it: a model InferenceX lists as deprecated (DeepSeek-V4-Pro,
Kimi-K3), one InferenceX does not benchmark (Qwen3.8-2.4T-A95B) or one whose
checkpoint is not on the CI nodes. A dispatch with
`models` still runs it, and the weekly run runs those it lists. Of the others:

- a model whose own package code (`sgl_amd_mono/<pkg>/`) changed runs every check;
- a change to `sgl_amd_mono/common/`, `sgl_amd_mono/__init__.py` or
  `pyproject.toml` runs every model, with `server-speed` and no
  `server-accuracy`;
- so does each model of a PR whose package code changes in more than
  `MAX_MODELS_MEASURED` (3) models, such as a refactor or an API move across
  packages: `server-accuracy` on every model would hold both GPU runners for most
  of a day. To run it on such a PR anyway, run the workflow by hand with `models`;
- a model whose tests changed (`test/...`) but not its package code runs neither:
  the served kernels are the base branch's;
- every PR runs `common`, before any model.

### Sides

Every server is the model's recipe under `test/e2e`, from the PR. `run_model.py`
installs each checkout in turn over the image's sgl-amd-mono and serves it on
these sides:

- **base**: the PR's merge-base with its base branch, monokernels on (PR test
  only), so the comparison is the PR's own diff. `kernel-speed` times the base too
  when the job measures `server-speed`;
- **on**: the PR (main in the nightly and weekly), monokernels on;
- **off**: the same build, monokernels off (SGLang's own path). It does not
  depend on the package, so the weekly run's off result for the model's recipe is
  kept as the **monokernel-off reference** (`monokernel_off_ref`): the PR test and
  the nightly compare their on scores against it until the next weekly run. The PR
  test runs the off side itself only when the reference has no entry yet, and
  never writes the reference; the nightly does not run it. The reference is on
  shared storage (`$CI_SHARED_DIR/monokernel_off_ref`), since a job can land on
  either node, and the container mounts it directly: writable in the weekly run
  only, read-only in the PR test and the nightly. The weekly run hands the files
  it writes to the directory's owner (the runner account).

`server-speed` is `sglang.benchmark.serving`: random 8k in / 1k out, range ratio
0.8, 10 prompts a slot, each timed pass after an untimed pass of the same load and
a radix-cache flush (`/flush_cache`). The report keeps median TPOT (p50), which
gates, and output throughput, which warns on a loss over 5% at a covered
concurrency; the other serving metrics swing too much with the monokernels to
judge on. With the monokernels on, `server-accuracy` sends no more requests at
once than the launches cover (`gate_concurrency`): a wider step takes SGLang's own
path, and its score would not be the kernels'.

The CI's scripts and `models.py` come from the base branch, so a model package
that `models.py` there does not list (a model new in the PR) is not run: the
report warns ("New model") and the author gives its results by hand until its
entry merges. A model whose entry merged before its package has no base package:
its `server-speed` is compared against the off side.

## The gate

The PR test's status fails when a check fails:

- `unit-tests (CPU)`: a unit test fails that does not fail the same way on the
  PR's merge-base. `cpu_tests.py` runs `test/unit` on both: a failure the base has
  too, with the same message (paths and addresses masked), is the base branch's and
  is named, not failed; a PR that makes a failing test fail differently (a new
  hash in a drift test, a worse value) is held to it. A test that fails only for
  want of a GPU or a ROCm install is named and left to the nightly's `common`;
- `kernel-tests`, `server-tests` (and `unit-tests` in the nightly and weekly): a
  test fails, or the run does not finish;
- `server-startup`: the server does not start, a request fails, or it logs no
  routing (every step ran SGLang's own path);
- `kernel-speed`: a timing script of the PR exits non-zero;
- `server-speed`: median TPOT is more than 5% worse than the base side at a covered
  concurrency (`gate_concurrency`; `PERF_LOSS`: a single run of the same code moves
  ~3.5%), the PR's speed test fails at any concurrency, or it has no result at a
  covered one; a loss at the model's other concurrencies is a warning, and so is
  a base side without a result. Every run of `server-speed` measures the
  model's whole `concurrency` list, so the report shows a [Perf] PR's gain where
  it is, often outside the gate list;
- `server-accuracy`: GSM8K (and GPQA, with `run-ci-extra`) loses significantly with
  the monokernels on: of the questions the on and off runs answer differently, the
  on run gets more wrong, and an exact one-sided McNemar test gives p < 0.05;
- a check raised an error, the job ended before its checks finished, or a job
  never started because `test (common)` failed or the CPU unit tests had;
- the PR changes existing lines of `.github/CODEOWNERS` (a new model's added
  owner line is a warning for the reviewer).

Before the nightly or weekly run installs main, the two image-baked-mono checks test the
image's own copy (`/sgl-workspace/sgl-amd-mono`): `image-baked-mono-contract-test` runs its
`test/unit/test_contract.py`, and `image-baked-mono-server-startup`, when that commit
serves the model, its server with the monokernels on. A change in SGLang that the
image's commit does not follow, such as a field added to an op, fails them the day
the image picks it up.

The nightly and weekly fail the same way on their checks. A nightly dispatched
with `accuracy` holds each on score to the model's `baseline` in `models.py`:
GSM8K below it fails, the other benchmarks warn. A benchmark without a baseline is
compared with the monokernel-off reference instead. Each weekly report suggests
baselines (the off score less the benchmark's margin) to copy into `models.py`.
The weekly run gates on GSM8K's on and off test like the PR test; GPQA, AIME26
and MMMU-Pro have too few questions to gate on, so a score more than its `warn`
margin below the off run's is a warning, as is a slowdown with the monokernels on.

Warnings do not fail it: a model without a checkpoint on the CI nodes, a GPU the
nodes do not have, a model whose SGLang support has not merged (`blocked`), a
benchmark the CI cannot run yet, a model package without a `README.md` (Doc), or
a model package `models.py` does not list yet (New model).
Until the CI covers a check, the author runs it and gives the results in the PR,
and the reviewer verifies them. OCRBench and LiveCodeBench are not in the CI yet
(sgl-eval does not run them); SWE-bench Verified stays with the author.

## Infrastructure

- Nodes: two MI355X nodes of a Slurm cluster, kept for this CI. Other CI shares
  their partition, so `slurm_launch.sh` keeps its jobs off the other nodes. That
  `SLURM_EXCLUDE` list is the only place that decides which nodes the CI uses
  (it is in this repo, so every change to it is reviewed here); nothing else
  names a node. A node added to the partition later is not excluded until it is
  added to that list; a node feature or reservation for the CI's two nodes would
  remove that step.
- Runners: two, label `sgl-amd-mono-mi355x` (`runner.sh`), on a cluster host
  that can submit jobs to the partition (a login node or a runner VM; today
  `crs-m2m-cpu-spur-arc-016`, account `z1_sglangci`). A runner takes one job at a
  time and each job takes a whole node, whichever of the two is free, so the two
  nodes run two models at once and never two jobs on one node. The runner's
  `.env` holds no node setting.
- Job-start hook: the repository is public, so a PR could add a workflow of its
  own that names the runners' label. `job_started_hook.sh`, which `runner.sh`
  copies next to the runners and sets as their `ACTIONS_RUNNER_HOOK_JOB_STARTED`,
  refuses every job but `pr-test-amd.yml` and `nightly-amd.yml` as main has them,
  on their own events (a dispatch may run from any branch), and a PR test of a PR
  without `run-ci` or `run-ci-extra`.
  After changing it, `bash runner.sh hook` on the runner host puts the new copy in
  place (the runners read it at each job; no restart). Each verdict in a job's
  log ends with `(hook <hash>)`, the copy's git blob hash: when it differs from
  `git ls-tree origin/main scripts/ci/job_started_hook.sh`, the runners have an
  old copy.
- `slurm_launch.sh` (on the runner) submits `slurm_job.sh` as a whole-node job,
  streams its log and collects its results; `slurm_job.sh` (on the node) fetches
  the PR and base commits onto node-local disk, starts the SGLang ROCm container
  and runs `run_model.py` in it. The CI scripts come from the base branch; only
  the package and its tests come from the PR.
- Image: the newest `rocm/sgl-dev:v*-rocm10-mi35x-YYYYMMDD`, unless the run pins one.
- Checkpoints: under `$CI_MODEL_ROOT` on shared storage (`paths` in `models.py`).
  Shared storage reads too slowly to load servers from, so a job first mirrors its
  model's checkpoints to the node's local disk (once; again when the source's
  config or index changes) and the container sees the mirror at the same paths.
  `CI_STAGE_ONLY=1` makes a job only fill the mirror; with `CI_MODEL=all` it fills
  it with every checkpoint the library supports (`CHECKPOINTS` in `models.py`). A
  checkpoint kept elsewhere on the cluster is listed in the runner account's
  `~/.sgl_amd_mono_ci/checkpoint_sources`, one `<path in models.py> <where it is>`
  a line. A checkpoint on no shared storage has to be downloaded by hand straight
  into each node's mirror (`$CI_NODE_SCRATCH/models/<path in models.py>`); the job
  then uses it as it is (it has no source to re-check it against).
- GPQA is a gated dataset: the job fills its cache with the token in
  `~/.sgl_amd_mono_ci/hf_token` on the runner account, before any PR code runs.

## Adding a model

Add an entry to `MODELS` in `models.py`: its packages, the server (a recipe module
under `test/e2e` and its argument list), the checkpoint paths on the CI nodes, its
kernel and server tests, timing scripts, accuracy benchmarks and concurrencies
(`gate_concurrency`: the ones its launches cover). The top of `models.py` says
which check each field feeds.

## Testing the CI's scripts

`python3 -m pytest scripts/ci/test_ci.py` checks the rule table and the names with
the GPU work mocked. `unit-tests (CPU)` runs it on every push.

## Trial runs

`MONO_CI_NUM_EXAMPLES` (examples a benchmark) and `MONO_CI_CONCURRENCY`
(comma-separated) shorten a run of the CI itself. With `MONO_CI_NUM_EXAMPLES`,
such a run neither reads nor writes the monokernel-off reference.
