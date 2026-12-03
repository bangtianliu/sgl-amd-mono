# AMD PR test and nightly

Two workflows run the checks of the PR review guideline on two dedicated MI355X
nodes:

- `pr-test-amd.yml`, the **PR test**: a maintainer starts it. It gates the PR on
  its tests, GSM8K with the monokernels on and off, and speed against the base
  branch.
- `nightly-amd.yml`, the **nightly**: Sunday to Friday, on main and the newest
  SGLang ROCm image, `common` (the unit and common kernel tests) and the models
  marked `nightly` in `models.py` (DeepSeek-V4.1-Flash, GLM-5.3,
  Qwen3.8-Flash-Next). The PR test runs those models, so the nightly runs them at
  the **tests** tier (`nightly_tier`): the pinned sgl-amd-mono's server, their
  kernel and serving tests, and no accuracy benchmark or speed test (`common` runs
  the unit tests and the pinned commit's contract test, once). Every change
  to them is measured by the PR test, so between PRs only the SGLang image changes,
  and these tests catch that the day it does. (A nightly model the PR test does not
  run would run in full: its accuracy benchmarks but the `weekly` ones and the
  speed test, monokernels on, held to its fixed `baseline`.) The other models the
  PR test runs get the image check only weekly. Saturday's
  **weekly** run has every benchmark with the monokernels on and off, for every
  model in full, and the models marked `weekly` too: GLM-5.3-Flash and
  Qwen3.5-397B-A17B (the PR test covers every change to them), and
  Kimi-K3.1, Muse-Spark and MiniMax-M3.1-Flash (their unit, kernel and timing
  tests: none has a checkpoint or launches the CI nodes can serve yet). The
  deprecated DeepSeek-V4-Pro and Kimi-K3 run only when dispatched with `models`.
  The weekly run's off results are the reference the nightly and the PR test read until the next one.
  A run of the nightly workflow with `weekly` ticked writes that reference too,
  from whichever branch it runs, so run it by hand on `main` only. Run by hand
  with `models`, it runs those models at `tier` (default full; `tests` is what the
  nightly runs). A run from a branch other than `main`, `weekly` unticked, waits for
  the runners, not behind the nightly: it has its own concurrency group, so it never
  cancels a scheduled nightly waiting to start, nor is cancelled by one.

## Running it

- Add the `run-ci` label to the PR. The label stays, and every later push to the PR
  runs the test again (cancelling the run on the previous head) until a maintainer
  removes it. Only people with triage access or more can add a label, so read a
  fork PR's code before labelling it, and remove the label if a later push needs a
  second look. Until then each push sets `AMD PR test` to failed ("Not run"), from
  a GitHub-hosted runner, so a PR cannot merge without the test once the branch
  rules require it. Adding the label starts a new run; re-running a "Not run" one
  does not test (the runners check the labels the run started with).
- `run-ci-extra` runs the same and adds GPQA (or tick `extra` when running the
  workflow by hand). GSM8K's short answers cannot show a loss at long context;
  GPQA's long ones can. Use it for a PR that touches attention, the KV cache or
  long sequences.
- Or run the workflow (Actions, "PR Test (AMD)", "Run workflow") with the PR number.
  `models` runs the named models instead of the PR's scope (`common` for the unit
  and common kernel tests); `image` pins the SGLang image.

The run sets the `AMD PR test` status on the PR's head commit and keeps one PR
comment up to date with the report. Each model's logs (servers, benchmarks,
tests) are in the run's `mono-ci-<model>` artifact. The nightly writes its report
to the run's summary.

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

## What runs

### Names

Every mode names the same things the same way, in the jobs, the report and the
artifacts (`result.json` keys, `logs/<name>.log` and `.xml`):

| Kind | Names |
| --- | --- |
| Test run | `unit` (`test/unit`), `kernels` (a model's `kernel_tests`, or `COMMON_KERNEL_TESTS` in `common`), `e2e` (a model's `e2e_tests`) |
| PR stage | `static-checks`, `common-runtime`, `server-check`, `e2e-tests` (runs `e2e`), `kernel-tests` (runs `kernels` and the timing scripts), `accuracy-and-perf` |
| Nightly or weekly step | `pinned`, `kernel-tests`, `e2e-tests`, `on`, `off` (the same functions as the PR stages, run to the end) |
| Job | PR test: `static-checks`, `test (common, full)`, `test (<model>, <tier>)`; nightly and weekly: `nightly (<model>, <tier>)`, `weekly (<model>, full)` |

### Stages

A PR test runs in stages (`PR_STAGES` in `models.py`); each starts only once the
one before it passed, so a PR that breaks something fails in minutes instead of
holding both GPU runners for hours. The report lists a stage an earlier failure
stopped as not run (⏭️).

| Stage | Where | Runs |
| --- | --- | --- |
| `static-checks` | `cpu-tests.yml`, a GitHub-hosted CPU runner | every test under `test/unit` (the SGLang contract, each model's spec logic, the copied-code digests) against the SGLang commit inside the newest ROCm image, the one the GPU stages run on (`image_sglang.py`; `SGLANG_FALLBACK_REF` if Docker Hub cannot be read); a test that also fails on the PR's merge-base, the same way, is the base branch's (`cpu_tests.py`). A test that fails only for want of AITER or a GPU is left to `common-runtime`, which runs it on a GPU node |
| `common-runtime` | the `test (common, full)` job, a CI node | the unit tests again on a GPU node (the base branch's failures excused the same way) and the common kernel tests |
| `server-check` | each model's job | the PR's server with the monokernels on: startup, its routing lines, 8 requests |
| `e2e-tests` | same | `e2e`: the model's serving tests (`test/e2e`: routing, KL against prefill, MTP verify, per-layer numerics, passkey, GSM8K 200, the fault stop last), in one pytest run that stops at the first failure (`-x`); the nightly runs them all |
| `kernel-tests` | same | the model's kernel tests at the PR's widths, and its kernel timing scripts |
| `accuracy-and-perf` | same | the base branch's timing scripts and speed test, then GSM8K on and off (GPQA too with `run-ci-extra`) and the PR's speed test; each speed test runs after an untimed pass of the same load and a radix-cache flush (`/flush_cache`) |

`static-checks` runs on every push to a PR, with no label: `cpu-tests.yml`
triggers on `pull_request` (no secret, a read-only token), and the AMD PR test's
`static-checks` job waits for that run's verdict on the PR's head. A first-time
contributor's run waits for a maintainer's approval in the Actions tab, and so does
the PR test. A model's stages stop at the first that fails; the tests tier stops after
`kernel-tests`. A cluster job of `common` that never ran (Slurm, the node) does not
stop the models: the job fails, and the model jobs still run.

### Which models

`scope.py` maps a PR's changed files to models (`models.py`). The PR test runs
only the models InferenceX still benchmarks (the "default" models of
<https://inferencex.semianalysis.com/infx/inference>). An entry with `"pr": False`
is not in it: a model InferenceX lists as deprecated (DeepSeek-V4-Pro, Kimi-K3,
MiniMax-M3) or one whose checkpoint is not on the CI nodes. A dispatch with
`models` still runs it, and the weekly run runs those it lists. Of the others:

- a model whose own package code (`sgl_amd_mono/<pkg>/`) changed runs the
  **full** tier;
- a change to `sgl_amd_mono/common/`, `sgl_amd_mono/__init__.py` or
  `pyproject.toml` runs every other model's **smoke** tier, and `common`;
- a model whose tests changed (`test/...`) but not its package code runs the
  **tests** tier: its serving and kernel tests, with no base side, speed test or
  accuracy benchmark, since the served kernels are the base branch's;
- every PR runs `common` (`common-runtime`), before any model.
- a PR whose package code changes in more than `FULL_TIER_MAX_MODELS` (3) models,
  such as a refactor or an API move across packages, runs each of them at the
  **smoke** tier instead of the full one, and `common` in full: fourteen full-tier
  jobs would hold both GPU runners for most of a day. The weekly run runs them in
  full; to run a PR in full anyway, run the workflow by hand with `models`.

In a PR test, `common` leaves the TP4 fault sweep of the common kernel tests to the
nightly (`PR_COMMON_KERNEL_DESELECT`, ~9 minutes); the TP2 fault test and the clean
run still run on every PR. GitHub queues the model jobs when `common` ends, so on
a busy day they wait behind jobs queued in the meantime.

A PR's kernel tests run with `MONO_CI_QUICK_KERNELS=1`: a test whose sweep is long
checks representative widths only (DeepSeek-V4.1's K1, K2 and target FFN launch at
both edges and each side of their switch points; GLM-5.3's at the first and last
width of each TP size). The nightly and the weekly run sweep every width.

Every server is the model's recipe under `test/e2e`, from the PR. `run_model.py`
installs each checkout in turn over the image's sgl-amd-mono and serves it on
these sides:

- **base**: the base branch, monokernels on (PR test only);
- **on**: the PR (main in the nightly), monokernels on;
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

| Check | PR test, full tier | PR test, smoke tier | Nightly, tests tier (models the PR test runs) | Nightly, full (a dispatch with `models`) | Weekly |
| --- | --- | --- | --- | --- | --- |
| Tests | `unit` (`test/unit`, in `static-checks` and `common`, on the base branch too), `kernels` (the model's `test/kernels`) and `e2e` (its `test/e2e`, to the first failure) | same | `kernels` (the PR test's widths) and `e2e`; `unit` in `common` | `kernels` and `e2e`; `unit` only if `models` lists `common` | `kernels` and `e2e`; `unit` in `common` |
| Kernel microbenchmark | the model's timing scripts, base and PR | same | main | main | main |
| Accuracy | sgl-eval GSM8K (1319 questions), on and off; GPQA too with `run-ci-extra` | the serving tests' GSM8K and KL bounds | the serving tests' bounds | GSM8K, GPQA Diamond (and MMMU-Pro for vision models), on | every benchmark (AIME26 x4 too), on and off |
| E2E performance | InferenceX fixed length at the model's concurrencies, base and on | the gate concurrencies only | none | on (against the monokernel-off reference) | off and on |
| Scope | the server's startup lines that say which steps the launches serve | same | the serving tests | same | same |

E2E performance is `sglang.benchmark.serving`: random 8k in / 1k out, range
ratio 0.8, 10 prompts a slot. The report keeps median TPOT (p50), which gates, and
output throughput, which warns on a loss over 5% at a covered concurrency; the
other serving metrics swing too much with the monokernels to judge on. With the
monokernels on, the accuracy benchmarks send no more requests at once than the
launches cover (`gate_concurrency`): a wider step takes SGLang's own path, and its
score would not be the kernels'.

The base side is the PR's merge-base with its base branch, so the comparison is
the PR's own diff. The CI's scripts and `models.py` come from the base branch, so
a model package that `models.py` there does not list (a model new in the PR) is
not run: the report warns ("New model") and the author gives its results by hand
until its entry merges. A model whose entry merged before its package has no base
package: its speed is compared against the off side.

## The gate

The PR test's status fails when:

- a test fails, or a serving test, benchmark or server does not finish. A unit
  test that fails on the base branch too (its merge-base, run the same way) with
  the same message (paths and addresses masked) is the base branch's: when every
  unit failure is one, the Tests check warns and names them instead of failing.
  A PR that makes a failing test fail differently (a new hash in a drift test, a
  worse value) is held to it. The two sides are compared only when pytest ran
  every test on both (exit code 0 or 1; a file that does not import stops the
  run early), the base branch installed and its junit XML parsed; otherwise the
  check says why and any failure fails, as in the nightly, which has no base.
  The base run is kept per merge-base and image on shared storage
  (`$CI_SHARED_DIR/base_tests`), so a PR's model jobs, and later PRs on the same
  merge-base, run it once. Each job runs it first, before any of the PR's code
  (`run_model.py --base-tests-only`), and the container reads the kept runs
  read-only, so a PR cannot write a result another PR is held to;
- the monokernel server logs no routing (every step ran SGLang's own path);
- GSM8K (and GPQA, with `run-ci-extra`) loses significantly with the monokernels
  on: of the questions the on and off runs answer differently, the on run gets
  more wrong, and an exact one-sided McNemar test gives p < 0.05;
- median TPOT is more than 5% worse than the base side at a covered concurrency (`PERF_LOSS`: a single run of the same code moves ~3.5%)
  (`gate_concurrency`); at the model's other concurrencies it is a warning;
- a step of the run (base, tests, on, off, e2e, ...) raised an error;
- the PR changes existing lines of `.github/CODEOWNERS` (a new model's added
  owner line is a warning for the reviewer).

Before the nightly or weekly run installs main, it checks the sgl-amd-mono the
SGLang image pins (`/sgl-workspace/sgl-amd-mono`, the commit SGLang's
`rocm.Dockerfile` installs): its `test/unit/test_contract.py` in `common`, and in
each model's job, when the pinned commit serves the model, a server with the
monokernels on answering a few requests. A change in SGLang that the pinned commit does not follow, such as a
field added to an op, fails that check the day the image picks it up.

The nightly fails the same way on tests. For a model it runs in full, it holds each on score to the model's
`baseline` in `models.py`: GSM8K below it fails, the other benchmarks warn. A
benchmark without a baseline is compared with the monokernel-off reference (the
latest weekly off result) instead. Each weekly report suggests baselines (the off
score less the benchmark's margin) to copy into `models.py`. The weekly run gates
on GSM8K's on and off test like the PR test; GPQA, AIME26 and MMMU-Pro have too few questions
to gate on, so a score more than its `warn` margin below the off run's is a
warning, as is a slowdown with the monokernels on.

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
kernel and serving tests, timing scripts, accuracy benchmarks and concurrencies
(`gate_concurrency`: the ones its launches cover).

## Trial runs

`MONO_CI_NUM_EXAMPLES` (examples a benchmark) and `MONO_CI_CONCURRENCY`
(comma-separated) shorten a run of the CI itself. With `MONO_CI_NUM_EXAMPLES`,
such a run neither reads nor writes the monokernel-off reference.
