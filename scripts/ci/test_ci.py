"""Tests of the CI's own logic, with the GPU work mocked: the rule table of
scripts/ci/README.md (which checks each job runs, from scope.py's list to what
run_model.py starts), and that every name is a check's (models.CHECKS).
cpu-tests.yml runs them on every push:

    python3 -m pytest scripts/ci/test_ci.py
"""

import json
import os
import re
import types
from pathlib import Path

import cpu_result
import cpu_tests
import image_sglang
import pytest
import report
import run_model
import scope
import yaml
from models import CHECKS, COMMON_KERNEL_TESTS, MODELS, checks_for

REPO = Path(__file__).resolve().parents[2]
MODEL = "deepseek_v41"

# The rule table: what every model job runs, and what each situation adds.
# a PR's unit-tests run on the CPU job; the nightly's and weekly's in `common`
COMMON = ["kernel-tests"]
COMMON_ON_MAIN = ["image-baked-mono-contract-test", "unit-tests", "kernel-tests"]
TESTS = ["server-startup", "server-tests", "kernel-tests", "kernel-speed"]
MEASURED = ["server-speed", "server-accuracy"]


def changed(*paths):
    return [{"filename": p} for p in paths]


# (situation, run, the PR's files or None, the job's model, its checks)
TABLE = [
    ("common", "pr", changed("README.md"), "common", COMMON),
    (
        "only the model's tests changed",
        "pr",
        changed("test/kernels/test_deepseek_v41_kernels.py"),
        MODEL,
        TESTS,
    ),
    (
        "shared code changed",
        "pr",
        changed("sgl_amd_mono/common/guard.py"),
        MODEL,
        [*TESTS, "server-speed"],
    ),
    (
        "code changed in more than 3 models",
        "pr",
        changed(
            *(
                f"sgl_amd_mono/{p}/x.py"
                for p in ("deepseek_v41", "glm53", "glm53_flash", "muse_spark")
            )
        ),
        MODEL,
        [*TESTS, "server-speed"],
    ),
    (
        "the model's own code changed",
        "pr",
        changed("sgl_amd_mono/deepseek_v41/x.py"),
        MODEL,
        [*TESTS, *MEASURED],
    ),
    ("nightly", "nightly", None, MODEL, ["image-baked-mono-server-startup", *TESTS]),
    ("nightly", "nightly", None, "common", COMMON_ON_MAIN),
    ("weekly", "weekly", None, "common", COMMON_ON_MAIN),
    (
        "weekly",
        "weekly",
        None,
        MODEL,
        ["image-baked-mono-server-startup", *TESTS, *MEASURED],
    ),
]


def planned(run, files, model):
    """The check list the plan job gives a model's job."""
    if files is None:
        return checks_for(model, run)
    why, speed, accuracy = scope.models_for(files)[model]
    return checks_for(model, run, speed, accuracy)


# what a job ran on (run_model.versions)
VERSIONS = {
    "SGLang": "abc1234 2026-12-01 x",
    "sgl-amd-mono": "def5678 2026-12-02 y",
    "torch": "2.9",
}


class Mocked:
    """A run_model.Run whose shell, servers and installs are mocked. ``fail``: the
    checks that fail. ``ran``: the checks that started something, in order."""

    def __init__(self, tmp_path, monkeypatch, model, run, checks, fail=()):
        monkeypatch.setattr(
            os, "uname", lambda: types.SimpleNamespace(nodename="n"), raising=False
        )
        m = MODELS.get(model, {})
        # what the run sets in the environment does not outlive the test
        for k in (
            *m.get("paths", {}),
            "MONO_CI_QUICK_KERNELS",
            "SGLANG_AMD_MONO_CACHE_DIR",
        ):
            monkeypatch.setenv(k, os.environ.get(k, ""))
        pr, image = tmp_path / "pr", tmp_path / "image"
        kernels = (
            COMMON_KERNEL_TESTS if model == "common" else m.get("kernel_tests", [])
        )
        for f in ["test/unit/test_x.py", *kernels, *m.get("e2e_tests", [])]:
            (pr / f).parent.mkdir(parents=True, exist_ok=True)
            (pr / f).touch()
        for pkg in m.get("packages", ["common"]):
            (pr / "sgl_amd_mono" / pkg).mkdir(parents=True)
            (image / "sgl_amd_mono" / pkg).mkdir(parents=True)
        monkeypatch.setattr(run_model, "IMAGE_BAKED_MONO_SRC", str(image))
        monkeypatch.setattr(run_model, "versions", lambda pr, base, mode: VERSIONS)
        args = types.SimpleNamespace(
            model=model,
            pr=str(pr),
            base=str(pr),
            out=str(tmp_path / "out" / model),
            cache=str(tmp_path / "cache"),
            checks=",".join(checks),
            mode=run,
        )
        self.run = r = run_model.Run(args)
        self.cmds, self.ran = {}, []
        r.install = lambda src: None
        r.model_ready = lambda: None
        r.read_monokernel_off_ref = lambda names, perf=False: []

        def started(check):
            if not self.ran or self.ran[-1] != check:
                self.ran.append(check)

        def sh(cmd, name, **kw):
            self.cmds[name] = cmd
            if "pytest" not in cmd:
                return 0
            started(name)
            bad = name in fail
            (r.logs / f"{name}.xml").write_text(
                '<testsuite><testcase classname="test.x.TestA" name="test_a">'
                + ('<failure message="boom"/>' if bad else "")
                + "</testcase></testsuite>"
            )
            return int(bad)

        def startup(side):
            started(side)
            return (report.FAIL, "boom") if side in fail else (report.PASS, "ok")

        def timing(side, src):
            started("kernel-speed")
            r.result["kernel_speed"].setdefault(side, []).append(
                {"cmd": "time.py", "rc": 0, "tail": ""}
            )

        def side(check, side, mono, perf=False, evals=(), fresh=False):
            started(check)
            if perf:
                tpot = 20.0 if check in fail and side == "on" else 10.0
                r.result["perf"][side] = {
                    str(c): {"median_tpot_ms": tpot, "output_throughput": 100.0}
                    for c in m["concurrency"]
                }
            for name in evals:
                r.result["accuracy"].setdefault(side, {})[name] = {
                    "score": 0.9,
                    "per_question": {},
                }

        r.sh, r.startup, r.timing, r.side = sh, startup, timing, side
        r.run()
        r.result["finished"] = "now"
        r.save()

    def states(self):
        return {k: v["state"] for k, v in self.run.result["checks"].items()}


# -- the rule table ---------------------------------------------------------------


@pytest.mark.parametrize(
    "name,run,files,model,checks", TABLE, ids=[t[0] for t in TABLE]
)
def test_rule_table(tmp_path, monkeypatch, name, run, files, model, checks):
    assert planned(run, files, model) == checks
    m = Mocked(tmp_path, monkeypatch, model, run, checks)
    assert m.ran == checks
    assert list(m.states()) == checks
    assert set(m.states().values()) <= {report.PASS, report.WARN}, m.run.result


def test_every_pr_runs_common_and_a_dispatch_runs_every_check():
    assert planned("pr", changed("sgl_amd_mono/common/guard.py"), "common") == COMMON
    assert checks_for(MODEL, "pr", True, True) == [*TESTS, *MEASURED]
    assert checks_for(MODEL, "nightly", True, False) == [
        "image-baked-mono-server-startup",
        *TESTS,
        "server-speed",
    ]


def test_checks_run_in_the_registry_order_whatever_the_list(tmp_path, monkeypatch):
    m = Mocked(tmp_path, monkeypatch, MODEL, "pr", [*MEASURED, *reversed(TESTS)])
    assert m.ran == [*TESTS, *MEASURED] == [c for c in CHECKS if c in m.ran]
    assert all(hasattr(run_model.Run, c.replace("-", "_")) for c in CHECKS)


# -- the first failure --------------------------------------------------------------


@pytest.mark.parametrize("failing", [*TESTS[:3], "server-speed"])
def test_pr_stops_at_its_first_failed_check(tmp_path, monkeypatch, failing):
    checks = [*TESTS, *MEASURED]
    m = Mocked(tmp_path, monkeypatch, MODEL, "pr", checks, fail={failing})
    i = checks.index(failing)
    assert m.ran == checks[: i + 1]
    assert m.states()[failing] == report.FAIL
    assert all(m.states()[c] == report.NOT_RUN for c in checks[i + 1 :])
    if failing == "server-tests":
        assert " -x " in m.cmds["server-tests"] and " -k " not in m.cmds["server-tests"]


def test_nightly_runs_every_check_after_a_failure(tmp_path, monkeypatch):
    checks = checks_for(MODEL, "nightly")
    m = Mocked(tmp_path, monkeypatch, MODEL, "nightly", checks, fail={"server-startup"})
    assert m.ran == checks
    assert m.states()["server-startup"] == report.FAIL
    assert report.NOT_RUN not in m.states().values()
    assert " -x " not in m.cmds["server-tests"]


# -- the report ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "run,fail", [("pr", ()), ("pr", {"server-tests"}), ("weekly", ())]
)
def test_report_is_one_table_a_job_one_row_a_check(tmp_path, monkeypatch, run, fail):
    checks = checks_for(MODEL, run, True, True)
    m = Mocked(tmp_path, monkeypatch, MODEL, run, checks, fail=fail)
    assert set(json.loads((m.run.out / "result.json").read_text())["checks"]) <= set(
        CHECKS
    )
    state, text = report.job_section(MODEL, report.load(tmp_path / "out", MODEL))
    assert state == (report.FAIL if fail else report.PASS)
    assert text.count("| | Check | Result | Time |") == 1
    rows = re.findall(r"^\| [^|]+ \| `([^`]+)` \|", text, re.M)
    assert rows == checks and set(rows) <= set(CHECKS)


def test_a_speed_loss_fails_a_pr_at_a_gate_concurrency_alone():
    m = MODELS[MODEL]
    fast, slow = {"median_tpot_ms": 10.0}, {"median_tpot_ms": 20.0}
    outside = next(c for c in m["concurrency"] if c not in m["gate_concurrency"])

    def state(lost, on=slow):
        base = {str(c): fast for c in m["concurrency"]}
        perf = {"base": base, "on": {**base, str(lost): on}}
        return report.speed_result(MODEL, {"mode": "pr", "perf": perf})[0]

    assert state(m["gate_concurrency"][0]) == report.FAIL
    assert state(outside) == state(outside, on={}) == report.WARN
    assert state(outside, on={"error": "exit 1"}) == report.FAIL
    assert report.best_gain(
        MODEL, {"perf": {"base": {str(outside): slow}, "on": {str(outside): fast}}}
    ) == (1.0, outside)


def test_a_gpu_job_stops_only_when_the_cpu_unit_tests_have_failed():
    def run(conclusion, status="completed", started="2026-12-05T01:00:00Z"):
        return {
            "name": cpu_result.CHECK,
            "status": status,
            "conclusion": conclusion,
            "started_at": started,
        }

    assert cpu_result.verdict([run("failure")])[0]
    for runs in (
        [],
        [run("success")],
        [run(None, "in_progress")],
        [run(None, "queued")],
        [run("cancelled")],
        [run("failure"), run("success", started="2026-12-05T02:00:00Z")],
        [{**run("failure"), "name": "lint"}],
    ):
        assert not cpu_result.verdict(runs)[0], runs
    # the job that other workflows and this script look for
    jobs = yaml.safe_load(
        (REPO / ".github/workflows/cpu-tests.yml").read_text(encoding="utf-8")
    )["jobs"]
    assert [j["name"] for j in jobs.values()] == [cpu_result.CHECK]


def test_the_cpu_job_reads_the_images_pins(tmp_path):
    dockerfile, requirements = (
        tmp_path / "rocm.Dockerfile",
        tmp_path / "requirements.txt",
    )
    dockerfile.write_text(
        f'FROM base AS gfx950\nENV AITER_COMMIT_DEFAULT="{"a" * 40}"\n'
        f'FROM $BASE AS gfx950-rocm1000\nENV BUILD_TRITON="1"\n'
        f'ENV AITER_COMMIT_DEFAULT="{"b" * 40}"\n'
        f'FROM $BASE AS gfx1250-rocm1000\nENV AITER_COMMIT_DEFAULT="{"c" * 40}"\n'
    )
    requirements.write_text('pytest==9.0.3\nflydsl==0.4.2; sys_platform != "win32"\n')
    assert image_sglang.pin("aiter", dockerfile) == "b" * 40
    assert image_sglang.pin("flydsl", requirements) == "0.4.2"
    with pytest.raises(SystemExit):
        image_sglang.pin("aiter", requirements)


def test_only_a_missing_gpu_or_rocm_excuses_a_unit_test():
    assert cpu_tests.NEEDS_GPU.search("RuntimeError: ROCm version file not found")
    assert not cpu_tests.NEEDS_GPU.search("No module named 'aiter.ops.typo'")
    assert cpu_tests._same_failure("x tensor([1., 2.]) y", "x tensor([3.]) y")
    assert not cpu_tests._same_failure("hash 1f", "hash 2e")


def test_a_job_reports_the_versions_it_ran_on(tmp_path, monkeypatch):
    m = Mocked(
        tmp_path, monkeypatch, "common", "nightly", checks_for("common", "nightly")
    )
    assert json.loads((m.run.out / "result.json").read_text())["versions"] == VERSIONS
    _, text = report.job_section("common", report.load(tmp_path / "out", "common"))
    head, _, folded = text.partition("<details><summary>Versions</summary>")
    assert all(f"{k} `{v}`" in head for k, v in list(VERSIONS.items())[:2])
    assert all(f"{k} `{v}`" in folded for k, v in VERSIONS.items())
    # the real one, where nothing can be read: every entry a string, no error
    monkeypatch.undo()
    real = run_model.versions(tmp_path / "none", tmp_path / "none", "pr")
    assert {"SGLang", "sgl-amd-mono", "sgl-amd-mono base", "torch"} <= set(real)
    assert real["SGLang"] == real["sgl-amd-mono base"] == "?"
    assert "sgl-amd-mono base" not in run_model.versions(tmp_path, tmp_path, "nightly")


def test_a_job_that_never_finished_or_ran_no_check_fails(tmp_path):
    assert report.job_section(MODEL, report.load(tmp_path, MODEL))[0] == report.FAIL
    (tmp_path / MODEL).mkdir()
    for result in ('{"checks": {}}', '{"checks": {}, "finished": "now"}'):
        (tmp_path / MODEL / "result.json").write_text(result)
        state, _ = report.job_section(MODEL, report.load(tmp_path, MODEL))
        assert state == report.FAIL


def test_a_test_run_that_only_skips_is_not_a_failure():
    counts = {"passed": 0, "failed": 0, "skipped": 1, "rc": 5}
    r = {"tests": {"kernel-tests": counts}}
    assert report.tests_result(r, "kernel-tests")[0] == report.PASS
    counts["skipped"] = 0
    assert report.tests_result(r, "kernel-tests")[0] == report.FAIL


# -- one name for each thing ----------------------------------------------------------

# (tier and smoke as words, CI_TIER and nightly_tier included, not "prettier")
OLD_NAMES = re.compile(
    "static-checks|common-runtime|server-check|serving-tests|e2e-tests|e2e-gate"
    "|accuracy-and-perf|microbenchmark|pinned-|image[-_]mono|server-speed:gate"
    r"|\bgate_speed\b"
    "|(?<![a-z])(tiers?|smoke)(?![a-z])",
    re.I,
)


def test_no_old_name_is_left():
    files = [
        *(REPO / "scripts/ci").glob("*.py"),
        *(REPO / "scripts/ci").glob("*.sh"),
        REPO / "scripts/ci/README.md",
        *(REPO / ".github/workflows").glob("*.yml"),
    ]
    assert len(files) > 15, "the globs miss the CI's scripts or workflows"
    for f in files:
        if f == Path(__file__).resolve():
            continue
        text = f.read_text(encoding="utf-8")
        found = [x for x in text.splitlines() if OLD_NAMES.search(x)]
        assert not found, f"{f.name}: {found[:3]}"


def test_a_job_is_named_after_its_model_alone():
    def names(workflow):
        jobs = yaml.safe_load(
            (REPO / ".github/workflows" / workflow).read_text(encoding="utf-8")
        )["jobs"]
        return {j.get("name", key) for key, j in jobs.items()}

    assert names("cpu-tests.yml") == {"unit-tests (CPU)"}
    assert names("pr-test-amd.yml") == {
        "gate",
        "plan",
        "test (common)",
        "test (${{ matrix.model }})",
        "report",
    }
    assert names("nightly-amd.yml") == {
        "plan",
        "${{ needs.plan.outputs.mode }} (${{ matrix.model }})",
        "report",
    }
