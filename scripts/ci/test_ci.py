"""Tests of the CI's own logic, with the GPU work mocked: which test runs each mode
and stage starts (run_model.py), and how the report names and judges them
(report.py). cpu-tests.yml runs them on every push:

    python3 -m pytest scripts/ci/test_ci.py
"""

import os
import types

import pytest
import report
import run_model
from models import COMMON_KERNEL_TESTS, MODELS, PR_STAGES

MODEL = "deepseek_v41"


class Mocked:
    """A run_model.Run whose shell, servers and installs are mocked. ``fail``: the
    test runs (pytest names) that fail; ``smoke``: the server check's verdict."""

    def __init__(self, tmp_path, monkeypatch, model, mode, tier, fail=(), smoke=None):
        monkeypatch.setattr(
            os, "uname", lambda: types.SimpleNamespace(nodename="n"), raising=False
        )
        pr = tmp_path / "pr"
        m = MODELS.get(model, {})
        kernels = (
            COMMON_KERNEL_TESTS if model == "common" else m.get("kernel_tests", [])
        )
        for f in ["test/unit/test_x.py", *kernels, *m.get("e2e_tests", [])]:
            (pr / f).parent.mkdir(parents=True, exist_ok=True)
            (pr / f).touch()
        pinned = tmp_path / "pinned"
        for pkg in m.get("packages", ["common"]):
            (pinned / "sgl_amd_mono" / pkg).mkdir(parents=True)
        monkeypatch.setattr(run_model, "PINNED_SRC", str(pinned))
        args = types.SimpleNamespace(
            model=model,
            pr=str(pr),
            base=str(pr),
            out=str(tmp_path / "out"),
            cache=str(tmp_path / "cache"),
            tier=tier,
            mode=mode,
        )
        self.run = r = run_model.Run(args)
        self.cmds, self.served = {}, []
        r.install = lambda src: None
        r.model_ready = lambda: None
        r.microbench = lambda side, src: None
        r.accuracy_and_perf = lambda why: ("done", "judged by the report")

        def smoke_(side):
            self.served.append(side)
            return smoke or "pass (8 requests)"

        def sh(cmd, name, **kw):
            self.cmds[name] = cmd
            if "pytest" not in cmd:
                return 0
            bad = name in fail
            (r.logs / f"{name}.xml").write_text(
                '<testsuite><testcase classname="test.x.TestA" name="test_a">'
                + ('<failure message="boom"/>' if bad else "")
                + "</testcase></testsuite>"
            )
            return int(bad)

        r.smoke = smoke_
        r.sh = sh

    def stages(self):
        return {k: v["state"] for k, v in self.run.result["stages"].items()}


# -- run_model.py: the PR test ------------------------------------------------


def test_pr_server_check_failure_starts_nothing_else(tmp_path, monkeypatch):
    m = Mocked(tmp_path, monkeypatch, MODEL, "pr", "full", smoke="fail: boom")
    m.run.pr_stages(None)
    assert m.stages() == {
        "server-check": "fail",
        "e2e-tests": "not_run",
        "kernel-tests": "not_run",
        "accuracy-and-perf": "not_run",
    }
    assert m.run.result["tests"] == {}


def test_pr_e2e_runs_once_to_its_first_failure(tmp_path, monkeypatch):
    m = Mocked(tmp_path, monkeypatch, MODEL, "pr", "full", fail={"e2e"})
    m.run.pr_stages(None)
    assert m.stages()["e2e-tests"] == "fail"
    assert m.stages()["kernel-tests"] == "not_run"
    assert " -x " in m.cmds["e2e"] and " -k " not in m.cmds["e2e"]
    assert set(m.run.result["tests"]) == {"e2e"}


def test_pr_model_job_runs_e2e_and_kernels_not_unit(tmp_path, monkeypatch):
    m = Mocked(tmp_path, monkeypatch, MODEL, "pr", "full")
    m.run.pr_stages(None)
    assert m.stages() == {
        "server-check": "pass",
        "e2e-tests": "pass",
        "kernel-tests": "pass",
        "accuracy-and-perf": "done",
    }
    assert set(m.run.result["tests"]) == {"e2e", "kernels"}
    assert " -x " not in m.cmds["kernels"]


def test_pr_tests_tier_has_no_accuracy_and_perf(tmp_path, monkeypatch):
    m = Mocked(tmp_path, monkeypatch, MODEL, "pr", "tests")
    m.run.pr_stages(None)
    assert list(m.stages()) == ["server-check", "e2e-tests", "kernel-tests"]


# -- run_model.py: the nightly ------------------------------------------------


def test_nightly_model_job_runs_kernels_e2e_and_pinned_server(tmp_path, monkeypatch):
    m = Mocked(tmp_path, monkeypatch, MODEL, "nightly", "tests", fail={"kernels"})
    m.run.run()
    r = m.run.result
    # unit and the pinned commit's contract test run in `common` only
    assert set(r["tests"]) == {"kernels", "e2e"}
    assert "pinned-contract" not in m.cmds and "contract" not in r["pinned"]
    assert m.served == ["pinned"]
    # a failure stops nothing in the nightly, and its e2e runs every test
    assert r["tests"]["e2e"]["passed"] == 1
    assert " -x " not in m.cmds["e2e"]
    assert "stages" not in r and "step_errors" not in r


def test_nightly_common_runs_unit_and_the_pinned_contract(tmp_path, monkeypatch):
    m = Mocked(tmp_path, monkeypatch, "common", "nightly", "full")
    m.run.run()
    r = m.run.result
    assert set(r["tests"]) == {"unit", "kernels"}
    assert r["pinned"]["contract"] == "pass"
    assert m.served == []


# -- report.py ----------------------------------------------------------------


def counts(passed=1, failed=0):
    return {"passed": passed, "failed": failed, "skipped": 0, "rc": int(bool(failed))}


def test_one_set_of_test_names():
    assert set(report.RUN_LABEL) == {"unit", "kernels", "e2e"}
    assert set(report.PR_TEST_RUNS) <= set(report.RUN_LABEL)
    assert set(report.PR_TEST_RUNS.values()) <= {n for n, _ in PR_STAGES}
    for name, label in report.RUN_LABEL.items():
        assert label.startswith(f"`{name}`")


def test_nightly_model_tests_row_has_no_unit():
    r = {"mode": "nightly", "tests": {"kernels": counts(), "e2e": counts()}}
    state, text = report.tests_check(MODEL, r)
    assert state == report.PASS
    assert "`unit`" not in text and "`kernels`" in text and "`e2e`" in text


def test_nightly_common_tests_row_has_unit():
    r = {"mode": "nightly", "tests": {"unit": counts(), "kernels": counts()}}
    assert report.tests_check("common", r)[0] == report.PASS
    r["tests"].pop("unit")
    assert report.tests_check("common", r)[0] == report.FAIL


def test_pr_tests_row_not_run_after_server_check():
    stopped = {"state": "not_run", "why": "server-check failed"}
    r = {
        "mode": "pr",
        "tests": {},
        "stages": {
            "server-check": {"state": "fail", "why": "server fail: boom"},
            "e2e-tests": stopped,
            "kernel-tests": stopped,
        },
    }
    assert report.tests_check(MODEL, r)[0] == report.NOT_RUN


def test_pinned_row():
    model = {"commit": "abc", "serve": "pass (8 requests)"}
    state, text = report.pinned_check({"pinned": model})
    assert state == report.PASS and "contract test in `common`" in text
    bad_serve = {"pinned": {**model, "serve": "fail: x"}}
    assert report.pinned_check(bad_serve)[0] == report.FAIL
    common = {"pinned": {"commit": "abc", "contract": "fail (exit 1)"}}
    assert report.pinned_check(common)[0] == report.FAIL


@pytest.mark.parametrize("mode", ["pr", "nightly"])
def test_e2e_names_its_run_the_same_in_every_mode(mode):
    r = {"mode": mode, "tests": {"kernels": counts(), "e2e": counts(0, 1)}}
    if mode == "pr":
        r["stages"] = {"e2e-tests": {"state": "fail"}}
    state, text = report.tests_check(MODEL, r)
    assert state == report.FAIL and "`e2e` (test/e2e" in text
