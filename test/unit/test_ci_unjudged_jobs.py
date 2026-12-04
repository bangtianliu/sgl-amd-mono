"""The PR report's note on GPU jobs that ended before their tests were judged
(scripts/ci/unjudged_jobs.py), on job lists as the GitHub API returns them."""

import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci/unjudged_jobs.py"
spec = importlib.util.spec_from_file_location("unjudged_jobs", SCRIPT)
unjudged_jobs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unjudged_jobs)
# the script puts scripts/ci on the path for its own imports; the other unit tests
# must not find its `models` or `report` there
sys.path.remove(str(SCRIPT.parent))


def job(name, conclusion, **steps):
    return {
        "name": name,
        "conclusion": conclusion,
        "html_url": f"https://ci/{name}",
        "steps": [
            {"name": k.replace("_", " "), "conclusion": v} for k, v in steps.items()
        ],
    }


RAN = {"Set_up_job": "success", "Run_on_the_CI_node": "success"}
JOBS = [
    # its tests failed: the job's own verdict
    job("test (glm53, full)", "failure", **RAN, Judge="failure"),
    job("test (kimi_k31, full)", "success", **RAN, Judge="success"),
    # the cluster job died: Judge never ran
    job(
        "test (deepseek_v41, smoke)",
        "failure",
        Set_up_job="success",
        Run_on_the_CI_node="failure",
        Judge="skipped",
    ),
    # the runner could not set the job up (a full disk): no step ran
    {"name": "test (muse_spark)", "conclusion": "failure", "steps": []},
    job("nightly (glm53)", "cancelled", Set_up_job="success", Judge="cancelled"),
    # judged, then a later step failed: still its tests' verdict
    job(
        "test (glm52_mxfp4, smoke)",
        "failure",
        **RAN,
        Judge="success",
        Clean_up="failure",
    ),
    # `common` tells a cluster failure apart itself, and fails in Judge
    job("test (common, full)", "failure", **RAN, Judge="failure"),
    # not GPU jobs
    job("report", "failure", Report="failure"),
    job("static-checks", "failure", Wait="failure"),
]


def test_only_the_jobs_that_ended_before_judge_are_named():
    found = unjudged_jobs.unjudged(JOBS)
    assert [(name, how) for name, how, _ in found] == [
        ("test (deepseek_v41, smoke)", "failed at `Run on the CI node`"),
        ("test (muse_spark)", "failed before its first step (the runner's set-up)"),
        ("nightly (glm53)", "was cancelled or timed out"),
    ]
    with_common = unjudged_jobs.unjudged(JOBS, infra=["common"])
    assert ("test (common, full)", "its cluster job did not run") in [
        x[:2] for x in with_common
    ]
    assert len(with_common) == len(found) + 1


def test_the_note_goes_under_the_title_and_leaves_the_report_as_it_was():
    report = "<!-- sgl-amd-mono-ci -->\n## AMD PR test: ❌ fail\n\nModels: `glm53`\n\n### GLM-5.3\n"
    assert unjudged_jobs.add_note(report, unjudged_jobs.note([])) == report
    text = unjudged_jobs.note(unjudged_jobs.unjudged(JOBS))
    out = unjudged_jobs.add_note(report, text)
    lines = out.split("\n")
    assert lines[:4] == [*report.split("\n")[:2], "", text]
    # the marker the workflow finds its comment by, the verdict and every row stay
    assert out.replace("\n" + text + "\n", "", 1) == report
    # a job the API gives no link for is still named
    assert "`test (muse_spark)` failed before" in text and "3 job(s)" in text
