"""Name the GPU jobs of a run that ended before their tests were judged.

    python3 scripts/ci/unjudged_jobs.py --run 123 --attempt 1 --report report.md

A GPU job judges its tests in its ``Judge`` step (``report.py --model``). One that
fails before it (the runner's set-up, the checkout, a cluster job that never ran
or died), or is cancelled, has no verdict on the PR. report.py reads only the
result files, so it lists such a job as failed checks ("no result.json: the job
did not finish"), like a job whose tests failed. This adds a note under the
report's title that names those jobs and the step each stopped at, so a reader
looks at that step's log (and re-runs the job) instead of for a failed test. The
report's verdict stays: a job that did not run is not a pass.

``--infra`` names the jobs whose ``Judge`` step fails for a cluster failure
(`common`, whose own step tells the two apart). Reads ``GITHUB_TOKEN`` (actions:
read) and ``GITHUB_REPOSITORY``.
"""

import argparse
import os
import re
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from queue_status import api, model_of  # noqa: E402

# The GPU jobs, by name: `test (<model>...)`, `nightly (<model>)`, `weekly (<model>)`.
GPU_JOB = re.compile(r"^(test|nightly|weekly) \(")
JUDGE = "Judge"
# a job that ended one of these ways and did not judge its tests has no verdict
NOT_PASSED = ("failure", "cancelled", "timed_out")


def unjudged(jobs, infra=()):
    """The GPU jobs of ``jobs`` (the GitHub API's job objects) without a verdict:
    [(name, how it ended, url)]. ``infra``: the models whose job failed its
    ``Judge`` step for a cluster failure."""
    found = []
    for j in jobs:
        if not GPU_JOB.match(j["name"]) or j.get("conclusion") not in NOT_PASSED:
            continue
        steps = j.get("steps") or []
        if model_of(j) in infra:
            how = "its cluster job did not run"
        elif any(
            s["name"] == JUDGE and s.get("conclusion") in ("success", "failure")
            for s in steps
        ):
            continue  # judged: the job's result is its tests'
        elif failed := [s["name"] for s in steps if s.get("conclusion") == "failure"]:
            how = f"failed at `{failed[0]}`"
        elif j["conclusion"] == "failure":
            how = "failed before its first step (the runner's set-up)"
        else:
            how = "was cancelled or timed out"
        found.append((j["name"], how, j.get("html_url", "")))
    return found


def note(found):
    """The report's note for the jobs ``unjudged`` found; "" for none."""
    if not found:
        return ""
    jobs = "; ".join(
        (f"[`{name}`]({url})" if url else f"`{name}`") + f" {how}"
        for name, how, url in found
    )
    return (
        f"> ⚠️ **No test verdict from {len(found)} job(s):** {jobs}. Each ended "
        f"before its `{JUDGE}` step, so its ❌ rows below say only that it has no "
        "result, not that a test failed. The step's log says why (the runner, "
        "Slurm, the node, the image); when the PR is not the cause, re-run the job."
    )


def add_note(report, text):
    """``report`` with ``text`` as a paragraph under its title (its first ``## ``
    line); unchanged for no text or no title."""
    lines = report.split("\n")
    at = next((i for i, x in enumerate(lines) if x.startswith("## ")), None)
    if not text or at is None:
        return report
    return "\n".join([*lines[: at + 1], "", text, *lines[at + 1 :]])


def run_jobs(repo, run_id, attempt):
    """Every job of one attempt of a run."""
    jobs, page = [], 1
    while True:
        q = urllib.parse.urlencode({"per_page": 100, "page": page})
        batch = api(f"repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs?{q}")
        jobs += batch["jobs"]
        if len(batch["jobs"]) < 100:
            return jobs
        page += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--attempt", default="1")
    ap.add_argument("--report", required=True, help="the report to add the note to")
    ap.add_argument(
        "--infra",
        default="",
        help="models whose job's own step found a cluster failure, comma-separated",
    )
    args = ap.parse_args()
    jobs = run_jobs(os.environ["GITHUB_REPOSITORY"], args.run, args.attempt)
    text = note(unjudged(jobs, [k for k in args.infra.split(",") if k]))
    if text:
        path = Path(args.report)
        path.write_text(
            add_note(path.read_text(encoding="utf-8"), text), encoding="utf-8"
        )
    print(text or "every failed GPU job judged its tests")


if __name__ == "__main__":
    main()
