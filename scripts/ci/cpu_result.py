"""Stop a GPU job of the PR test when the PR head's CPU unit tests have already failed.

    python3 scripts/ci/cpu_result.py SHA

Looks once, without waiting, at the newest ``unit-tests (CPU)`` check run on the
commit (cpu-tests.yml, a workflow of its own that every push starts). Exits 1 only
when it has concluded ``failure``. Any other state lets the job run: passed, still
running, queued, waiting for a maintainer's approval, or no run at all; so does a
GitHub API error. Reads ``GITHUB_TOKEN`` (checks: read) and ``GITHUB_REPOSITORY``.
"""

import json
import os
import sys
import urllib.request

CHECK = "unit-tests (CPU)"


def verdict(check_runs):
    """(stop the job, what to say) from a commit's check runs."""
    runs = [r for r in check_runs if r["name"] == CHECK]
    if not runs:
        return False, f"no `{CHECK}` run on this commit yet"
    run = max(runs, key=lambda r: r.get("started_at") or "")
    state = run.get("conclusion") or run["status"]
    return state == "failure", f"`{CHECK}`: {state} ({run.get('html_url', '')})"


def main():
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    url = f"{api}/repos/{os.environ['GITHUB_REPOSITORY']}/commits/{sys.argv[1]}/check-runs?per_page=100"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            stop, text = verdict(json.load(r)["check_runs"])
    except Exception as e:  # not a reason to hold a GPU job
        stop, text = False, f"could not read the checks ({type(e).__name__}: {e})"
    if stop:
        print(
            f"::error::The CPU unit tests failed on this commit; fix them first. {text}"
        )
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
