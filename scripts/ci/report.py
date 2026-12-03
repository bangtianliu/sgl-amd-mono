"""Judge the checks of an AMD PR test or nightly job, and write the run's report:
one table a job, one row a check (``models.CHECKS``).

    python scripts/ci/report.py --scope scope.json --results results/ --out report.md
    python scripts/ci/report.py --results results/ --model deepseek_v41   # one job
    python scripts/ci/report.py --nightly --results results/ --out report.md

run_model.py calls the ``*_result`` functions as each check ends and keeps their
verdict in ``result.json["checks"]``; the report prints those rows. Exits 1 when a
check fails. A check that could not run here (no checkpoint on the CI nodes, a
gated dataset) is a warning: its numbers come from the author, as the PR review
guideline asks until the CI covers them.

server-accuracy compares the monokernels on and off, on the same build and server
recipe. GSM8K gates: an exact one-sided McNemar test on the questions the two runs
answer differently fails a significant loss with the monokernels on. The other
benchmarks only warn.
"""

import argparse
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (  # noqa: E402
    ALPHA,
    BASELINE_MARGIN,
    CHECKS,
    EVALS,
    EXTRA_EVALS,
    MODELS,
    PERF_LOSS,
    evals_for,
)

PASS, WARN, FAIL = "pass", "warn", "fail"
# a check an earlier check's failure stopped (the PR test), or a job that never
# started: no verdict of its own
NOT_RUN = "not_run"
# shown for the reviewer, no verdict: the measured speed gain of a [Perf] PR
INFO = "info"
# a check with nothing to run for this model (no server tests, no kernel tests)
SKIP = "skip"

ICON = {
    PASS: "✅ pass",
    WARN: "⚠️ warn",
    FAIL: "❌ fail",
    NOT_RUN: "⏭️ not run",
    INFO: "ℹ️ info",
    SKIP: "➖ skip",
}
MARKER = "<!-- sgl-amd-mono-ci -->"


def worst(*states):
    return FAIL if FAIL in states else WARN if WARN in states else PASS


def mcnemar(off, on):
    """(lost, gained, p): questions right off and wrong on, the reverse, and the
    exact one-sided p-value of losing at least ``lost`` of the ``lost + gained``
    discordant questions by chance."""
    common = off.keys() & on.keys()
    lost = sum(1 for q in common if round(off[q]) and not round(on[q]))
    gained = sum(1 for q in common if not round(off[q]) and round(on[q]))
    n = lost + gained
    p = sum(comb(n, k) for k in range(lost, n + 1)) / 2**n if n else 1.0
    return lost, gained, p


def accuracy_result(key, r):
    """server-accuracy: each benchmark's on score against the off score (or, in
    the nightly, the model's fixed ``baseline``)."""
    m = MODELS.get(key, {})
    pr = r.get("mode", "pr") == "pr"
    acc = r.get("accuracy", {})
    states, parts = [], []
    for name in evals_for(m, r.get("mode", "pr"), r.get("extra")):
        on = acc.get("on", {}).get(name, {})
        off = acc.get("off", {}).get(name, {})
        spec = EVALS[name]
        # in a PR run, the run-ci-extra benchmarks gate like GSM8K
        gate = spec.get("gate") or (pr and name in EXTRA_EVALS)
        if "skipped" in on:
            states.append(WARN)
            parts.append(f"{name}: not run ({on['skipped']})")
            continue
        if "score" not in on:
            states.append(FAIL if gate else WARN)
            parts.append(f"{name}: monokernels on: {on.get('error', 'no result')}")
            continue
        # the nightly runs no off side: the model's fixed baseline, if it has one
        floor = m.get("baseline", {}).get(name)
        if r.get("mode") == "nightly" and floor is not None:
            low = on["score"] < floor
            states.append((FAIL if spec.get("gate") else WARN) if low else PASS)
            parts.append(
                f"{name}: on {on['score']:.4f}, baseline {floor:.4f}"
                + (" (below the baseline)" if low else "")
            )
            continue
        if "score" not in off:
            states.append(WARN)
            why = off.get(
                "error", off.get("skipped", "no monokernel-off reference yet")
            )
            parts.append(
                f"{name}: on {on['score']:.4f} (no baseline or off score: {why})"
            )
            continue
        head = f"{name}: off {off['score']:.4f} → on {on['score']:.4f}"
        if off.get("from_monokernel_off_ref"):
            head += (
                f" (off: the monokernel-off reference of"
                f" {off.get('measured', 'an earlier weekly run')})"
            )
        if gate:
            lost, gained, p = mcnemar(
                off.get("per_question", {}), on.get("per_question", {})
            )
            bad = lost > gained and p < ALPHA
            states.append(FAIL if bad else PASS)
            parts.append(
                f"{head}; {lost} lost / {gained} gained, p={p:.3f}"
                + (f" < {ALPHA}: significant loss" if bad else "")
            )
        else:
            low = on["score"] < off["score"] - spec["warn"]
            states.append(WARN if low else PASS)
            parts.append(
                f"{head}"
                + (f" (more than {spec['warn']} lower; warning)" if low else "")
            )
    return worst(*states), " · ".join(parts)


def speed_result(key, r):
    """server-speed: (state, text, the table's rows). The PR test: base side (the
    PR's merge-base) → PR, both monokernels on, with the loss gate. Nightly and
    weekly: monokernels off → on, for the record. Only median TPOT gates: a loss
    over PERF_LOSS at a covered concurrency (``gate_concurrency``) fails a PR, at
    the others it warns. A speed test that failed fails the check at any
    concurrency; one that was not measured fails it at a covered concurrency.
    Output throughput is shown, and a loss over PERF_LOSS at a covered concurrency
    warns. The other serving metrics swing too much with
    the monokernels to judge on."""
    m = MODELS.get(key, {})
    nightly = r.get("mode") in ("nightly", "weekly")
    perf = r.get("perf", {})
    base, new = perf.get("off" if nightly else "base", {}), perf.get("on", {})
    if "error" in new:
        return FAIL, f"monokernels on: {new['error']}", []
    # rows: (conc, base TPOT, new TPOT, TPOT gain, base tok/s, new tok/s, note)
    rows, states = [], []
    # (a trial run measures the concurrencies MONO_CI_CONCURRENCY names)
    for c in r.get("concurrency") or m["concurrency"]:
        p, b = new.get(str(c), {}), base.get(str(c), {})
        bt, pt = b.get("output_throughput"), p.get("output_throughput")
        covered = c in m["gate_concurrency"]
        if not p.get("median_tpot_ms"):
            # the PR's server or its speed test failed there, or it never ran
            states.append(FAIL if covered or "error" in p else WARN)
            rows.append(
                (
                    c,
                    b.get("median_tpot_ms"),
                    None,
                    None,
                    bt,
                    pt,
                    p.get("error", "no result"),
                )
            )
            continue
        if not b.get("median_tpot_ms"):
            states.append(WARN)
            rows.append((c, None, p["median_tpot_ms"], None, bt, pt, "no base result"))
            continue
        gain = b["median_tpot_ms"] / p["median_tpot_ms"] - 1
        note = ""
        if gain < -PERF_LOSS:
            states.append(FAIL if covered and not nightly else WARN)
            note = f"TPOT {-gain:.1%} worse" + (
                "" if covered and not nightly else " (warning)"
            )
        if covered:
            if bt and pt and pt / bt - 1 < -PERF_LOSS:
                states.append(WARN)
                note = "; ".join(
                    x for x in (note, f"throughput {pt / bt - 1:+.1%} (warning)") if x
                )
        rows.append((c, b["median_tpot_ms"], p["median_tpot_ms"], gain, bt, pt, note))
    summary = ", ".join(
        f"conc {c}: {b:.2f} → {p:.2f} ms ({1 + g:.2f}×)"
        for c, b, p, g, *_ in rows
        if g is not None
    )
    if nightly:
        rule = "monokernels off → on; a loss warns"
        sides = "off → on"
    else:
        rule = f"no loss over {PERF_LOSS:.0%} at conc {m['gate_concurrency']}"
        if r.get("concurrency"):
            rule += f"; a trial run of conc {r['concurrency']} alone"
        sides = "base → PR"
    return (
        worst(PASS, *states),
        f"median TPOT, {sides}: {summary or 'n/a'} ({rule})",
        rows,
    )


# pytest's exit codes whose junit XML holds every test: all passed (0) or some
# failed (1). A file that does not import stops the run before any test (2), and
# "no tests collected" is 5: matching those against the base proves nothing.
COMPARABLE_RC = (0, 1)


def compare_base(r, name, c):
    """Hold the PR's failing ``name`` tests against the base branch's.

    Returns ``(new, why)``: ``new`` lists the PR's failures the base branch does
    not have, or has failing another way (another message: the same failure on
    both prints the same exception and text, masked of paths and addresses by
    run_model.py, so a PR that makes a failing test fail differently, such as a
    new hash in a drift test or a worse value, is held to it). When the two
    cannot be compared, ``new`` is None and ``why`` says why (None when the run
    has no base tests at all: the nightly, or tests the base side does not run).
    """
    b = r.get("base_tests", {}).get(name)
    if b is None:
        return None, None
    if b.get("error"):
        return None, b["error"]
    for side, x in (("this PR", c), ("the base branch", b)):
        if x.get("rc") not in COMPARABLE_RC:
            return None, f"pytest exited {x.get('rc')} on {side}"
        if len(x.get("failed_ids", [])) != x["failed"]:
            return None, f"no per-test results on {side}"
    pr, base = _msgs(c), _msgs(b)
    return sorted(i for i in pr if not _same_failure(pr[i], base.get(i))), None


def _msgs(c):
    msgs = c.get("failed_msgs", {})
    return {i: msgs.get(i) for i in c["failed_ids"]}


CUT_TENSOR = "tensor(?"


def _same_failure(a, b):
    """Whether two signatures are the same failure, a tensor's values aside."""
    if a is None or b is None:
        return False
    a, b = _mask_tensors(a), _mask_tensors(b)
    if a == b:
        return True
    # run_model.py cuts a signature at 1000 characters, inside a tensor whose
    # values print longer in one run than in the other
    return any(
        x.endswith(CUT_TENSOR)
        and len(x) > len(CUT_TENSOR)
        and y.startswith(x[: -len(CUT_TENSOR)])
        for x, y in ((a, b), (b, a))
    )


def _mask_tensors(msg):
    # A tensor's repr in an assertion message can show torch.empty or random
    # values, which differ between two runs of the same failure; the cached base
    # results were signed before this mask, so it applies here, not in run_model.py.
    out, i = [], 0
    while (j := msg.find("tensor(", i)) >= 0:
        depth, k = 0, j + len("tensor")
        while k < len(msg):
            depth += {"(": 1, ")": -1}.get(msg[k], 0)
            if depth == 0:
                break
            k += 1
        if k == len(msg):  # cut inside the tensor
            return "".join(out) + msg[i:j] + CUT_TENSOR
        out.append(msg[i:j] + "tensor(?)")
        i = k + 1
    return "".join(out) + msg[i:]


def _names(ids, n=3):
    # "test.unit.test_contract::test_x[...]" -> "test_contract::test_x[...]"
    short = [
        f"`{cls.rsplit('.', 1)[-1]}::{test}`"
        for cls, _, test in (i.partition("::") for i in ids[:n])
    ]
    return ", ".join(short) + (f" and {len(ids) - n} more" if len(ids) > n else "")


def _test_file(test_id):
    """test.e2e.test_x_server.TestY::test_z -> test_x_server.py"""
    parts = test_id.split("::")[0].split(".")
    if len(parts) > 1 and parts[-1][:1].isupper():
        parts = parts[:-1]  # a unittest class
    return parts[-1] + ".py"


def tests_result(r, name):
    """The verdict of a check that is one pytest run (unit-tests, kernel-tests,
    server-tests): ``result["tests"][name]``, its failures held against the base
    branch's where the job ran them (unit-tests in a PR's `common`)."""
    c = r.get("tests", {}).get(name)
    if c is None:
        return FAIL, "did not run: none of its test files is in the checkout"
    s = f"{c['passed']} passed"
    new, why = compare_base(r, name, c) if c["failed"] else (None, None)
    if new == []:
        # every failure also fails on the base branch, with the same message: the
        # PR's tests pass
        state = WARN
        s += (
            f", {c['failed']} failed, all also on the base branch"
            f" (not this PR's): {_names(c['failed_ids'])}"
        )
    elif c["failed"]:
        state = FAIL
        s += f", **{c['failed']} failed**" + (
            " (timed out)" if c.get("timeout") else ""
        )
        if new is not None:
            s += f" ({len(new)} new: {_names(new)})"
        elif why:
            s += f" (not compared with the base branch: {why})"
        for i in (new or c.get("failed_ids") or [])[:1]:
            s += f"; first: `{i}`: {(c.get('failed_msgs') or {}).get(i, '')[:300]}"
    elif not (c["passed"] or c["skipped"]) and c.get("rc") == 5:
        # every file was there, and the selection ran nothing: a renamed test
        state, s = FAIL, "no test selected"
    else:
        state = PASS
    if c["skipped"]:
        s += f", {c['skipped']} skipped"
    files = sorted({_test_file(i) for i in c.get("ran", [])})
    return state, s + (f" ({', '.join(files)})" if files else "")


def job_section(key, r, why=""):
    """A job's part of the report: (state, text). One table, one row for each check
    the job was given (``result.json["checks"]``), in the order they ran. ``why``:
    why the PR runs the model, and what its check list leaves out (scope.py)."""
    title = f"### {r.get('name') or MODELS.get(key, {}).get('name', key)} (`{key}`)"
    if r.get("not_run"):
        # an earlier job (`common`) failed: this one never started
        return NOT_RUN, f"{title}\n\n⏭️ Not run: {r['not_run']}."
    checks = r.get("checks", {})
    lines = [title, ""]
    if why:
        lines += [f"Runs because {why}.", ""]
    elif r.get("mode") == "nightly" and "server-startup" in checks:
        left_out = [c for c in ("server-speed", "server-accuracy") if c not in checks]
        if left_out:
            lines += [
                f"The nightly does not run {' or '.join(left_out)}. Those run on "
                "every PR that changes this model, and on main every Saturday "
                "(the weekly run).",
                "",
            ]
    lines += versions_block(r)
    states = [c["state"] for c in checks.values()]
    if not (checks or r.get("error")):
        r = {**r, "error": "the job ran no check"}
    if r.get("error"):
        states.append(FAIL)
        lines += [f"❌ {r['error']}", ""]
    if checks:
        lines += ["| | Check | Result | Time |", "|---|---|---|---|"]
    for name, c in checks.items():
        secs = c.get("seconds")
        lines.append(
            f"| {ICON[c['state']]} | `{name}` | {_cell(c.get('detail', ''))} "
            f"| {f'{max(1, round(secs / 60))} min' if secs is not None else '–'} |"
        )
    if r.get("mode") == "weekly":
        off = r.get("accuracy", {}).get("off", {})
        floors = {
            name: round(v["score"] - BASELINE_MARGIN.get(name, 0), 4)
            for name, v in off.items()
            if isinstance(v, dict) and "score" in v
        }
        if floors:
            lines += [
                "",
                f"Suggested `baseline` for `{key}` in `models.py` (off score less the margin): "
                f"`{json.dumps(floors)}`",
            ]
    rows = speed_result(key, r)[2] if r.get("perf", {}).get("on") else []
    if rows:
        left, right = (
            ("off", "on") if r.get("mode") in ("nightly", "weekly") else ("base", "PR")
        )
        lines += [
            "",
            "<details><summary>server-speed (InferenceX fixed length: 8k/1k, range ratio 0.8)</summary>",
            "",
            f"| conc | {left} TPOT p50 (ms) | {right} TPOT p50 (ms) | speedup | {left} tok/s | {right} tok/s | |",
            "|---|---|---|---|---|---|---|",
        ]
        for c, b, p, g, bt, pt, note in rows:
            fmt = lambda v: f"{v:.2f}" if v is not None else "–"  # noqa: E731
            sp = f"{1 + g:.3f}×" if g is not None else "–"
            lines.append(
                f"| {c} | {fmt(b)} | {fmt(p)} | {sp} | {fmt(bt)} | {fmt(pt)} | {note} |"
            )
        lines.append("\n</details>")
    main = r.get("mode") in ("nightly", "weekly")
    for side, label in (("base", "base"), ("pr", "main" if main else "PR")):
        for x in r.get("kernel_speed", {}).get(side, []):
            tail = "\n".join(x["tail"].splitlines()[-25:])
            lines += [
                "",
                f"<details><summary>kernel-speed, {label}: <code>{x['cmd']}</code> (exit {x['rc']})</summary>",
                "",
                "```",
                tail,
                "```",
                "</details>",
            ]
    return worst(*states), "\n".join(lines)


def versions_block(r):
    """What the job ran on (``result.json["versions"]``): the node and the SGLang
    and sgl-amd-mono commits in sight, the rest folded. A job that ended before
    it read them still shows its node."""
    v = {k: str(x).replace("`", "'") for k, x in r.get("versions", {}).items()}
    about = [f"Node `{v.get('node') or r.get('node', '?')}`"]
    about += [f"{k} `{v[k]}`" for k in ("SGLang", "sgl-amd-mono") if k in v]
    if r.get("baseline"):
        about.append(f"speed baseline: {r['baseline']}")
    if not (v or "node" in r):
        return []
    lines = [" · ".join(about), ""]
    if v:
        folded = " · ".join(f"{k} `{x}`" for k, x in v.items())
        lines += [f"<details><summary>Versions</summary>\n\n{folded}\n\n</details>", ""]
    return lines


def _cell(text):
    """``text`` as one cell of a markdown table."""
    return " ".join(str(text).split()).replace("|", "\\|")


def best_gain(key, r):
    """The best median-TPOT gain, base → PR, over the concurrencies the job
    measured, and where: (gain, concurrency), or None. A [Perf] PR's gain is often
    at a concurrency outside the gate list."""
    m, perf = MODELS.get(key, {}), r.get("perf", {})
    base, new = perf.get("base", {}), perf.get("on", {})
    gains = [
        (base[str(c)]["median_tpot_ms"] / new[str(c)]["median_tpot_ms"] - 1, c)
        for c in r.get("concurrency") or m.get("concurrency", [])
        if isinstance(base.get(str(c)), dict)
        and isinstance(new.get(str(c)), dict)
        and base[str(c)].get("median_tpot_ms")
        and new[str(c)].get("median_tpot_ms")
    ]
    return max(gains, default=None)


# Set by --not-run: why the jobs without a result never started (an earlier job of
# the PR test failed)
NOT_RUN_WHY = ""


def load(results: Path, key):
    p = results / key / "result.json"
    if not p.exists():
        if NOT_RUN_WHY:
            return {"model": key, "not_run": NOT_RUN_WHY}
        return {"model": key, "error": "no result.json: the job did not finish"}
    r = json.loads(p.read_text())
    if not (r.get("finished") or r.get("error")):
        r["error"] = (
            "the job ended before its checks finished (its time limit, or the cluster)"
        )
    # a row for every check of the job, and no other
    assert set(r.get("checks", {})) <= set(CHECKS), sorted(r["checks"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--scope")
    ap.add_argument(
        "--nightly",
        action="store_true",
        help="every model in --results (nightly or weekly)",
    )
    ap.add_argument("--title", default="AMD nightly (main)")
    ap.add_argument(
        "--expect",
        default="",
        help="nightly: the models the run started, comma-separated (one without a result fails)",
    )
    ap.add_argument("--model", help="judge one model only (its job's status)")
    ap.add_argument("--run-url", default="")
    ap.add_argument("--out")
    ap.add_argument(
        "--not-run",
        default="",
        help="PR test: why the jobs without a result never started (an earlier job failed)",
    )
    args = ap.parse_args()
    global NOT_RUN_WHY
    NOT_RUN_WHY = args.not_run
    results = Path(args.results)

    if args.model:
        state, text = job_section(args.model, load(results, args.model))
        print(text)
        sys.exit(1 if state == FAIL else 0)

    run = f" · [run]({args.run_url})" if args.run_url else ""
    if args.nightly:
        found = (
            {p.name for p in results.iterdir() if p.is_dir()}
            if results.is_dir()
            else set()
        )
        keys = sorted(found | {k for k in args.expect.split(",") if k})
        states, sections = [], []
        for key in keys:
            s, text = job_section(key, load(results, key))
            states.append(s)
            sections.append(text)
        overall = worst(*states)
        head = [
            MARKER,
            f"## {args.title}: {ICON[overall]}",
            "",
            f"Models: {', '.join(f'`{k}`' for k in keys)}{run}",
        ]
    else:
        scope = json.loads(Path(args.scope).read_text())
        needs_gain = scope["needs_gain"]
        rules = scope["rules"]
        states, sections, rule_rows = [], [], []
        not_run = []
        for key in sorted(scope["models"]):
            r = load(results, key)
            not_run += [key] if r.get("not_run") else []
            s, text = job_section(key, r, scope["models"][key]["why"])
            states.append(s)
            sections.append(text)
            # the check that stopped the job, up here too
            for name, c in r.get("checks", {}).items():
                if c["state"] == FAIL:
                    rule_rows.append(
                        (f"`test ({key})`: `{name}`", FAIL, c.get("detail", "")[:300])
                    )
                    break
        if not_run:
            # they are no pass: nothing ran
            jobs = ", ".join(f"`test ({k})`" for k in not_run)
            rule_rows.append((f"Not run: {jobs}", FAIL, NOT_RUN_WHY))
        rule_rows += [
            ("Rules: CODEOWNERS", *rules["codeowners"]),
            ("Doc", *rules["doc"]),
        ]
        if "new_model" in rules:
            rule_rows.append(("New model", *rules["new_model"]))
        if needs_gain:
            gains = {
                k: g
                for k in scope["models"]
                if k in MODELS and (g := best_gain(k, load(results, k))) is not None
            }
            if not gains:
                rule_rows.append(
                    ("Speed gain (for reference)", INFO, "no model has a speed result")
                )
            else:
                k, (g, c) = max(gains.items(), key=lambda kv: kv[1])
                rule_rows.append(
                    (
                        "Speed gain (for reference)",
                        INFO,
                        f"best median-TPOT gain measured here {g:+.1%} (`{k}`, at conc {c}); "
                        "the author's numbers in the PR are what show the speedup",
                    )
                )
        states += [s for _, s, _ in rule_rows]
        overall = worst(*states)
        gain_note = (
            f"`[{scope['title_type']}]` PR: the author shows the speedup; this test checks for no loss over {PERF_LOSS:.0%} and shows the gain it measures."
            if needs_gain
            else f"`[{scope['title_type'] or '?'}]` PR: no speed gain needed; no loss over {PERF_LOSS:.0%}."
        )
        head = [
            MARKER,
            f"## AMD PR test: {ICON[overall]}",
            "",
            f"Models: {', '.join(f'`{k}`' for k in sorted(scope['models']))} · {gain_note}{run}",
            "",
            "| | | Result |",
            "|---|---|---|",
        ]
        head += [f"| {ICON[s]} | {n} | {_cell(t)} |" for n, s, t in rule_rows]
    report = "\n".join(head) + "\n\n" + "\n\n".join(sections) + "\n"
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    sys.exit(1 if overall == FAIL else 0)


if __name__ == "__main__":
    main()
