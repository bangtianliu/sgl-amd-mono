"""The serving tests' shared suite (``test/e2e/_base.py``), on CPU: every model's file
has or waives each standard check, and the log reading the checks rest on reads
lines copied from CI server logs (host names replaced).
"""

import ast
import importlib.util
import logging
import re
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest

E2E = Path(__file__).resolve().parents[1] / "e2e"


def _load_base():
    spec = importlib.util.spec_from_file_location("_base", E2E / "_base.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base()

# --- every model has or waives each standard check ---------------------------

# Files not built on _base.py yet; each leaves this list with its migration.
NOT_MIGRATED = (
    "test_deepseek_v41_server.py",
    "test_glm53_flash_server.py",
    "test_glm53_server.py",
    "test_minimax_m31_server.py",
    "test_minimax_m3_server.py",
    "test_qwen35_a17b_fp8_mtp_server.py",
    "test_qwen35_a17b_fp8_server.py",
    "test_qwen38_a95b_mxfp4_server.py",
    "test_qwen38_flash_next_server.py",
)


def _suite_classes(path: Path, seen: dict) -> dict:
    """{class: the _base.py classes among its bases, inherited ones included}, for
    every class of a test/e2e file, from its source alone (no SGLang import)."""
    if path in seen:
        return seen[path]
    classes = seen.setdefault(path, {})
    base_modules, base_names, siblings, sibling_names = set(), {}, {}, {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name
                if alias.name == "_base":
                    base_modules.add(name)
                elif (E2E / f"{alias.name}.py").exists():
                    siblings[name] = E2E / f"{alias.name}.py"
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                if node.module == "_base":
                    base_names[name] = alias.name
                elif (E2E / f"{node.module}.py").exists():
                    sibling_names[name] = (E2E / f"{node.module}.py", alias.name)
        elif isinstance(node, ast.ClassDef):
            found = set()
            for b in node.bases:
                if isinstance(b, ast.Name):
                    if b.id in base_names:
                        found.add(base_names[b.id])
                    elif b.id in sibling_names:
                        file, name = sibling_names[b.id]
                        found |= _suite_classes(file, seen).get(name, set())
                    found |= classes.get(b.id, set())
                elif isinstance(b, ast.Attribute) and isinstance(b.value, ast.Name):
                    if b.value.id in base_modules:
                        found.add(b.attr)
                    elif b.value.id in siblings:
                        file = siblings[b.value.id]
                        found |= _suite_classes(file, seen).get(b.attr, set())
            classes[node.name] = found
    return classes


def _has(path: Path) -> set:
    """The _base.py classes a file's test classes are built from."""
    classes = _suite_classes(path, {})
    return set().union(*(v for name, v in classes.items() if name.startswith("Test")))


def _waived(path: Path) -> dict:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "WAIVED" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return {}


SERVER_TESTS = sorted(p.name for p in E2E.glob("test_*_server.py"))


@pytest.mark.parametrize("name", [n for n in SERVER_TESTS if n not in NOT_MIGRATED])
def test_a_model_has_or_waives_each_standard_check(name):
    """A serving file that leaves the fault or routing check out without saying so
    passes all of its own tests; the omission shows only here."""
    has, waived = _has(E2E / name), _waived(E2E / name)
    standard = set(base.STANDARD)
    missing = standard - has - set(waived)
    assert not missing, (
        f"{name} neither has nor waives {sorted(missing)}: put the _base.py class "
        "on a test class, or give the reason in WAIVED"
    )
    assert set(waived) <= standard, f"{name} waives what is not a standard check"
    assert not set(waived) & has, f"{name} waives a check it has"
    assert all(isinstance(why, str) and why.strip() for why in waived.values())


def test_a_file_listed_as_not_migrated_does_not_use_the_suite():
    """A migrated file left in the list would skip the check above."""
    assert set(NOT_MIGRATED) <= set(SERVER_TESTS)
    assert [name for name in NOT_MIGRATED if _has(E2E / name)] == []


# --- the routing line --------------------------------------------------------

ROUTING_LOG = """\
monokernel deepseek_v41_hip on gfx950 runs target_verify steps of batch size [1, 2, 3, 4, 5, 6, 7, 8] x 6 tokens (8 of 12 captured decode graphs); every other step runs the standard path
monokernel glm53_hip on gfx950 runs decode steps of batch size [1, 2, 3, 4, 5, 6, 7, 8] (8 of 16 captured decode graphs); every other step runs the standard path
monokernel glm53_hip on gfx950 runs target_verify steps of batch size [1, 2] x 4 tokens; every other step runs the standard path
"""


@pytest.mark.parametrize(
    "route, is_logged",
    [
        (("target_verify", range(1, 9), 6, "deepseek_v41_hip"), True),
        (("target_verify", range(1, 9), None, "deepseek_v41_hip"), True),
        (("target_verify", [1, 2], 4, None), True),
        (("decode", range(1, 9), 1, "glm53_hip"), True),
        # fewer batch sizes, another token count, another spec's or mode's steps
        (("target_verify", range(1, 8), 6, "deepseek_v41_hip"), False),
        (("target_verify", range(1, 9), 5, "deepseek_v41_hip"), False),
        (("decode", range(1, 9), 1, "deepseek_v41_hip"), False),
        (("decode", [1, 2], 1, "glm53_hip"), False),
    ],
)
def test_a_route_matches_only_its_own_line_of_a_server_log(route, is_logged):
    """A pattern that matched a line of other batch sizes or tokens would pass a
    server that routes fewer steps than its test names."""
    pattern = base.routes_pattern(base.Route(*route))
    assert bool(re.search(pattern, ROUTING_LOG)) is is_logged


# --- a stopped launch in the log ---------------------------------------------

# ROCm's two reports of one fault, from a Qwen3.8-Flash-Next and a Qwen3.5 server
STOPPED = (
    ":0:rocdevice.cpp            :3905: 2598160797240 us:  Memory Fault Error [host: node-a, GPU index: 0, faulting addr: 0x0, kernel: aiter::qwen38_flash_next_layers_s4_r1_pg_f0_b1]",
    "Memory access fault by GPU node-2 (Agent handle: 0xd7c1b70) on address (nil). Reason: Unknown.",
    ":0:rocdevice.cpp            :3905: 1906975095946 us:  Memory Fault Error [host: node-a, GPU index: 2, faulting addr: 0x0, kernel: qwen35_fp8_phase_1_r2_tp4]",
    # two ranks' reports written into each other (GLM-5.3-Flash, DeepSeek-V4.1)
    ":0:rocdevice.cpp            :3905: 2190142968773 us:  Memory Fault Error [host: node-a, GPU index: 4, faulting addr:Memory access fault by GPU node-8 (Agent handle: 0x13e21b10) on address (nil). Reason: Unknown.",
    ":0:rocdevice.cpp            :3905: 2413409627188 us:  Memory Fault Error [host: node-a, GPU index: 1, faulting addr::0:rocdevice.cpp            :3905: 2413409627202 us:  Memory Fault Error [host: node-a, GPU index: 3, faulting addr: 0x0, kernel: aiter::dsv41_mono_k2_s8_tp4_c0_i0]",
)
# The same two reports at an address a launch computed. No CI log has one (the
# launches stop at 0), so these are the lines above with the address replaced.
RAN_ON = (
    ":0:rocdevice.cpp            :3905: 2598160797240 us:  Memory Fault Error [host: node-a, GPU index: 0, faulting addr: 0x00007f3a5c001000, kernel: aiter::qwen38_flash_next_layers_s4_r1_pg_f0_b1]",
    "Memory access fault by GPU node-2 (Agent handle: 0xd7c1b70) on address 0x7f3a5c001000. Reason: Unknown.",
)


@pytest.mark.parametrize("line", STOPPED)
def test_a_stopped_launch_reads_as_a_fault_at_address_zero(line):
    """Four copies of this regex had drifted: one read only the first spelling, and
    none may take the agent handle on the second for the address."""
    assert base.STOP_AT_NULL.search(line)
    assert base.fault_addresses(line) == [0]


@pytest.mark.parametrize("line", RAN_ON)
def test_a_fault_at_another_address_is_not_a_stop(line):
    """A launch that ran on after a failed wait faults at an address it computed;
    reading its leading zeros as address 0 would pass it."""
    assert not base.STOP_AT_NULL.search(line)
    assert base.fault_addresses(line) == [0x7F3A5C001000]


def test_the_kernels_named_are_those_that_stopped_at_zero():
    assert base.stopped_kernels("\n".join(STOPPED + RAN_ON)) == {
        "aiter::qwen38_flash_next_layers_s4_r1_pg_f0_b1",
        "qwen35_fp8_phase_1_r2_tp4",
        "aiter::dsv41_mono_k2_s8_tp4_c0_i0",
    }


class _Writer:
    """A server writing its log between polls: each sleep appends the next piece
    and moves the clock on."""

    def __init__(self, path: Path, pieces: list):
        self.path, self.pieces, self.now = path, list(pieces), 0.0
        path.write_text("")

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.pieces:
            with open(self.path, "a") as f:
                f.write(self.pieces.pop(0))

    def wait(self, pattern, timeout_s, **kw):
        return base.wait_for_log(
            str(self.path),
            pattern,
            timeout_s,
            clock=lambda: self.now,
            sleep=self.sleep,
            **kw,
        )


def test_a_report_is_read_once_its_line_is_whole(tmp_path):
    """A poll can land inside a line. The start of RAN_ON's address reads as
    address 0 until the rest of it is written."""
    cut = RAN_ON[0].index("0x0") + 3
    log = _Writer(
        tmp_path / "server.log",
        [RAN_ON[0][:cut], RAN_ON[0][cut:] + "\n", STOPPED[0] + "\n"],
    )
    match = log.wait(base.STOP_AT_NULL, 60)
    assert match is not None and match.string == STOPPED[0]


def test_no_report_by_the_deadline_is_none(tmp_path):
    """Reports from before ``start`` (an earlier request's) do not count, and the
    wait ends at its deadline however long the server stays up."""
    log = _Writer(tmp_path / "server.log", [])
    log.path.write_text(STOPPED[0] + "\n")
    start = log.path.stat().st_size
    assert log.wait(base.STOP_AT_NULL, 10, start=start, poll_s=2) is None
    assert log.now == 10
    assert log.wait(base.STOP_AT_NULL, 10) is not None


def test_the_last_read_takes_a_line_without_its_newline(tmp_path):
    """A server killed mid-line leaves its last report without a newline; the read
    after ``until`` holds still finds it."""
    log = _Writer(tmp_path / "server.log", ["starting\n", STOPPED[1]])
    match = log.wait(base.STOP_AT_NULL, 600, until=lambda: not log.pieces)
    assert match is not None and log.now < 600


class _FaultedServer:
    """A server for ``assert_fault_stops`` without a GPU: its log has ``started``
    at launch and gains ``report`` once the request is in; the request ends with
    ``answer`` (a /generate body), or fails when the server is stopped."""

    def __init__(self, tmp_path, monkeypatch, started, report, answer=None):
        self.log_path = str(tmp_path / "server.log")
        self.report, self.answer = report, answer
        self.stopped = threading.Event()
        Path(self.log_path).write_text(started)
        monkeypatch.setattr(base, "launch", lambda recipe, **kw: self)
        monkeypatch.setattr(base, "url", lambda: "http://server")
        monkeypatch.setattr(base.requests, "post", self.post)

    def log(self):
        return Path(self.log_path).read_text()

    def stop(self):
        self.stopped.set()
        return self.log()

    def post(self, url, json, timeout):
        with open(self.log_path, "a") as f:
            f.write(self.report)
        if self.answer is not None:
            return SimpleNamespace(status_code=200, json=lambda: self.answer)
        self.stopped.wait(timeout)
        raise base.requests.ConnectionError("the server is gone")


ARMED = (
    "monokernel fault injection armed: rank 1 stalls its wait at site 1 once the "
    "epoch reaches 10 (SGLANG_AMD_MONO_FAULT_INJECT)\n"
)


@pytest.mark.parametrize(
    "started, report, answer, failure",
    [
        (ARMED, STOPPED[0] + "\n" + STOPPED[1] + "\n", None, None),
        # the server answered the request the stall should have ended
        (ARMED, "", {"text": "Lighthouses"}, "tokens reached the client"),
        (ARMED, STOPPED[0] + "\n", [{"text": ""}, {"text": "L"}], "tokens reached"),
        # a server that hangs or dies another way is not a stop
        (
            ARMED,
            "Fatal Python error: Aborted\n",
            None,
            "no launch stopped at address 0",
        ),
        (ARMED, STOPPED[0] + "\n" + RAN_ON[1] + "\n", None, "0x7f3a5c001000"),
        ("", STOPPED[0] + "\n", None, "no rank armed"),
    ],
    ids=[
        "stopped",
        "answered",
        "answered-after-a-stop",
        "no-stop",
        "ran-on",
        "unarmed",
    ],
)
def test_the_fault_check_passes_only_a_stop_at_zero_without_tokens(
    tmp_path, monkeypatch, started, report, answer, failure
):
    """The check's halves are independent: tokens that reach the client fail it
    whatever the log says, and so does a log without a stop at address 0."""
    _FaultedServer(tmp_path, monkeypatch, started, report, answer)
    monkeypatch.setattr(base, "STOP_SETTLE_S", 0.1)
    monkeypatch.setattr(base, "STOP_POLL_S", 0.02)
    fault = base.FaultInject("1:1:10", watchdog_s=20, prompts=2, within_s=1)

    def check():
        base.assert_fault_stops(unittest.TestCase(), base.Recipe("m", {}, []), fault)

    if failure is None:
        check()
    else:
        with pytest.raises(AssertionError, match=failure):
            check()


# --- the guard's armed line --------------------------------------------------


def test_an_armed_fault_injection_logs_the_one_line_the_fault_check_reads(
    monkeypatch, caplog
):
    """The fault check looks for this line before it sends its request; the guard
    asks for the injection at every build, and a server without it logs nothing."""
    # flydsl and aiter, which a CPU runner may lack
    guard = pytest.importorskip("sgl_amd_mono.common.guard")
    guard._log_armed.cache_clear()
    with caplog.at_level(logging.INFO, logger=guard.logger.name):
        monkeypatch.delenv(base.FAULT_ENV, raising=False)
        assert guard.fault_injection(1) is None
        monkeypatch.setenv(base.FAULT_ENV, "1:3:20")
        assert guard.fault_injection(0) is None
        assert caplog.records == []
        assert guard.fault_injection(1) == (3, 20)
        assert guard.fault_injection(1) == (3, 20)
    [armed] = caplog.records
    assert base.FAULT_ARMED.search(armed.getMessage()).groups() == ("1", "3", "20")
