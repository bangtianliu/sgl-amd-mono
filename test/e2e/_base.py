"""The standard serving suite: what every ``test_<model>_server.py`` is built from.

A served model gets the checks named in ``STANDARD`` by putting the class of each on
a test class of its own, with a small configuration (its recipe, the steps its
launches run, its bounds, where a fault is injected):

``Routes``          the tested batches run the launches, read from the server's log
``MatchesPrefill``  the tokens of covered steps, scored again by SGLang's prefill (KL)
``CheckMode``       ``SGLANG_AMD_MONO_CHECK``: every launch against SGLang's own layer
``Fault``           a stalled wait stops the launches at address 0 with no token sent

A file that leaves one out says why in ``WAIVED`` (``{"CheckMode": "reason"}``);
``test/unit/test_e2e_standard_suite.py`` fails a file that does neither. The checks
only some models have are here too: ``HiddenStates``, ``gsm8k``, ``accept_length``,
``passkey_answer``.

Every name of SGLang's or ROCm's that a serving test reads (a flag, an endpoint, a
log line) is spelled once, in this file. SGLang's test helpers are imported where
they are used, so the unit tests of the log reading import this file on a CPU runner.
"""

import dataclasses
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Optional, Sequence

import requests

# The checks every served model has or waives, by class name.
STANDARD = ("Routes", "MatchesPrefill", "CheckMode", "Fault")

GFX950 = "gfx950"
# SGLang's names
MONOKERNEL_FLAG = "--enable-amd-monokernel"
SERVER_INFO = "/server_info"
EAGER_STEPS = ("--disable-decode-cuda-graph", "--disable-prefill-cuda-graph")
# What SGLang and ROCm write of a GPU fault before the process ends: each rank's
# VRAM as a core file, a py-spy dump of each scheduler, and a wait for both. A test
# that faults the GPUs on purpose reads none of them.
CRASH_DUMPS_OFF = {
    "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
    "SGLANG_PYSPY_DUMP_BEFORE_CRASH": "0",
    "SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "0",
}
# this package's names
CHECK_ENV = "SGLANG_AMD_MONO_CHECK"
FAULT_ENV = "SGLANG_AMD_MONO_FAULT_INJECT"
# A directory to write every server's log to, and keep it. Unset, a log is a
# temporary file that is removed when its server stops, and kept when it never starts.
LOG_DIR_ENV = "SGLANG_AMD_MONO_E2E_LOG_DIR"

# sgl_amd_mono.common.guard's line when a rank's build compiles the stall in
FAULT_ARMED = re.compile(
    r"monokernel fault injection armed: rank (\d+) stalls its wait at site (\d+) "
    r"once the epoch reaches (\d+)"
)
# ROCm's two reports of a GPU memory fault: "Memory Fault Error [..., faulting addr:
# 0x0, kernel: <name>]" and "Memory access fault by GPU ... on address (nil)". A
# launch that stops itself stores to the null page (guard.stop_launch), so its
# address is 0.
_FAULT = re.compile(
    r"faulting addr: (0x[0-9a-fA-F]+)(?:, kernel: ([^\]\s]+)\])?"
    r"|on address \(?(nil|0x[0-9a-fA-F]+)\)?"
)
STOP_AT_NULL = re.compile(
    r"faulting addr: 0x0+(?![0-9a-fA-F])|on address \(?(?:nil|0x0+(?![0-9a-fA-F]))"
)
# how long a faulted server gets to drop the client's request before the test stops it
STOP_SETTLE_S = 60
STOP_POLL_S = 2.0

RECORD = "The river valley archive lists the flood height of every year. "
# sgl-eval with the model's own sampling and thinking
SAMPLED_WITH_THINKING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "seed": 42,
    "sgl_eval_thinking": True,
}


def url() -> str:
    from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

    return DEFAULT_URL_FOR_TEST


def gfx950_gpus() -> int:
    """The gfx950 GPUs this process sees: 0 on another GPU or without HIP."""
    import torch

    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if GFX950 not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


@dataclasses.dataclass(frozen=True)
class Recipe:
    """A server the tests launch: a ``<model>_server.py`` recipe, whose ``args``
    leave ``--enable-amd-monokernel`` out."""

    model: str
    env: dict
    args: Sequence[str]
    launch_timeout: int = 3600
    # called with the server's environment before each launch: may add to it, or
    # raise to refuse the launch
    prepare_env: Optional[Callable[[dict], None]] = None


def _tail(text: str, chars: int = 4000) -> str:
    return text[-chars:]


class Server:
    """A launched server and the one file its stdout and stderr go to."""

    def __init__(self, process, log_path: str, sinks: tuple, keep_log: bool) -> None:
        self.process, self.log_path = process, log_path
        self._sinks, self._keep_log = sinks, keep_log

    def log(self) -> str:
        return Path(self.log_path).read_text(errors="replace")

    def stop(self) -> str:
        """Stop the server and every process under it; its whole log."""
        from sglang.test.test_utils import terminate_and_kill_process_tree

        terminate_and_kill_process_tree(self.process)
        for sink in self._sinks:
            sink.close()
        log = self.log()
        if not self._keep_log:
            os.unlink(self.log_path)
        return log


def launch(
    recipe: Recipe, *, extra_env: Optional[dict] = None, extra_args: Sequence[str] = ()
) -> Server:
    """Start ``recipe`` with the monokernels on and wait until it serves. A server
    that does not start raises with the end of its log, and the log is kept."""
    from sglang.test.test_utils import popen_launch_server

    # dumps off for every test server: a GPU fault otherwise writes a core of each
    # rank's device memory into the working directory (hundreds of GB a rank)
    env = {**os.environ, **CRASH_DUMPS_OFF, **recipe.env, **(extra_env or {})}
    if recipe.prepare_env is not None:
        recipe.prepare_env(env)
    log_dir = os.environ.get(LOG_DIR_ENV)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    fd, log_path = tempfile.mkstemp(
        prefix="sgl-amd-mono-e2e-", suffix=".log", dir=log_dir or None
    )
    os.close(fd)
    # two appending handles, so each stream's lines land whole and in order
    sinks = (open(log_path, "a"), open(log_path, "a"))
    try:
        process = popen_launch_server(
            recipe.model,
            url(),
            timeout=recipe.launch_timeout,
            other_args=[*recipe.args, MONOKERNEL_FLAG, *extra_args],
            env=env,
            return_stdout_stderr=sinks,
        )
    except Exception as e:
        for sink in sinks:
            sink.close()
        log = Path(log_path).read_text(errors="replace")
        raise RuntimeError(
            f"the server did not start ({e}); its log is kept at {log_path} and "
            f"ends:\n{_tail(log)}"
        ) from e
    return Server(process, log_path, sinks, keep_log=bool(log_dir))


def generate(payload: dict, timeout: float = 600) -> requests.Response:
    """POST /generate, raising on an HTTP error."""
    r = requests.post(url() + "/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    return r


def records(n: int, repeats: int = 1) -> list:
    """``n`` prompts that differ from their first token: one step of ``n`` rows."""
    return [f"Record {i}. " + RECORD * repeats for i in range(n)]


def server_info() -> dict:
    return requests.get(url() + SERVER_INFO, timeout=60).json()


def accept_length() -> float:
    """The mean tokens a speculative step accepted since the server started."""
    return server_info()["internal_states"][0]["avg_spec_accept_length"]


def server_arg_in_log(name: str, value: str) -> str:
    """How SGLang's startup dump of its resolved arguments prints one of them."""
    return f"'{name}': '{value}'"


def gsm8k(
    model: str,
    *,
    style: str,
    parallel: int,
    max_tokens: int,
    questions: int = 200,
    **options,
) -> dict:
    """GSM8K on the test server, ``parallel`` requests at a time: the scorer's
    metrics, with the accuracy under ``"score"`` whatever the scorer calls it.

    ``style`` is the scorer: ``"few_shot"`` (completion prompts of ``shots`` worked
    examples), ``"chat"`` (SGLang's chat scorer) or ``"sgl_eval"`` (sgl-eval);
    ``options`` are the scorer's other arguments (``SAMPLED_WITH_THINKING``)."""
    if style == "few_shot":
        from sglang.test.few_shot_gsm8k import run_eval as few_shot

        metrics = few_shot(
            SimpleNamespace(
                num_shots=options.pop("shots"),
                data_path=None,
                num_questions=questions,
                max_new_tokens=max_tokens,
                parallel=parallel,
                host="127.0.0.1",
                port=int(url().split(":")[-1]),
                **options,
            )
        )
        return {**metrics, "score": metrics["accuracy"]}
    if style == "chat":
        from sglang.test.run_eval import run_eval as scorer
    elif style == "sgl_eval":
        from sglang.test.sgl_eval_utils import run_sgl_eval as scorer
    else:
        raise ValueError(f"no GSM8K scorer {style!r}")
    return scorer(
        SimpleNamespace(
            base_url=url(),
            model=model,
            eval_name="gsm8k",
            num_examples=questions,
            num_threads=parallel,
            max_tokens=max_tokens,
            **options,
        )
    )


def lm_head(model: str):
    """The checkpoint's LM head [vocab, hidden]."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    def path(name):
        if os.path.isdir(model):
            return os.path.join(model, name)
        return hf_hub_download(model, name)

    with open(path("model.safetensors.index.json")) as f:
        index = json.load(f)
    with safe_open(path(index["weight_map"]["lm_head.weight"]), "pt") as f:
        return f.get_tensor("lm_head.weight")


def hidden_states_give_tokens(model: str, outputs: list) -> tuple:
    """Of the decode rows /generate returned hidden states for, how many give the
    sampled token as the argmax of the LM head: (hits, rows)."""
    import torch

    head = lm_head(model).float()
    hits = rows = 0
    for out in outputs:
        # hidden_states[0] is the prefill's block; row i the step sampling token i
        decode = out["meta_info"]["hidden_states"][1:]
        got = (torch.tensor(decode) @ head.T).argmax(-1)
        want = torch.tensor(out["output_ids"][1 : 1 + len(decode)])
        hits += int((got == want).sum())
        rows += len(decode)
    return hits, rows


def passkey_answer(model: str, prompt: list, passkey: str) -> str:
    """What the server answers when asked for a passkey stated a fifth into
    ``prompt`` (token ids): every answering step must reach back to it."""
    from sglang.srt.hf_transformers.tokenizer import get_tokenizer

    tok = get_tokenizer(model, trust_remote_code=True)
    cut = len(prompt) // 5
    needle = tok.encode(
        f" The passkey is {passkey}. Remember it: {passkey}. ",
        add_special_tokens=False,
    )
    question = tok.encode(
        " What is the passkey? The passkey is", add_special_tokens=False
    )
    r = requests.post(
        url() + "/generate",
        json={
            "input_ids": prompt[:cut] + needle + prompt[cut:] + question,
            "sampling_params": {"temperature": 0, "max_new_tokens": 16},
        },
        timeout=600,
    )
    return r.json()["text"]


def check_values(fields: Iterable[str]) -> dict:
    """The ``name=value`` numbers of check-mode lines, by name, each name's range
    printed."""
    values = {}
    for line in fields:
        for name, v in re.findall(r"(\S+)=(\S+)", line):
            values.setdefault(name, []).append(float(v))
    for name, vs in sorted(values.items()):
        print(f"{name}: min {min(vs):.6g} max {max(vs):.6g} ({len(vs)} checks)")
    return values


def run_check_mode(
    recipe: Recipe, traffic: Callable[[], None], extra_args: Sequence[str] = ()
) -> str:
    """A server with ``SGLANG_AMD_MONO_CHECK`` on for the length of ``traffic()``:
    its log, in which every checked launch left a line."""
    server = launch(recipe, extra_env={CHECK_ENV: "1"}, extra_args=extra_args)
    try:
        traffic()
    finally:
        log = server.stop()
    return log


# --- routing -----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Route:
    """Steps the launches must run: every batch size of ``batch_sizes``, of
    ``tokens`` tokens a request (None: any number above 1), in ``mode`` ("decode"
    or "target_verify"). ``spec``: the spec that runs them (None: any)."""

    mode: str
    batch_sizes: Sequence[int]
    tokens: Optional[int] = 1
    spec: Optional[str] = None


def routes_pattern(route: Route) -> str:
    """The regex of SGLang's line for ``route``, which it logs once the decode
    graphs are captured (``sglang.srt.kernel_plugins.amd.binding``)."""
    who = f"monokernel {re.escape(route.spec)} on {GFX950} " if route.spec else ""
    sizes = re.escape(str(list(route.batch_sizes)))
    if route.tokens is None:
        tokens = r" x \d+ tokens"
    else:
        tokens = f" x {route.tokens} tokens" if route.tokens > 1 else ""
    return f"{who}runs {route.mode} steps of batch size {sizes}{tokens}"


def routing_lines(log: str) -> list:
    """Every line of ``log`` that says which steps run monokernels, SGLang's and
    this package's alike."""
    return sorted(set(re.findall(r"monokernel [^\n]* runs [^\n]*", log)))


def assert_routes(test, log: str, routes: Sequence[Route], lines: Sequence[str] = ()):
    """Each of ``routes`` is in ``log``, and each of ``lines`` (this package's own
    routing lines, for the steps SGLang does not report: a draft's)."""
    found = "\n".join(routing_lines(log)) or "no routing line"
    for route in routes:
        test.assertTrue(
            re.search(routes_pattern(route), log),
            f"not in the log: {route}; it has:\n{found}",
        )
    for line in lines:
        test.assertTrue(line in log, f"not in the log: {line!r}; it has:\n{found}")


# --- a stalled wait ----------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FaultInject:
    """One injected stall and the request that runs into it."""

    # SGLANG_AMD_MONO_FAULT_INJECT, rank:site:after: the rank whose wait at
    # ``site`` stalls once its epoch reaches ``after`` (past the server's startup)
    spec: str
    # --watchdog-timeout; a wait's deadline is half of it (60 s at most). None:
    # the recipe's
    watchdog_s: Optional[int] = None
    prompts: int = 1  # the requests of the stalled step
    max_new_tokens: int = 1024
    # the stop must be in the log this long after the request is sent
    within_s: int = 300
    # a regex a stopped kernel's name matches, when ROCm names the kernels
    kernel: Optional[str] = None


def wait_for_log(
    path: str,
    pattern: re.Pattern,
    timeout_s: float,
    *,
    start: int = 0,
    until: Optional[Callable[[], bool]] = None,
    poll_s: float = STOP_POLL_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Optional[re.Match]:
    """The first match of ``pattern`` in a line of the growing file ``path``, read
    from byte ``start``: None once ``timeout_s`` passes, or once ``until()`` holds,
    each after one last read. A line is searched when its newline is there, or at
    the last read."""
    deadline = clock() + timeout_s
    offset, pending = start, b""
    while True:
        is_last = clock() >= deadline or (until is not None and until())
        with open(path, "rb") as f:
            f.seek(offset)
            chunk = f.read()
        offset += len(chunk)
        whole, newline, rest = (pending + chunk).rpartition(b"\n")
        if is_last:
            whole, rest = whole + newline + rest, b""
        match = pattern.search(whole.decode(errors="replace"))
        if match is not None or is_last:
            return match
        pending = rest
        sleep(poll_s)


def fault_addresses(log: str) -> list:
    """The address of every GPU memory fault ROCm reported in ``log``."""
    return [
        0 if (a or b) == "nil" else int(a or b, 16) for a, _, b in _FAULT.findall(log)
    ]


def stopped_kernels(log: str) -> set:
    """The kernels ROCm names as faulting at address 0."""
    return {k for a, k, _ in _FAULT.findall(log) if k and int(a, 16) == 0}


def assert_fault_stops(test, recipe: Recipe, fault: FaultInject) -> None:
    """A stalled wait stops the launches at address 0, and no token of the failed
    step reaches the client.

    The server runs with ``fault`` compiled into one rank's launches (the guard
    logs that it is armed) and takes one long request. At the wait's deadline the
    stalled rank stops its launch with a store to the null page and flags its
    peers, which stop the same way: ROCm reports each as a memory fault at address
    0, and that report is what this waits for. The server's own exit is not: after
    a GPU fault it is SGLang's and ROCm's teardown, minutes of it on some images,
    so the test stops the server itself.
    """
    watchdog = (
        () if fault.watchdog_s is None else ("--watchdog-timeout", fault.watchdog_s)
    )
    server = launch(
        recipe,
        extra_env={FAULT_ENV: fault.spec},
        extra_args=[str(arg) for arg in watchdog],
    )
    texts = []

    def request():
        text = "Write a long essay about lighthouses."
        try:
            r = requests.post(
                url() + "/generate",
                json={
                    "text": text if fault.prompts == 1 else [text] * fault.prompts,
                    "sampling_params": {
                        "max_new_tokens": fault.max_new_tokens,
                        "temperature": 0,
                        "ignore_eos": True,
                    },
                },
                timeout=fault.within_s + 2 * STOP_SETTLE_S,
            )
        except requests.RequestException:
            return
        if r.status_code == 200:
            items = r.json()
            items = items if isinstance(items, list) else [items]
            texts.extend(item.get("text") for item in items)

    client = threading.Thread(target=request, daemon=True)
    try:
        started = server.log()
        test.assertTrue(
            FAULT_ARMED.search(started),
            f"no rank armed {FAULT_ENV}={fault.spec}:\n{_tail(started)}",
        )
        sent_at = os.path.getsize(server.log_path)
        client.start()
        stop = wait_for_log(
            server.log_path,
            STOP_AT_NULL,
            fault.within_s,
            start=sent_at,
            until=lambda: not client.is_alive(),
            poll_s=STOP_POLL_S,
        )
        if stop is not None:
            # the peers' reports land, and a server that ran on would answer
            client.join(STOP_SETTLE_S)
    finally:
        log = server.stop()
        if client.ident is not None:
            client.join(STOP_SETTLE_S)
    test.assertFalse(any(texts), "a failed step's tokens reached the client")
    addresses = fault_addresses(log)
    test.assertIn(
        0,
        addresses,
        f"no launch stopped at address 0 within {fault.within_s} s of the "
        f"request:\n{_tail(log)}",
    )
    # a launch never runs on after a failed wait, so no fault is at an address
    # computed from words that never came
    test.assertEqual(set(addresses), {0}, [hex(a) for a in addresses])
    kernels = stopped_kernels(log)
    print(f"stopped at address 0: {sorted(kernels) or 'ROCm named no kernel'}")
    if fault.kernel is not None and kernels:
        test.assertTrue(
            any(re.search(fault.kernel, k) for k in kernels),
            f"no kernel matching {fault.kernel!r} stopped at address 0: {kernels}",
        )


# --- the classes -------------------------------------------------------------
# Mixins: a test class lists the ones it needs, then ``CustomTestCase``.


class Serving:
    """One server for a class's tests: ``recipe`` with ``launch_args``."""

    recipe: Recipe
    launch_args: Sequence[str] = ()

    @classmethod
    def setUpClass(cls):
        cls.server = launch(cls.recipe, extra_args=cls.launch_args)
        # CustomTestCase stops a test early once this process dies
        cls.process = cls.server.process

    @classmethod
    def tearDownClass(cls):
        # its own, not a parent class's stopped one
        server = cls.__dict__.get("server")
        if server is not None:
            server.stop()
            cls.server = None


class Routes:
    """With ``Serving``: the class's server runs ``routes`` on the launches.

    Routing is fixed at startup; without this check a class's other tests could
    pass on SGLang's path alone."""

    routes: Sequence[Route]
    # this package's own routing lines the log must have too
    route_lines: Sequence[str] = ()

    def the_tested_batches_run_the_monokernels(self):
        assert_routes(self, self.server.log(), self.routes, self.route_lines)

    def test_the_tested_batches_run_the_monokernels(self):
        self.the_tested_batches_run_the_monokernels()


class MatchesPrefill:
    """With ``Serving``: decode the KL test's prompts and score the same tokens by
    SGLang's prefill, which no launch runs; the mean KL stays under ``kl_bound``.

    A launch folds a layer's residual adds and collectives in, so what it gets
    wrong is a silent numerical error that only scoring the tokens another way
    finds."""

    kl_bound: float
    kl_new_tokens: int
    # the prompts of each batch, one batch a step width under test (None: the
    # helper's default)
    kl_batches: Sequence[Optional[int]] = (None,)
    # flush the cache before each batch: a graph replayed first on another batch's
    # pages reads none of this batch's
    kl_flush_first: bool = False
    kl_trust_remote_code: bool = True

    def covered_steps_match_prefill(self):
        from sglang.test.kl_test_utils import (
            test_input_output_logprobs_match_helper as assert_logprobs_match,
        )

        model = self.recipe.model
        for prompts in self.kl_batches:
            if self.kl_flush_first:
                requests.post(url() + "/flush_cache").raise_for_status()
            assert_logprobs_match(
                url(),
                {model: {"kl_div": self.kl_bound}},
                model,
                max_samples=prompts,
                max_new_tokens=self.kl_new_tokens,
                trust_remote_code=self.kl_trust_remote_code,
            )

    def test_covered_steps_match_prefill(self):
        self.covered_steps_match_prefill()


class CheckMode:
    """Check mode on a server of its own: a class's tests send the traffic, read
    their model's check lines from the log and hold them to its bounds."""

    recipe: Recipe

    def run_check_mode(
        self, traffic: Callable[[], None], extra_args: Sequence[str] = ()
    ) -> str:
        return run_check_mode(self.recipe, traffic, extra_args)

    def assert_no_check_violations(self, log: str) -> None:
        violations = re.findall(r"monokernel check violation.*", log)
        self.assertEqual(violations, [], "\n".join(violations[:20]))

    def assert_checked(self, seen: set, want: set) -> None:
        """Every (kind, rows) of ``want`` left a check line."""
        self.assertTrue(want <= seen, f"not checked: {sorted(want - seen)}")


class Fault:
    """``fault`` on a server of its own (``assert_fault_stops``)."""

    recipe: Recipe
    fault: FaultInject

    def a_stalled_wait_stops_the_launches_without_tokens(self):
        assert_fault_stops(self, self.recipe, self.fault)

    def test_a_stalled_rank_stops_the_server_without_tokens(self):
        self.a_stalled_wait_stops_the_launches_without_tokens()


class HiddenStates:
    """The hidden states a covered decode step returns are the final norm's: times
    the LM head, a row's argmax is the token the server sampled (greedy)."""

    recipe: Recipe
    hidden_states_args: Sequence[str] = ("--enable-return-hidden-states",)

    def test_returned_hidden_states_give_the_sampled_tokens(self):
        server = launch(self.recipe, extra_args=self.hidden_states_args)
        try:
            r = generate(
                {
                    "text": [
                        "The capital of France is",
                        "Count from one to ten: one, two,",
                        "Write a haiku about the sea.",
                    ],
                    "sampling_params": {"max_new_tokens": 8, "temperature": 0},
                    "return_hidden_states": True,
                }
            )
        finally:
            server.stop()
        hits, rows = hidden_states_give_tokens(self.recipe.model, r.json())
        print(f"decode rows giving the sampled token: {hits} / {rows}")
        self.assertGreaterEqual(rows, 15)
        # bf16 near ties may part one row's argmax
        self.assertGreaterEqual(hits, rows - 1)
