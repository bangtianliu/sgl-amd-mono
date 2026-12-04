"""The serving tests' shared suite (``test/e2e/_base.py``), on CPU: the log reading
its checks rest on, against lines copied from CI server logs.
"""

import importlib.util
import re
from pathlib import Path

import pytest

E2E = Path(__file__).resolve().parents[1] / "e2e"


def _load_base():
    spec = importlib.util.spec_from_file_location("_base", E2E / "_base.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base()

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
