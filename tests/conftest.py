"""Pytest fixtures for topology scenario tests.

Each fixture builds a Scenario snapshot from a TopologyScenario definition in
src/scenarios.py.  A factory function eliminates the boilerplate: all fixtures
share the same body and differ only by which scenario name they look up.
"""

from typing import Any

import grid2op
import pytest
from grid2op.Environment import Environment
from lightsim2grid import LightSimBackend

from src.scenarios import SCENARIOS, Scenario, make_scenario


def _fixture_for(name: str) -> Any:
    """Return a session-scoped pytest fixture that builds the named scenario."""

    @pytest.fixture(scope="session")
    def _fixture(env: Environment) -> Scenario:
        sc = next(s for s in SCENARIOS if s.name == name)
        return make_scenario(env, sc.action_dicts)

    _fixture.__name__ = f"{name}_scenario"
    return _fixture


@pytest.fixture(scope="session")
def env() -> Environment:
    return grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend())


default_scenario = _fixture_for("default")
sub1_split_scenario = _fixture_for("sub1_split")
sub3_split_scenario = _fixture_for("sub3_split")
sub5_split_scenario = _fixture_for("sub5_split")
sub0_split_scenario = _fixture_for("sub0_split")
sub2_split_load_bus2_scenario = _fixture_for("sub2_split_load_bus2")
sub9_split_load_bus2_scenario = _fixture_for("sub9_split_load_bus2")
sub10_all_bus2_scenario = _fixture_for("sub10_all_bus2")
sub13_all_bus2_scenario = _fixture_for("sub13_all_bus2")
line7_both_bus2_scenario = _fixture_for("line7_both_bus2")
sub8_split_load_bus2_scenario = _fixture_for("sub8_split_load_bus2")
sub11_split_load_bus2_scenario = _fixture_for("sub11_split_load_bus2")
sub4_split_scenario = _fixture_for("sub4_split")
line10_both_bus2_scenario = _fixture_for("line10_both_bus2")
line11_both_bus2_scenario = _fixture_for("line11_both_bus2")
line12_both_bus2_scenario = _fixture_for("line12_both_bus2")
sub1_sub8_split_scenario = _fixture_for("sub1_sub8_split")
