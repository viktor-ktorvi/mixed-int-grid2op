"""Shared topology scenario definitions used by both tests and the plotting script."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from grid2op.Environment import Environment


def pandapower_net(env: Environment) -> Any:
    """Return the underlying pandapower network, regardless of backend.

    PandaPowerBackend exposes it directly as `_grid`; LightSimBackend keeps
    a pandapower backend around (used to load/initialise the grid) at
    `_init_pp_backend._grid`. Either way the *static* structural data we need
    (admittances, nominal voltages, slack flags, shunt ratings, …) is
    identical — only `res_*` result tables would differ, and we don't rely
    on those (LightSimBackend doesn't keep them live).
    """
    backend = env.backend
    if hasattr(backend, "_init_pp_backend"):
        return backend._init_pp_backend._grid
    return backend._grid


@dataclass
class TopologyScenario:
    """Descriptor for one grid topology configuration."""

    name: str  # Python identifier — used as the fixture name suffix
    title: str  # Human-readable label for plot titles
    filename: str  # Output PNG filename (no directory)
    action_dicts: list[dict]  # Sequential set_bus actions (one sub per step)


@dataclass
class Scenario:
    """Power-flow snapshot captured after applying a topology configuration."""

    p_or: np.ndarray  # MW  – active power at or-end
    q_or: np.ndarray  # Mvar
    p_ex: np.ndarray  # MW  – active power at ex-end (negative = into bus)
    q_ex: np.ndarray  # Mvar
    v_or: np.ndarray  # kV
    v_ex: np.ndarray  # kV
    theta_or: np.ndarray  # degrees
    theta_ex: np.ndarray  # degrees
    topo_vect: np.ndarray
    ppc_branch: np.ndarray  # net._ppc['branch'] snapshot (columns 2–9 needed)
    vn_kv_by_sub: np.ndarray  # nominal kV indexed by substation id (busbar-2 same)
    sn_mva: float
    gen_p: np.ndarray  # MW – generator active power setpoint
    gen_q: np.ndarray  # Mvar – generator reactive power (observed)
    gen_v: np.ndarray  # kV – generator voltage setpoint
    gen_slack: np.ndarray  # bool – True for the slack generator(s)
    load_p: np.ndarray  # MW
    load_q: np.ndarray  # Mvar
    shunt_subs: np.ndarray  # substation id of each shunt (always busbar 1 — not actionable)
    # Rated injection at nominal bus voltage (step count folded in); a shunt's
    # actual injection scales with the square of its per-unit bus voltage:
    #   S_actual = S_rated * V_pu**2  (so the MINLP can express it exactly,
    #   as a function of the free voltage variable, rather than a snapshot).
    shunt_p_rated: np.ndarray  # MW
    shunt_q_rated: np.ndarray  # Mvar


def make_scenario(env: Environment, action_dicts: list[dict] | None = None) -> Scenario:
    """Reset the environment, apply sequential topology actions, and capture state.

    Grid2op only allows one substation to be affected per action step.  Pass
    multiple dicts to apply changes across different substations sequentially.
    """
    obs = env.reset()
    for action_dict in action_dicts or []:
        action = env.action_space(action_dict)
        obs, _, done, info = env.step(action)
        exceptions = info.get("exception", [])
        assert not done, f"Topology action caused game over: {info}"
        assert not exceptions, f"Illegal topology action: {exceptions}"
    net = pandapower_net(env)
    shunt_subs = net.shunt["bus"].values.astype(int).copy()
    assert np.all(shunt_subs < env.n_sub), "shunts expected on busbar 1 (not actionable)"
    shunt_step = net.shunt["step"].values.astype(float)
    return Scenario(
        p_or=obs.p_or.copy(),
        q_or=obs.q_or.copy(),
        p_ex=obs.p_ex.copy(),
        q_ex=obs.q_ex.copy(),
        v_or=obs.v_or.copy(),
        v_ex=obs.v_ex.copy(),
        theta_or=obs.theta_or.copy(),
        theta_ex=obs.theta_ex.copy(),
        topo_vect=obs.topo_vect.copy(),
        ppc_branch=net._ppc["branch"].copy(),
        vn_kv_by_sub=net.bus.vn_kv.values[: env.n_sub].copy(),
        sn_mva=net.sn_mva,
        gen_p=obs.gen_p.copy(),
        gen_q=obs.gen_q.copy(),
        gen_v=obs.gen_v.copy(),
        gen_slack=net.gen["slack"].values.copy(),
        load_p=obs.load_p.copy(),
        load_q=obs.load_q.copy(),
        shunt_subs=shunt_subs,
        shunt_p_rated=(net.shunt["p_mw"].values * shunt_step).copy(),
        shunt_q_rated=(net.shunt["q_mvar"].values * shunt_step).copy(),
    )


SCENARIOS: list[TopologyScenario] = [
    TopologyScenario(
        "default",
        "Default topology",
        "topology_default.png",
        [],
    ),
    TopologyScenario(
        "sub1_split",
        "Sub 1 split – gen0, lor2 → bus2",
        "topology_sub1_split.png",
        [{"set_bus": {"generators_id": [(0, 2)], "lines_or_id": [(2, 2)]}}],
    ),
    TopologyScenario(
        "sub3_split",
        "Sub 3 split – lor16, lex5 → bus2",
        "topology_sub3_split.png",
        [{"set_bus": {"lines_or_id": [(16, 2)], "lines_ex_id": [(5, 2)]}}],
    ),
    TopologyScenario(
        "sub5_split",
        "Sub 5 split – gen2, lor7 → bus2",
        "topology_sub5_split.png",
        [{"set_bus": {"generators_id": [(2, 2)], "lines_or_id": [(7, 2)]}}],
    ),
    TopologyScenario(
        "sub0_split",
        "Sub 0 split – gen5, lor1 → bus2",
        "topology_sub0_split.png",
        [{"set_bus": {"generators_id": [(5, 2)], "lines_or_id": [(1, 2)]}}],
    ),
    TopologyScenario(
        "sub2_split_load_bus2",
        "Sub 2 split – load1, lex2 → bus2 (load on bus 2)",
        "topology_sub2_load_bus2.png",
        [{"set_bus": {"lines_ex_id": [(2, 2)], "loads_id": [(1, 2)]}}],
    ),
    TopologyScenario(
        "sub9_split_load_bus2",
        "Sub 9 split – load6, lex10 → bus2 (load on bus 2)",
        "topology_sub9_load_bus2.png",
        [{"set_bus": {"lines_ex_id": [(10, 2)], "loads_id": [(6, 2)]}}],
    ),
    TopologyScenario(
        "sub10_all_bus2",
        "Sub 10 – all elements on bus2 (lex7, lex12, load7)",
        "topology_sub10_all_bus2.png",
        [{"set_bus": {"lines_ex_id": [(7, 2), (12, 2)], "loads_id": [(7, 2)]}}],
    ),
    TopologyScenario(
        "sub13_all_bus2",
        "Sub 13 – all elements on bus2 (lex11, lex14, load10)",
        "topology_sub13_all_bus2.png",
        [{"set_bus": {"lines_ex_id": [(11, 2), (14, 2)], "loads_id": [(10, 2)]}}],
    ),
    TopologyScenario(
        "line7_both_bus2",
        "Line 7 – both ends on bus2 (step1: gen2+lor7@sub5, step2: all@sub10)",
        "topology_line7_both_bus2.png",
        [
            {"set_bus": {"generators_id": [(2, 2)], "lines_or_id": [(7, 2)]}},
            {"set_bus": {"lines_ex_id": [(7, 2), (12, 2)], "loads_id": [(7, 2)]}},
        ],
    ),
    TopologyScenario(
        "sub8_split_load_bus2",
        "Sub 8 split – load5, lor19 → bus2 (load on bus 2)",
        "topology_sub8_load_bus2.png",
        [{"set_bus": {"lines_or_id": [(19, 2)], "loads_id": [(5, 2)]}}],
    ),
    TopologyScenario(
        "sub11_split_load_bus2",
        "Sub 11 split – load8, lex8 → bus2 (load on bus 2)",
        "topology_sub11_load_bus2.png",
        [{"set_bus": {"lines_ex_id": [(8, 2)], "loads_id": [(8, 2)]}}],
    ),
    TopologyScenario(
        "sub4_split",
        "Sub 4 split – lex4, lex6, load3 → bus2",
        "topology_sub4_split.png",
        [{"set_bus": {"lines_ex_id": [(4, 2), (6, 2)], "loads_id": [(3, 2)]}}],
    ),
    TopologyScenario(
        "line10_both_bus2",
        "Line 10 – both ends on bus2 (step1: lor10+lor19@sub8, step2: lex10+load6@sub9)",
        "topology_line10_both_bus2.png",
        [
            {"set_bus": {"lines_or_id": [(10, 2), (19, 2)]}},
            {"set_bus": {"lines_ex_id": [(10, 2)], "loads_id": [(6, 2)]}},
        ],
    ),
    TopologyScenario(
        "line11_both_bus2",
        "Line 11 – both ends on bus2 (step1: lor11+lor19@sub8, step2: all@sub13)",
        "topology_line11_both_bus2.png",
        [
            {"set_bus": {"lines_or_id": [(11, 2), (19, 2)]}},
            {"set_bus": {"lines_ex_id": [(11, 2), (14, 2)], "loads_id": [(10, 2)]}},
        ],
    ),
    TopologyScenario(
        "line12_both_bus2",
        "Line 12 – both ends on bus2 (step1: all@sub9, step2: all@sub10)",
        "topology_line12_both_bus2.png",
        [
            {"set_bus": {"lines_or_id": [(12, 2)], "lines_ex_id": [(10, 2)], "loads_id": [(6, 2)]}},
            {"set_bus": {"lines_ex_id": [(7, 2), (12, 2)], "loads_id": [(7, 2)]}},
        ],
    ),
    TopologyScenario(
        "sub1_sub8_split",
        "Sub 1 + Sub 8 split (step1: sub1, step2: sub8)",
        "topology_sub1_sub8_split.png",
        [
            {"set_bus": {"generators_id": [(0, 2)], "lines_or_id": [(2, 2)]}},
            {"set_bus": {"lines_or_id": [(19, 2)], "loads_id": [(5, 2)]}},
        ],
    ),
]
