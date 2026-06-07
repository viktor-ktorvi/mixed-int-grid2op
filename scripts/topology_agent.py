"""Grid2op topology agent driven by the SCIP AC-power-flow MINLP.

Policy:
  - max rho < rho_threshold  →  do nothing
  - max rho ≥ rho_threshold  →  try each substation (most historically
                                 successful first) by solving the real
                                 AC-feasible MINLP with that substation's
                                 bus-assignment binaries free (all others
                                 fixed); apply the first improving solution
                                 found and move on

Each per-substation attempt builds the MINLP (src.opf.build_model), warm-starts
it with the current observation (always AC-feasible — guarantees the solver
never returns something worse than the status quo), and solves it with SCIP
under a wall-clock budget. The model's voltages, angles and generator dispatch
are free variables determined by AC power-balance equations — this is *not*
a fixed-voltage approximation.
"""

import warnings
from typing import Any

import grid2op
import numpy as np
from grid2op.Environment import Environment
from grid2op.Observation import BaseObservation
from lightsim2grid import LightSimBackend

from src.opf import (
    build_model,
    compute_predicted_rho,
    get_value,
    solve,
)
from src.scenarios import Scenario, pandapower_net
from src.set_actions import (
    ACTION_DICT_TYPE,
    get_empty_action_dict,
    set_gen_buses,
    set_line_buses,
    set_load_buses,
)

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Snapshot helper
# ---------------------------------------------------------------------------


def snapshot_from_obs(obs: BaseObservation, env: Environment) -> Scenario:
    """Build a Scenario from the current live observation without resetting."""
    net = pandapower_net(env)
    shunt_subs = net.shunt["bus"].values.astype(int).copy()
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


# ---------------------------------------------------------------------------
# Action extraction
# ---------------------------------------------------------------------------


def extract_action_for_substation(
    mm: Any,
    env: Environment,
    obs: BaseObservation,
    target_sub: int,
) -> ACTION_DICT_TYPE:
    """Convert the solved binary assignment at target_sub into a grid2op action dict.

    Only includes elements whose bus assignment changed from the current obs.
    """
    action_dict = get_empty_action_dict()

    def _bus(pos: int) -> int:
        return int(round(get_value(mm, mm.a[pos]))) + 1

    # Generators
    gen_ids = [g for g in range(env.n_gen) if env.gen_to_subid[g] == target_sub]
    changed_gens = [
        (g, _bus(env.gen_pos_topo_vect[g])) for g in gen_ids if _bus(env.gen_pos_topo_vect[g]) != obs.gen_bus[g]
    ]
    if changed_gens:
        g_ids, g_buses = zip(*changed_gens)
        action_dict = set_gen_buses(list(g_ids), list(g_buses), action_dict)

    # Loads
    load_ids = [d for d in range(env.n_load) if env.load_to_subid[d] == target_sub]
    changed_loads = [
        (d, _bus(env.load_pos_topo_vect[d])) for d in load_ids if _bus(env.load_pos_topo_vect[d]) != obs.load_bus[d]
    ]
    if changed_loads:
        d_ids, d_buses = zip(*changed_loads)
        action_dict = set_load_buses(list(d_ids), list(d_buses), action_dict)

    # Lines (or-ends and ex-ends)
    line_ids, sub_ids, bus_ids = [], [], []
    for line_id in range(env.n_line):
        if env.line_or_to_subid[line_id] == target_sub:
            new_bus = _bus(env.line_or_pos_topo_vect[line_id])
            if new_bus != obs.line_or_bus[line_id]:
                line_ids.append(line_id)
                sub_ids.append(target_sub)
                bus_ids.append(new_bus)
        if env.line_ex_to_subid[line_id] == target_sub:
            new_bus = _bus(env.line_ex_pos_topo_vect[line_id])
            if new_bus != obs.line_ex_bus[line_id]:
                line_ids.append(line_id)
                sub_ids.append(target_sub)
                bus_ids.append(new_bus)
    if line_ids:
        action_dict = set_line_buses(line_ids, sub_ids, bus_ids, action_dict, obs)

    return action_dict


# ---------------------------------------------------------------------------
# Per-substation solve attempt
# ---------------------------------------------------------------------------


def try_substation(
    env: Environment,
    obs: BaseObservation,
    sc: Scenario,
    target_sub: int,
    alpha: float,
    time_limit: float,
) -> tuple[bool, float, ACTION_DICT_TYPE]:
    """Solve the AC-feasible MINLP with target_sub's binaries free.

    Returns (success, predicted_max_rho, action_dict), where success means the
    solver found an AC-feasible bus assignment whose predicted max rho is both
    an improvement over the current one and below the operational threshold.
    """
    current_max_rho = float(obs.rho.max())

    mm = build_model(env, sc, target_sub=target_sub)
    solve(mm, time_limit=time_limit, warm_start=True)

    pred_rho = compute_predicted_rho(mm)
    max_pred_rho = float(np.max(pred_rho))

    improved = max_pred_rho < current_max_rho - 1e-6
    success = improved and max_pred_rho < alpha

    if not success:
        return False, max_pred_rho, get_empty_action_dict()

    action_dict = extract_action_for_substation(mm, env, obs, target_sub)
    if not action_dict:
        # Solver picked the status-quo assignment — nothing to apply.
        return False, max_pred_rho, get_empty_action_dict()

    return True, max_pred_rho, action_dict


# ---------------------------------------------------------------------------
# Main episode loop
# ---------------------------------------------------------------------------


def run_episode(
    env: Environment,
    n_steps: int = 200,
    rho_threshold: float = 0.9,
    time_limit_per_substation: float = 20.0,
) -> None:
    obs = env.reset()

    # successful solves per substation — used to prioritise the search order
    solve_counts: dict[int, int] = {s: 0 for s in range(env.n_sub)}

    for step in range(n_steps):
        max_rho = float(obs.rho.max())
        overloaded_line = int(np.argmax(obs.rho))
        print(f"\nStep {step:3d} | max rho = {max_rho:.3f} (line {overloaded_line})")

        if max_rho < rho_threshold:
            print("  Agent : do nothing")
            action = env.action_space({})
            obs, _, done, info = env.step(action)

        else:
            print(f"  Agent : MINLP topology optimizer  (threshold = {rho_threshold})")
            sc = snapshot_from_obs(obs, env)

            # Sort substations: most successful first, break ties by index
            sub_order = sorted(
                range(env.n_sub),
                key=lambda s: (-solve_counts[s], s),
            )

            acted = False
            for target_sub in sub_order:
                print(
                    f"    Solving MINLP for substation {target_sub} " f"(past successes: {solve_counts[target_sub]}) …",
                    end=" ",
                    flush=True,
                )

                success, pred_rho, action_dict = try_substation(
                    env, obs, sc, target_sub, rho_threshold, time_limit_per_substation
                )

                if success:
                    solve_counts[target_sub] += 1
                    print(f"solved  |  predicted max rho = {pred_rho:.3f}")

                    action = env.action_space(action_dict)
                    obs, _, done, info = env.step(action)
                    actual_rho = float(obs.rho.max())
                    print(f"    Applied sub {target_sub} action " f"|  actual max rho = {actual_rho:.3f}")
                    acted = True
                    break
                else:
                    print(f"no improvement (best pred rho = {pred_rho:.3f})")

            if not acted:
                print("  No substation improved rho — doing nothing")
                action = env.action_space({})
                obs, _, done, info = env.step(action)

        exceptions = info.get("exception", [])
        if exceptions:
            print(f"  WARNING: action exception: {exceptions}")

        if done:
            print("\nGame over!")
            break

    print(f"\nEpisode finished after {step + 1} steps.")
    print(f"Solve counts by substation: {solve_counts}")


def main() -> None:
    env = grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend())
    run_episode(env, n_steps=10000, rho_threshold=0.9)


if __name__ == "__main__":
    main()
