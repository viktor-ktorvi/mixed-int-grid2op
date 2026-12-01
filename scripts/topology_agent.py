"""Grid2op topology agent driven by the SCIP AC-power-flow MINLP.

Policy:
  - max rho < rho_threshold  →  do nothing
  - max rho ≥ rho_threshold  →  try each connected substation pair (most
                                 historically successful first) by solving the
                                 real AC-feasible MINLP with both substations'
                                 bus-assignment binaries free jointly (all
                                 others fixed); apply the first improving joint
                                 solution found, one substation at a time
                                 (grid2op only allows one sub change per step),
                                 and move on

Each pair attempt builds the MINLP (src.opf.build_model), warm-starts it with
the current observation (always AC-feasible — guarantees the solver never
returns something worse than the status quo), and solves it with SCIP under a
wall-clock budget. The model's voltages, angles and generator dispatch are free
variables determined by AC power-balance equations — this is *not* a
fixed-voltage approximation.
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
# Substation-pair helpers
# ---------------------------------------------------------------------------


def connected_sub_pairs(env: Environment) -> list[tuple[int, int]]:
    """All distinct substation pairs directly joined by a power line."""
    pairs = {
        (
            min(int(env.line_or_to_subid[line_id]), int(env.line_ex_to_subid[line_id])),
            max(int(env.line_or_to_subid[line_id]), int(env.line_ex_to_subid[line_id])),
        )
        for line_id in range(env.n_line)
        if env.line_or_to_subid[line_id] != env.line_ex_to_subid[line_id]
    }
    return sorted(pairs)


# ---------------------------------------------------------------------------
# Substation-pair solve attempt
# ---------------------------------------------------------------------------


def try_substation_pair(
    env: Environment,
    obs: BaseObservation,
    sc: Scenario,
    sub_pair: tuple[int, int],
    rho_safe: float,
    time_limit: float,
) -> tuple[bool, float, ACTION_DICT_TYPE, ACTION_DICT_TYPE]:
    """Solve the AC-feasible MINLP with both substations' binaries free jointly.

    Used as a fallback when no single substation can improve rho on its own —
    e.g. an overload that only resolves if two neighbouring substations'
    topologies change together. grid2op only allows changing one substation
    per step, so the two resulting actions must be applied in sequence; this
    only returns them, it doesn't apply them.

    `rho_safe` is the *acceptance* bar — deliberately separate from the
    *trigger* threshold (`rho_threshold` in run_episode): on a genuinely
    overloaded line (rho > 1), demanding the fix bring rho all the way back
    under the (lower, more conservative) trigger threshold can reject a
    solution that actually cures the overload just because it "only" gets to,
    say, 0.94 rather than 0.90 — leaving the line overloaded for nothing.
    `rho_safe` should be the bar for "no longer thermally overloaded"
    (typically ~1.0, i.e. the line's rated limit), so any genuine improvement
    that gets below it is worth taking even if it doesn't reach the trigger
    threshold.

    Returns (success, predicted_max_rho, action_dict_a, action_dict_b).
    """
    sub_a, sub_b = sub_pair
    current_max_rho = float(obs.rho.max())

    mm = build_model(env, sc, target_sub=[sub_a, sub_b])
    solve(mm, time_limit=time_limit, warm_start=True)

    pred_rho = compute_predicted_rho(mm)
    max_pred_rho = float(np.max(pred_rho))

    improved = max_pred_rho < current_max_rho - 1e-6
    success = improved and max_pred_rho < rho_safe

    empty = (get_empty_action_dict(), get_empty_action_dict())
    if not success:
        return False, max_pred_rho, *empty

    action_a = extract_action_for_substation(mm, env, obs, sub_a)
    action_b = extract_action_for_substation(mm, env, obs, sub_b)
    if not action_a and not action_b:
        # Solver picked the status-quo assignment at both substations.
        return False, max_pred_rho, *empty

    return True, max_pred_rho, action_a, action_b


# ---------------------------------------------------------------------------
# Main episode loop
# ---------------------------------------------------------------------------


def _apply_action(env: Environment, obs: BaseObservation, action_dict: ACTION_DICT_TYPE, label: str) -> Any:
    """Step the env with `action_dict`, print the outcome, and return the step tuple."""
    action = env.action_space(action_dict)
    obs, reward, done, info = env.step(action)
    print(f"    Applied {label} |  actual max rho = {float(obs.rho.max()):.3f}")
    return obs, reward, done, info


def run_episode(
    env: Environment,
    n_steps: int = 200,
    rho_threshold: float = 0.9,
    rho_safe: float = 1.0,
    time_limit_per_substation: float = 45.0,
    seed: int | None = None,
    chronics_id: int | None = None,
) -> None:
    """Run one episode of the agent.

    Two distinct rho bars drive the policy:
      - `rho_threshold` : when to start *searching* for a fix (conservative —
        we'd rather act early than let a line creep towards its limit)
      - `rho_safe`      : when a found fix is *good enough to apply* (the
        line's actual thermal rating, ~1.0 — a fix that cures a real overload
        is worth taking even if it lands above the more cautious trigger bar;
        see the docstring of try_substation_pair for the reasoning)

    `seed`/`chronics_id`, if given, are applied before reset to make the run
    reproducible — this is what lets a problematic step found here be replayed
    later in isolation (see scripts/debug_minlp_step.py): fix the same seed and
    chronics id, then `env.reset(options={"init ts": <step>})`.
    """
    if seed is not None:
        env.seed(seed)
    if chronics_id is not None:
        env.set_id(chronics_id)
    obs = env.reset()

    sub_pairs = connected_sub_pairs(env)
    # successful solves per substation pair — used to prioritise the search order
    pair_solve_counts: dict[tuple[int, int], int] = {pair: 0 for pair in sub_pairs}

    for step in range(n_steps):
        max_rho = float(obs.rho.max())
        overloaded_line = int(np.argmax(obs.rho))
        print(f"\nStep {step:3d} | max rho = {max_rho:.3f} (line {overloaded_line})")

        if max_rho < rho_threshold:
            print("  Agent : do nothing")
            obs, _, done, info = env.step(env.action_space({}))

        else:
            print(f"  Agent : MINLP topology optimizer  (threshold = {rho_threshold})")
            sc = snapshot_from_obs(obs, env)

            # Sort pairs: most successful first, break ties by pair index
            pair_order = sorted(sub_pairs, key=lambda pair: (-pair_solve_counts[pair], pair))

            acted = False
            done = False
            info = {}
            for sub_a, sub_b in pair_order:
                print(
                    f"    Solving MINLP for substations ({sub_a}, {sub_b}) "
                    f"(past successes: {pair_solve_counts[(sub_a, sub_b)]}) …",
                    end=" ",
                    flush=True,
                )

                success, pred_rho, action_a, action_b = try_substation_pair(
                    env, obs, sc, (sub_a, sub_b), rho_safe, time_limit_per_substation
                )

                if not success:
                    print(f"no improvement (best pred rho = {pred_rho:.3f})")
                    continue

                print(f"solved  |  predicted max rho = {pred_rho:.3f}")
                pair_solve_counts[(sub_a, sub_b)] += 1
                acted = True

                # grid2op only allows changing one substation per step —
                # apply each half of the joint solution as its own step.
                if action_a:
                    obs, _, done, info = _apply_action(env, obs, action_a, f"sub {sub_a} action (pair 1/2)")
                if not done and action_b:
                    obs, _, done, info = _apply_action(env, obs, action_b, f"sub {sub_b} action (pair 2/2)")
                break

            if not acted:
                print("  No substation pair improved rho — doing nothing")
                obs, _, done, info = env.step(env.action_space({}))

        exceptions = info.get("exception", [])
        if exceptions:
            print(f"  WARNING: action exception: {exceptions}")

        if done:
            print("\nGame over!")
            break

    print(f"\nEpisode finished after {step + 1} steps.")
    print(f"Solve counts by substation pair: {pair_solve_counts}")


SEED = 0
CHRONICS_ID = 3


def main() -> None:
    env = grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend())
    run_episode(env, n_steps=10000, rho_threshold=1.0, rho_safe=1.0, seed=SEED, chronics_id=CHRONICS_ID)


if __name__ == "__main__":
    main()
