"""Brute-force topology agent: enumerates every substation's possible bus splits
and scores each with grid2op's built-in `obs.simulate` (a one-step-ahead forecast
through the real AC backend) — no MINLP, no solver-numerics risk near stressed
grid states; the backend's own powerflow is the ground truth for every candidate.

Policy (mirrors topology_agent.run_episode's rho bars and accept/trigger logic):
  - max rho < rho_threshold  →  do nothing
  - max rho >= rho_threshold →  for every substation (most historically successful
    first), enumerate its distinct non-trivial bus-split configurations, simulate
    each one, and apply the single best one found — provided it both improves on
    the status quo and brings predicted max rho below rho_safe.

This is the standard exhaustive single-substation topology-search baseline used
across L2RPN agents, included here as a comparison point against the MINLP-based
agent (scripts/topology_agent.py): does it find fixes the MINLP misses (or vice
versa), and — since `obs.simulate` always returns a genuine AC powerflow result —
does it sidestep the garbage "max_pred_rho" anomaly the MINLP hit near grid
collapse (see scripts/debug_logs/rho_anomaly_step_2529)?

Only single-substation actions are considered (unlike the MINLP agent's joint
substation-pair search): grid2op only allows one substation change per step, and
chaining two `obs.simulate` calls to score joint actions isn't supported by the
forecasted environment, so a brute-force *pair* search would mean actually
stepping the env to test each combination — far too expensive to be "brute force"
in any practical sense.
"""

import itertools
import math
import warnings
from typing import Any

import grid2op
import numpy as np
from grid2op.Environment import Environment
from grid2op.Observation import BaseObservation
from lightsim2grid import LightSimBackend

from scripts.topology_agent import connected_sub_pairs

warnings.filterwarnings("ignore", category=UserWarning)


def candidate_subs(env: Environment) -> list[int]:
    """Substations with enough connected elements to admit a non-trivial bus split."""
    return [sub_id for sub_id in range(env.n_sub) if env.sub_info[sub_id] >= 2]


def enumerate_sub_topologies(n_elements: int) -> list[tuple[int, ...]]:
    """All distinct non-trivial bus-split configs for a substation's `n_elements`
    topo_vect slots: bus labels are 1/2, the first element is pinned to bus 1 to
    remove the 1<->2 relabeling symmetry, and the all-on-bus-1 config (a no-op,
    identical to the status quo whenever nothing else changed) is excluded."""
    return [config for tail in itertools.product((1, 2), repeat=n_elements - 1) if 2 in (config := (1,) + tail)]


def best_topology_for_sub(
    env: Environment,
    obs: BaseObservation,
    sub_id: int,
) -> tuple[float, Any]:
    """Simulate every candidate split at `sub_id`; return (best_max_rho, best_action),
    or (inf, None) if no legal, non-terminal candidate was found."""
    best_max_rho = float("inf")
    best_action = None
    for config in enumerate_sub_topologies(int(env.sub_info[sub_id])):
        action = env.action_space({"set_bus": {"substations_id": [(sub_id, list(config))]}})
        is_ambiguous, _ = action.is_ambiguous()
        if is_ambiguous:
            continue

        sim_obs, _, sim_done, sim_info = obs.simulate(action)
        if sim_done or sim_info.get("is_illegal", False) or sim_info.get("exception"):
            continue

        sim_max_rho = float(sim_obs.rho.max())
        if sim_max_rho < best_max_rho:
            best_max_rho = sim_max_rho
            best_action = action

    return best_max_rho, best_action


def best_topology_for_pair(
    env: Environment,
    obs: BaseObservation,
    sub_pair: tuple[int, int],
) -> tuple[float, Any, Any]:
    """Jointly brute-force search both substations of `sub_pair`, exactly like the
    MINLP agent's `try_substation_pair` does for cases a single substation can't
    fix alone — e.g. an overload that only resolves if two neighbouring
    substations' topologies change together.

    `obs.simulate` can't be chained (a simulated observation carries no further
    forecast — `NoForecastAvailable`), and grid2op rejects any single action that
    touches two substations at once (`IllegalAction: More than 1 substation
    affected`) — mirroring the real one-sub-per-step constraint the MINLP agent
    also works around. So genuinely scoring a *joint* (config_a, config_b) pair
    requires actually applying `action_a` first. We do that on a disposable
    `env.copy()` (a real `step`, so the resulting AC state — and therefore the
    `obs.simulate(action_b)` forecast taken from it — is never an artifact of
    chained-forecast guesswork), then score every `config_b` from there with one
    cheap one-step-ahead `simulate`.

    Returns (best_max_rho, best_action_a, best_action_b), or (inf, None, None) if
    no jointly legal, non-terminal combination was found.
    """
    sub_a, sub_b = sub_pair
    configs_b = enumerate_sub_topologies(int(env.sub_info[sub_b]))

    best_max_rho = float("inf")
    best_action_a = None
    best_action_b = None

    for config_a in enumerate_sub_topologies(int(env.sub_info[sub_a])):
        action_a = env.action_space({"set_bus": {"substations_id": [(sub_a, list(config_a))]}})
        if action_a.is_ambiguous()[0]:
            continue

        # `env.copy()` allocates a full standalone environment (its own backend,
        # _obs_env, ...) — leaving it open for the GC to find caused exactly that:
        # `__del__` racing `close()` and crashing the process after a few hundred
        # copies. `with` guarantees `close()` runs deterministically on every exit
        # path (including `continue`), one copy at a time.
        with env.copy() as env_copy:
            obs_a, _, done_a, info_a = env_copy.step(action_a)
            if done_a or info_a.get("is_illegal", False) or info_a.get("exception"):
                continue

            for config_b in configs_b:
                action_b = env.action_space({"set_bus": {"substations_id": [(sub_b, list(config_b))]}})
                if action_b.is_ambiguous()[0]:
                    continue

                sim_obs_b, _, sim_done_b, sim_info_b = obs_a.simulate(action_b)
                if sim_done_b or sim_info_b.get("is_illegal", False) or sim_info_b.get("exception"):
                    continue

                sim_max_rho = float(sim_obs_b.rho.max())
                if sim_max_rho < best_max_rho:
                    best_max_rho = sim_max_rho
                    best_action_a = action_a
                    best_action_b = action_b

    return best_max_rho, best_action_a, best_action_b


def run_episode(
    env: Environment,
    n_steps: int = 200,
    rho_threshold: float = 0.9,
    rho_safe: float = 1.0,
    seed: int | None = None,
    chronics_id: int | None = None,
    try_pairs: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Brute-force counterpart to topology_agent.run_episode: same rho bars and
    trigger/accept logic, but the search is an exhaustive bus-split enumeration
    scored by `obs.simulate`/`env.copy()` instead of an MINLP solve.

    Search order mirrors the MINLP agent's escalation rationale (see
    `try_substation_pair`'s docstring): try every substation alone first (cheap —
    one `obs.simulate` per candidate split); only if nothing alone improves rho
    below `rho_safe`, fall back to `connected_sub_pairs` — the line-connected
    substation pairs whose topologies might need to change *together* to clear an
    overload (`try_pairs=False` disables this escalation, matching the original
    single-substation-only search).

    Returns a dict describing how far the episode got — `last_step` (the index of
    the final completed step), `max_duration` (the chronic's natural length),
    `survived` (whether the agent made it all the way to the chronic's end rather
    than suffering an early game-over), and `survival_rate` (`last_step+1` as a
    fraction of `max_duration`, capped at 1.0)."""
    log = print if verbose else (lambda *a, **k: None)

    if seed is not None:
        env.seed(seed)
    if chronics_id is not None:
        env.set_id(chronics_id)
    obs = env.reset()

    subs = candidate_subs(env)
    sub_solve_counts: dict[int, int] = {sub_id: 0 for sub_id in subs}

    sub_pairs = connected_sub_pairs(env) if try_pairs else []
    pair_solve_counts: dict[tuple[int, int], int] = {pair: 0 for pair in sub_pairs}

    done = False
    for step in range(n_steps):
        max_rho = float(obs.rho.max())
        overloaded_line = int(np.argmax(obs.rho))
        log(f"\nStep {step:3d} | max rho = {max_rho:.3f} (line {overloaded_line})")

        if max_rho < rho_threshold:
            log("  Agent : do nothing")
            obs, _, done, info = env.step(env.action_space({}))
        else:
            log(f"  Agent : brute-force topology search  (threshold = {rho_threshold})")
            sub_order = sorted(subs, key=lambda s: (-sub_solve_counts[s], s))

            acted = False
            done = False
            info = {}
            for sub_id in sub_order:
                log(
                    f"    Trying substation {sub_id:2d} "
                    f"(past successes: {sub_solve_counts[sub_id]}, "
                    f"{len(enumerate_sub_topologies(int(env.sub_info[sub_id])))} candidate splits) …",
                    end=" ",
                    flush=True,
                )
                pred_rho, action = best_topology_for_sub(env, obs, sub_id)
                if action is None:
                    log("no legal/non-terminal split simulated")
                    continue

                improved = pred_rho < max_rho - 1e-6
                success = improved and pred_rho < rho_safe
                if not success:
                    log(f"no improvement (best predicted rho = {pred_rho:.3f})")
                    continue

                log(f"solved  |  predicted max rho = {pred_rho:.3f}")
                sub_solve_counts[sub_id] += 1
                acted = True
                obs, reward, done, info = env.step(action)
                log(f"    Applied sub {sub_id} action |  actual max rho = {float(obs.rho.max()):.3f}")
                break

            if not acted and try_pairs:
                pair_order = sorted(sub_pairs, key=lambda pair: (-pair_solve_counts[pair], pair))
                for sub_a, sub_b in pair_order:
                    log(
                        f"    Trying substation pair ({sub_a}, {sub_b}) "
                        f"(past successes: {pair_solve_counts[(sub_a, sub_b)]}, "
                        f"{len(enumerate_sub_topologies(int(env.sub_info[sub_a]))) * len(enumerate_sub_topologies(int(env.sub_info[sub_b])))} "
                        f"candidate joint splits) …",
                        end=" ",
                        flush=True,
                    )
                    pred_rho, action_a, action_b = best_topology_for_pair(env, obs, (sub_a, sub_b))
                    if action_a is None:
                        log("no jointly legal/non-terminal split simulated")
                        continue

                    improved = pred_rho < max_rho - 1e-6
                    success = improved and pred_rho < rho_safe
                    if not success:
                        log(f"no improvement (best predicted rho = {pred_rho:.3f})")
                        continue

                    log(f"solved  |  predicted max rho = {pred_rho:.3f}")
                    pair_solve_counts[(sub_a, sub_b)] += 1
                    acted = True

                    # grid2op only allows changing one substation per real step —
                    # apply each half of the joint solution as its own step.
                    obs, reward, done, info = env.step(action_a)
                    log(f"    Applied sub {sub_a} action (pair 1/2) |  actual max rho = {float(obs.rho.max()):.3f}")
                    if not done:
                        obs, reward, done, info = env.step(action_b)
                        log(f"    Applied sub {sub_b} action (pair 2/2) |  actual max rho = {float(obs.rho.max()):.3f}")
                    break

            if not acted:
                log("  No substation (pair) split improved rho — doing nothing")
                obs, _, done, info = env.step(env.action_space({}))

        exceptions = info.get("exception", [])
        if exceptions:
            log(f"  WARNING: action exception: {exceptions}")

        if done:
            # grid2op sets `done=True` for two very different reasons that look
            # identical from the loop's perspective: a genuine game-over (backend
            # divergence, impossible topology, ...) — which always appends to
            # `info["exception"]` — versus the chronic's data simply running out
            # (`StopIteration`, caught internally and folded into `done` *without*
            # recording an exception). An empty `exceptions` here means the agent
            # successfully drove the grid all the way to the end of the chronic;
            # counting steps against `max_episode_duration()` is NOT a reliable way
            # to tell the two apart (off-by-one quirks between the reported max and
            # the chronic's actual achievable step count — see the user's chronic 7
            # log: a clean "Game over!" at step 8062/8064 with no exception and
            # rho comfortably below 1.0 the whole time).
            if exceptions:
                log("\nGame over!")
            else:
                log("\nReached the end of the chronic — no more data.")
            break

    last_step = step
    max_duration = int(env.chronics_handler.max_episode_duration())
    survived = done and not info.get("exception")
    survival_rate = 1.0 if survived else min(1.0, (last_step + 1) / max_duration)

    log(f"\nEpisode finished after {last_step + 1} steps.")
    log(f"Solve counts by substation: {sub_solve_counts}")

    return {
        "chronic_id": chronics_id,
        "last_step": last_step,
        "max_duration": max_duration,
        "survived": survived,
        "survival_rate": survival_rate,
    }


def _format_pct(rate: float) -> str:
    """One-decimal percentage, *floored* rather than rounded — Python's `%`
    formatting rounds, so e.g. a 8063/8064 = 99.9876% survival rate would print
    as the misleading "100.0%" (indistinguishable from a genuine full survival)
    right next to a "GAME OVER" label. Flooring keeps anything short of a true
    1.0 visibly short of "100.0%"."""
    return f"{math.floor(rate * 1000) / 10:.1f}%"


def available_chronic_ids(env: Environment) -> list[int]:
    """Every chronic id the environment's data folder provides."""
    return list(range(len(env.chronics_handler.real_data.subpaths)))


def run_chronics(
    env: Environment,
    n_steps: int = 10000,
    n_chronics: int = 1000,
    rho_threshold: float = 1.0,
    rho_safe: float = 1.0,
    seed: int | None = None,
    chronic_ids: list[int] | None = None,
    try_pairs: bool = True,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Run the brute-force agent on every available chronic (or the given subset),
    recording for each whether it reached the chronic's natural end or suffered an
    early game-over — and if the latter, what fraction of the chronic it survived
    (`survival_rate`). Prints a one-line summary per chronic as it runs, then the
    min/max/mean survival rate across the whole batch."""
    if chronic_ids is None:
        chronic_ids = available_chronic_ids(env)
    results = []

    chronic_ids = chronic_ids[:n_chronics]
    for chronic_id in chronic_ids:
        result = run_episode(
            env,
            n_steps=n_steps,
            rho_threshold=rho_threshold,
            rho_safe=rho_safe,
            seed=seed,
            chronics_id=chronic_id,
            try_pairs=try_pairs,
            verbose=verbose,
        )
        results.append(result)
        status = "reached end" if result["survived"] else "GAME OVER  "
        print(
            f"Chronic {chronic_id:4d} : {status} | step {result['last_step']:5d} / "
            f"{result['max_duration']:5d}  (survival rate = {_format_pct(result['survival_rate']):>6s})",
            flush=True,
        )

    rates = np.array([r["survival_rate"] for r in results])
    n_survived = int(np.sum([r["survived"] for r in results]))
    print(f"\n{'=' * 70}")
    print(f"Ran {len(results)} chronic(s) — {n_survived} reached the chronic's natural end.")
    print(
        f"Survival rate — min: {_format_pct(rates.min())}   "
        f"max: {_format_pct(rates.max())}   "
        f"mean: {_format_pct(rates.mean())}"
    )
    return results


SEED = 0
CHRONICS_ID = 6

# Set to True to print each chronic's full step-by-step agent log (substation/pair
# search attempts, applied actions, actual vs. predicted rho, ...) as it runs —
# rather than just the one-line per-chronic summary `run_chronics` always prints.
VERBOSE = True

# Which chronic(s) to run:
#   - None           → every available chronic (up to `n_chronics` of them)
#   - [CHRONICS_ID]  → just that one — handy for replaying/debugging a single
#                      chronic (e.g. the step-2530 anomaly investigation used
#                      chronic 3) without paying for the full batch sweep
CHRONIC_IDS: list[int] | None = [CHRONICS_ID]
# CHRONIC_IDS: list[int] | None = None

RHO_THRESHOLD = 0.8
RHO_SAFE = 0.985

# Search escalation: always try every substation alone first; only if that whole
# search comes up empty (no split both improves and lands below `rho_safe`) does
# `run_episode` fall back to `connected_sub_pairs` — and only when this is True.
# Set to False to restrict the agent to single-substation actions only.
TRY_PAIRS = True


def main() -> None:
    env = grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend())
    run_chronics(
        env,
        n_steps=10000,
        rho_threshold=RHO_THRESHOLD,
        rho_safe=RHO_SAFE,
        seed=SEED,
        chronic_ids=CHRONIC_IDS,
        try_pairs=TRY_PAIRS,
        verbose=VERBOSE,
    )


if __name__ == "__main__":
    main()
