"""Tests for the SCIP MINLP model (src/opf.py).

Strategy: build the model, construct a SCIP Solution with every variable set
to its observed value (observation_solution), and check that all constraint
residual *expressions* evaluate to ~0 there — i.e. the symbolic AC-power-flow
equations reproduce grid2op's actual solved power flow.

We don't ask SCIP to *certify* feasibility (fix + optimize): its feasibility
tolerance is tighter than the small numerical mismatch between recomputed
trigonometric branch-flow expressions and grid2op's reported flows (consistent
with the pre-existing ABS_TOL in test_branch_power_equations.py). Evaluating
expressions directly at a constructed solution sidesteps that entirely.
"""

import numpy as np
from grid2op.Environment import Environment

from src.opf import (
    build_model,
    compute_predicted_rho,
    evaluate_at_solution,
    extract_binary_assignments,
    extract_bus_voltages_pu,
    observation_solution,
)
from src.scenarios import Scenario

BALANCE_TOL = 1e-4  # pu — P/Q balance residuals at the observation
VSET_TOL = 1e-8  # pu — complementarity residuals (exactly zero by construction)
RHO_TOL = 1e-4  # predicted vs. observed max rho
ISO_TOL = 1e-9  # no-isolation constraints must be identically satisfied


def _assert_balance_and_complementarity(sc: Scenario, env: Environment) -> None:
    mm = build_model(env, sc)
    sol = observation_solution(mm)

    max_p_balance = max(abs(evaluate_at_solution(mm, expr, sol)) for expr in mm.P_balance.values())
    max_q_balance = max(abs(evaluate_at_solution(mm, expr, sol)) for expr in mm.Q_balance.values())
    assert max_p_balance <= BALANCE_TOL, f"max |P_balance| = {max_p_balance:.2e}"
    assert max_q_balance <= BALANCE_TOL, f"max |Q_balance| = {max_q_balance:.2e}"

    max_vset = max(abs(evaluate_at_solution(mm, expr, sol)) for expr in mm.vset_residual.values())
    assert max_vset <= VSET_TOL, f"max |vset_residual| = {max_vset:.2e}"

    if mm.slack_theta_residual:
        max_slack_theta = max(abs(evaluate_at_solution(mm, expr, sol)) for expr in mm.slack_theta_residual.values())
        assert max_slack_theta <= VSET_TOL, f"max |slack_theta_residual| = {max_slack_theta:.2e}"


def _assert_predicted_rho_matches_observation(sc: Scenario, env: Environment) -> None:
    mm = build_model(env, sc)
    sol = observation_solution(mm)

    predicted_rho = compute_predicted_rho(mm, sol)
    np.testing.assert_allclose(
        predicted_rho,
        _observed_rho(sc, env),
        atol=RHO_TOL,
        err_msg="Predicted rho (from MINLP branch-flow expressions) does not " "match grid2op's observed rho",
    )


def _observed_rho(sc: Scenario, env: Environment) -> np.ndarray:
    """Reference rho computed the same way grid2op does: |I| / I_lim."""
    I_lim = env.get_thermal_limit().astype(float)
    S_or = np.sqrt(sc.p_or**2 + sc.q_or**2)
    I_or_amps = S_or * 1000.0 / (np.sqrt(3) * sc.v_or)
    return np.asarray(I_or_amps / I_lim)


def _assert_no_isolation_satisfied(sc: Scenario, env: Environment) -> None:
    """At the observed (binary-feasible) topology, no-isolation constraints hold."""
    a_obs = extract_binary_assignments(sc)

    line_pos_at_sub: list[list[int]] = [[] for _ in range(env.n_sub)]
    for line_id in range(env.n_line):
        line_pos_at_sub[int(env.line_or_to_subid[line_id])].append(int(env.line_or_pos_topo_vect[line_id]))
        line_pos_at_sub[int(env.line_ex_to_subid[line_id])].append(int(env.line_ex_pos_topo_vect[line_id]))

    nonline_pos_at_sub: list[list[int]] = [[] for _ in range(env.n_sub)]
    for g in range(env.n_gen):
        nonline_pos_at_sub[int(env.gen_to_subid[g])].append(int(env.gen_pos_topo_vect[g]))
    for d in range(env.n_load):
        nonline_pos_at_sub[int(env.load_to_subid[d])].append(int(env.load_pos_topo_vect[d]))

    max_violation = 0.0
    for s in range(env.n_sub):
        line_positions = line_pos_at_sub[s]
        for p in nonline_pos_at_sub[s]:
            bus2_count = sum(a_obs[q] for q in line_positions)
            bus1_count = sum(1 - a_obs[q] for q in line_positions)
            max_violation = max(max_violation, a_obs[p] - bus2_count)
            max_violation = max(max_violation, (1 - a_obs[p]) - bus1_count)

    assert max_violation <= ISO_TOL, f"no-isolation violation = {max_violation:.2e}"


def _assert_voltage_extraction_matches_complementarity(sc: Scenario, env: Environment) -> None:
    """V/theta extracted from the observation satisfy the generator setpoint
    equations on whichever busbar each generator actually sits — i.e. the
    bus-type complementarity constraints are consistent with grid2op's solve."""
    V_pu, theta_rad = extract_bus_voltages_pu(sc, env)
    a_obs = extract_binary_assignments(sc)

    max_residual = 0.0
    for g in range(env.n_gen):
        s = int(env.gen_to_subid[g])
        pos = int(env.gen_pos_topo_vect[g])
        b_idx = int(a_obs[pos])  # 0 -> busbar 1, 1 -> busbar 2
        V_set = float(sc.gen_v[g] / sc.vn_kv_by_sub[s])
        max_residual = max(max_residual, abs(V_pu[s, b_idx] - V_set))
        if bool(sc.gen_slack[g]):
            max_residual = max(max_residual, abs(theta_rad[s, b_idx]))

    assert max_residual <= 1e-6, f"max generator setpoint residual = {max_residual:.2e}"


def _assert_model_constraints(sc: Scenario, env: Environment) -> None:
    _assert_balance_and_complementarity(sc, env)
    _assert_predicted_rho_matches_observation(sc, env)
    _assert_no_isolation_satisfied(sc, env)
    _assert_voltage_extraction_matches_complementarity(sc, env)


def test_default_topology(default_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(default_scenario, env)


def test_sub1_split(sub1_split_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub1_split_scenario, env)


def test_sub3_split(sub3_split_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub3_split_scenario, env)


def test_sub5_split(sub5_split_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub5_split_scenario, env)


def test_sub0_split(sub0_split_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub0_split_scenario, env)


def test_sub2_split_load_bus2(sub2_split_load_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub2_split_load_bus2_scenario, env)


def test_sub9_split_load_bus2(sub9_split_load_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub9_split_load_bus2_scenario, env)


def test_sub10_all_bus2(sub10_all_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub10_all_bus2_scenario, env)


def test_sub13_all_bus2(sub13_all_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub13_all_bus2_scenario, env)


def test_line7_both_bus2(line7_both_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(line7_both_bus2_scenario, env)


def test_sub8_split_load_bus2(sub8_split_load_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub8_split_load_bus2_scenario, env)


def test_sub11_split_load_bus2(sub11_split_load_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub11_split_load_bus2_scenario, env)


def test_sub4_split(sub4_split_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub4_split_scenario, env)


def test_line10_both_bus2(line10_both_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(line10_both_bus2_scenario, env)


def test_line11_both_bus2(line11_both_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(line11_both_bus2_scenario, env)


def test_line12_both_bus2(line12_both_bus2_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(line12_both_bus2_scenario, env)


def test_sub1_sub8_split(sub1_sub8_split_scenario: Scenario, env: Environment) -> None:
    _assert_model_constraints(sub1_sub8_split_scenario, env)


# ---------------------------------------------------------------------------
# Solver smoke test — confirms SCIP can run on the model and returns a
# feasible solution at least as good as the status quo (thanks to warm-start).
# ---------------------------------------------------------------------------


def test_solve_recovers_current_topology_as_feasible(default_scenario: Scenario, env: Environment) -> None:
    from src.opf import extract_target_sub_assignment, solve

    target_sub = 1
    mm = build_model(env, default_scenario, target_sub=target_sub)
    status = solve(mm, time_limit=10.0, warm_start=True)

    assert status in ("optimal", "timelimit", "gaplimit")
    assert mm.model.getNSols() >= 1

    predicted_rho = compute_predicted_rho(mm)
    observed_rho = _observed_rho(default_scenario, env)

    # Warm-started with the observation: SCIP must never report something
    # *worse* than the status quo for the substation it's allowed to change.
    assert predicted_rho.max() <= observed_rho.max() + RHO_TOL

    assignment = extract_target_sub_assignment(mm)
    assert set(assignment.keys()) == {
        int(p)
        for p in range(
            sum(int(env.sub_info[s]) for s in range(target_sub)),
            sum(int(env.sub_info[s]) for s in range(target_sub + 1)),
        )
    }
    assert all(v in (0, 1) for v in assignment.values())
