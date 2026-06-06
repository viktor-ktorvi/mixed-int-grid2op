"""Tests for the symbolic branch power flow equations from scripts/symbolic_equations.py.

Each formula computes the power contribution of a branch to a specific busbar (1 or 2)
at the from- or to-substation, parameterised by binary topology actions a_f and a_t.

Convention (matching symbolic_equations.py):
  a_f = 0  →  from-end on busbar 1   (grid2op bus_id = 1)
  a_f = 1  →  from-end on busbar 2   (grid2op bus_id = 2)
  (same for a_t / to-end)
"""

import numpy as np
from grid2op.Environment import Environment

from src.scenarios import Scenario

# ---------------------------------------------------------------------------
# Admittance helpers (PYPOWER branch convention)
# ---------------------------------------------------------------------------


def _branch_admittances(branch_row: np.ndarray) -> tuple[complex, complex, complex, complex]:
    """Return Yff, Yft, Ytf, Ytt (complex, pu) from a _ppc branch row."""
    r, x, bc = branch_row[2], branch_row[3], branch_row[4]
    tap, shift = branch_row[8], branch_row[9]
    tau = tap * np.exp(1j * np.deg2rad(shift))
    y = 1.0 / (r + 1j * x)
    Yff = (y + 1j * bc / 2) / abs(tau) ** 2
    Yft = -y / np.conj(tau)
    Ytf = -y / tau
    Ytt = y + 1j * bc / 2
    return Yff, Yft, Ytf, Ytt


def _pu_voltages(sc: Scenario, env: Environment, line_idx: int) -> tuple[float, float, float, float]:
    """Return (Vm_or_pu, theta_or_rad, Vm_ex_pu, theta_ex_rad) for a line.

    Uses substation IDs (constant regardless of busbar assignment) to look up
    nominal kV, avoiding stale ppc internal bus indices after topology changes.
    """
    vn_or = sc.vn_kv_by_sub[env.line_or_to_subid[line_idx]]
    vn_ex = sc.vn_kv_by_sub[env.line_ex_to_subid[line_idx]]
    Vm_or = sc.v_or[line_idx] / vn_or
    Vm_ex = sc.v_ex[line_idx] / vn_ex
    theta_or = np.deg2rad(sc.theta_or[line_idx])
    theta_ex = np.deg2rad(sc.theta_ex[line_idx])
    return Vm_or, theta_or, Vm_ex, theta_ex


# ---------------------------------------------------------------------------
# Symbolic power equations (copied verbatim from symbolic_equations.py output)
# All return values are in per-unit; multiply by sn_mva for MW/Mvar.
# ---------------------------------------------------------------------------


def _P_f1(
    a_f: float,
    a_t: float,
    Vm_f: float,
    theta_f: float,
    Vm_t1: float,
    theta_t1: float,
    Vm_t2: float,
    theta_t2: float,
    Yff_r: float,
    Yff_i: float,
    Yft_r: float,
    Yft_i: float,
) -> float:
    return float(
        Vm_f
        * (1 - a_f)
        * (
            Vm_f * (1 - a_f) * (-Yff_i * np.sin(theta_f) + Yff_r * np.cos(theta_f)) * np.cos(theta_f)
            - Vm_f * (1 - a_f) * (-Yff_i * np.cos(theta_f) - Yff_r * np.sin(theta_f)) * np.sin(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * np.sin(theta_t1)
                + Vm_t1 * Yft_r * (1 - a_t) * np.cos(theta_t1)
                - Vm_t2 * Yft_i * a_t * np.sin(theta_t2)
                + Vm_t2 * Yft_r * a_t * np.cos(theta_t2)
            )
            * np.cos(theta_f)
            - (
                -Vm_t1 * Yft_i * (1 - a_t) * np.cos(theta_t1)
                - Vm_t1 * Yft_r * (1 - a_t) * np.sin(theta_t1)
                - Vm_t2 * Yft_i * a_t * np.cos(theta_t2)
                - Vm_t2 * Yft_r * a_t * np.sin(theta_t2)
            )
            * np.sin(theta_f)
        )
    )


def _Q_f1(
    a_f: float,
    a_t: float,
    Vm_f: float,
    theta_f: float,
    Vm_t1: float,
    theta_t1: float,
    Vm_t2: float,
    theta_t2: float,
    Yff_r: float,
    Yff_i: float,
    Yft_r: float,
    Yft_i: float,
) -> float:
    return float(
        Vm_f
        * (1 - a_f)
        * (
            Vm_f * (1 - a_f) * (-Yff_i * np.sin(theta_f) + Yff_r * np.cos(theta_f)) * np.sin(theta_f)
            + Vm_f * (1 - a_f) * (-Yff_i * np.cos(theta_f) - Yff_r * np.sin(theta_f)) * np.cos(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * np.sin(theta_t1)
                + Vm_t1 * Yft_r * (1 - a_t) * np.cos(theta_t1)
                - Vm_t2 * Yft_i * a_t * np.sin(theta_t2)
                + Vm_t2 * Yft_r * a_t * np.cos(theta_t2)
            )
            * np.sin(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * np.cos(theta_t1)
                - Vm_t1 * Yft_r * (1 - a_t) * np.sin(theta_t1)
                - Vm_t2 * Yft_i * a_t * np.cos(theta_t2)
                - Vm_t2 * Yft_r * a_t * np.sin(theta_t2)
            )
            * np.cos(theta_f)
        )
    )


def _P_f2(
    a_f: float,
    a_t: float,
    Vm_f: float,
    theta_f: float,
    Vm_t1: float,
    theta_t1: float,
    Vm_t2: float,
    theta_t2: float,
    Yff_r: float,
    Yff_i: float,
    Yft_r: float,
    Yft_i: float,
) -> float:
    return float(
        Vm_f
        * a_f
        * (
            Vm_f * a_f * (-Yff_i * np.sin(theta_f) + Yff_r * np.cos(theta_f)) * np.cos(theta_f)
            - Vm_f * a_f * (-Yff_i * np.cos(theta_f) - Yff_r * np.sin(theta_f)) * np.sin(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * np.sin(theta_t1)
                + Vm_t1 * Yft_r * (1 - a_t) * np.cos(theta_t1)
                - Vm_t2 * Yft_i * a_t * np.sin(theta_t2)
                + Vm_t2 * Yft_r * a_t * np.cos(theta_t2)
            )
            * np.cos(theta_f)
            - (
                -Vm_t1 * Yft_i * (1 - a_t) * np.cos(theta_t1)
                - Vm_t1 * Yft_r * (1 - a_t) * np.sin(theta_t1)
                - Vm_t2 * Yft_i * a_t * np.cos(theta_t2)
                - Vm_t2 * Yft_r * a_t * np.sin(theta_t2)
            )
            * np.sin(theta_f)
        )
    )


def _Q_f2(
    a_f: float,
    a_t: float,
    Vm_f: float,
    theta_f: float,
    Vm_t1: float,
    theta_t1: float,
    Vm_t2: float,
    theta_t2: float,
    Yff_r: float,
    Yff_i: float,
    Yft_r: float,
    Yft_i: float,
) -> float:
    return float(
        Vm_f
        * a_f
        * (
            Vm_f * a_f * (-Yff_i * np.sin(theta_f) + Yff_r * np.cos(theta_f)) * np.sin(theta_f)
            + Vm_f * a_f * (-Yff_i * np.cos(theta_f) - Yff_r * np.sin(theta_f)) * np.cos(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * np.sin(theta_t1)
                + Vm_t1 * Yft_r * (1 - a_t) * np.cos(theta_t1)
                - Vm_t2 * Yft_i * a_t * np.sin(theta_t2)
                + Vm_t2 * Yft_r * a_t * np.cos(theta_t2)
            )
            * np.sin(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * np.cos(theta_t1)
                - Vm_t1 * Yft_r * (1 - a_t) * np.sin(theta_t1)
                - Vm_t2 * Yft_i * a_t * np.cos(theta_t2)
                - Vm_t2 * Yft_r * a_t * np.sin(theta_t2)
            )
            * np.cos(theta_f)
        )
    )


def _P_t1(
    a_f: float,
    a_t: float,
    Vm_t: float,
    theta_t: float,
    Vm_f1: float,
    theta_f1: float,
    Vm_f2: float,
    theta_f2: float,
    Ytt_r: float,
    Ytt_i: float,
    Ytf_r: float,
    Ytf_i: float,
) -> float:
    return float(
        Vm_t
        * (1 - a_t)
        * (
            Vm_t * (1 - a_t) * (-Ytt_i * np.sin(theta_t) + Ytt_r * np.cos(theta_t)) * np.cos(theta_t)
            - Vm_t * (1 - a_t) * (-Ytt_i * np.cos(theta_t) - Ytt_r * np.sin(theta_t)) * np.sin(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * np.sin(theta_f1)
                + Vm_f1 * Ytf_r * (1 - a_f) * np.cos(theta_f1)
                - Vm_f2 * Ytf_i * a_f * np.sin(theta_f2)
                + Vm_f2 * Ytf_r * a_f * np.cos(theta_f2)
            )
            * np.cos(theta_t)
            - (
                -Vm_f1 * Ytf_i * (1 - a_f) * np.cos(theta_f1)
                - Vm_f1 * Ytf_r * (1 - a_f) * np.sin(theta_f1)
                - Vm_f2 * Ytf_i * a_f * np.cos(theta_f2)
                - Vm_f2 * Ytf_r * a_f * np.sin(theta_f2)
            )
            * np.sin(theta_t)
        )
    )


def _Q_t1(
    a_f: float,
    a_t: float,
    Vm_t: float,
    theta_t: float,
    Vm_f1: float,
    theta_f1: float,
    Vm_f2: float,
    theta_f2: float,
    Ytt_r: float,
    Ytt_i: float,
    Ytf_r: float,
    Ytf_i: float,
) -> float:
    return float(
        Vm_t
        * (1 - a_t)
        * (
            Vm_t * (1 - a_t) * (-Ytt_i * np.sin(theta_t) + Ytt_r * np.cos(theta_t)) * np.sin(theta_t)
            + Vm_t * (1 - a_t) * (-Ytt_i * np.cos(theta_t) - Ytt_r * np.sin(theta_t)) * np.cos(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * np.sin(theta_f1)
                + Vm_f1 * Ytf_r * (1 - a_f) * np.cos(theta_f1)
                - Vm_f2 * Ytf_i * a_f * np.sin(theta_f2)
                + Vm_f2 * Ytf_r * a_f * np.cos(theta_f2)
            )
            * np.sin(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * np.cos(theta_f1)
                - Vm_f1 * Ytf_r * (1 - a_f) * np.sin(theta_f1)
                - Vm_f2 * Ytf_i * a_f * np.cos(theta_f2)
                - Vm_f2 * Ytf_r * a_f * np.sin(theta_f2)
            )
            * np.cos(theta_t)
        )
    )


def _P_t2(
    a_f: float,
    a_t: float,
    Vm_t: float,
    theta_t: float,
    Vm_f1: float,
    theta_f1: float,
    Vm_f2: float,
    theta_f2: float,
    Ytt_r: float,
    Ytt_i: float,
    Ytf_r: float,
    Ytf_i: float,
) -> float:
    return float(
        Vm_t
        * a_t
        * (
            Vm_t * a_t * (-Ytt_i * np.sin(theta_t) + Ytt_r * np.cos(theta_t)) * np.cos(theta_t)
            - Vm_t * a_t * (-Ytt_i * np.cos(theta_t) - Ytt_r * np.sin(theta_t)) * np.sin(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * np.sin(theta_f1)
                + Vm_f1 * Ytf_r * (1 - a_f) * np.cos(theta_f1)
                - Vm_f2 * Ytf_i * a_f * np.sin(theta_f2)
                + Vm_f2 * Ytf_r * a_f * np.cos(theta_f2)
            )
            * np.cos(theta_t)
            - (
                -Vm_f1 * Ytf_i * (1 - a_f) * np.cos(theta_f1)
                - Vm_f1 * Ytf_r * (1 - a_f) * np.sin(theta_f1)
                - Vm_f2 * Ytf_i * a_f * np.cos(theta_f2)
                - Vm_f2 * Ytf_r * a_f * np.sin(theta_f2)
            )
            * np.sin(theta_t)
        )
    )


def _Q_t2(
    a_f: float,
    a_t: float,
    Vm_t: float,
    theta_t: float,
    Vm_f1: float,
    theta_f1: float,
    Vm_f2: float,
    theta_f2: float,
    Ytt_r: float,
    Ytt_i: float,
    Ytf_r: float,
    Ytf_i: float,
) -> float:
    return float(
        Vm_t
        * a_t
        * (
            Vm_t * a_t * (-Ytt_i * np.sin(theta_t) + Ytt_r * np.cos(theta_t)) * np.sin(theta_t)
            + Vm_t * a_t * (-Ytt_i * np.cos(theta_t) - Ytt_r * np.sin(theta_t)) * np.cos(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * np.sin(theta_f1)
                + Vm_f1 * Ytf_r * (1 - a_f) * np.cos(theta_f1)
                - Vm_f2 * Ytf_i * a_f * np.sin(theta_f2)
                + Vm_f2 * Ytf_r * a_f * np.cos(theta_f2)
            )
            * np.sin(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * np.cos(theta_f1)
                - Vm_f1 * Ytf_r * (1 - a_f) * np.sin(theta_f1)
                - Vm_f2 * Ytf_i * a_f * np.cos(theta_f2)
                - Vm_f2 * Ytf_r * a_f * np.sin(theta_f2)
            )
            * np.cos(theta_t)
        )
    )


# ---------------------------------------------------------------------------
# Core computation: evaluate all 8 equations for one line in one scenario
# ---------------------------------------------------------------------------


def _compute_line_powers(sc: Scenario, env: Environment, line_idx: int) -> tuple[float, ...]:
    """Return (Pf1, Qf1, Pf2, Qf2, Pt1, Qt1, Pt2, Qt2) in MW/Mvar."""
    Yff, Yft, Ytf, Ytt = _branch_admittances(sc.ppc_branch[line_idx])
    Vm_or, theta_or, Vm_ex, theta_ex = _pu_voltages(sc, env, line_idx)

    a_f = int(sc.topo_vect[env.line_or_pos_topo_vect[line_idx]]) - 1  # 0 or 1
    a_t = int(sc.topo_vect[env.line_ex_pos_topo_vect[line_idx]]) - 1

    # Route the actual voltage to the active busbar; set the inactive one to zero.
    if a_t == 0:
        Vm_t1, theta_t1 = Vm_ex, theta_ex
        Vm_t2, theta_t2 = 0.0, 0.0
    else:
        Vm_t1, theta_t1 = 0.0, 0.0
        Vm_t2, theta_t2 = Vm_ex, theta_ex

    if a_f == 0:
        Vm_f1, theta_f1 = Vm_or, theta_or
        Vm_f2, theta_f2 = 0.0, 0.0
    else:
        Vm_f1, theta_f1 = 0.0, 0.0
        Vm_f2, theta_f2 = Vm_or, theta_or

    kw = dict(
        a_f=a_f,
        a_t=a_t,
        Vm_f=Vm_or,
        theta_f=theta_or,
        Vm_t1=Vm_t1,
        theta_t1=theta_t1,
        Vm_t2=Vm_t2,
        theta_t2=theta_t2,
        Yff_r=Yff.real,
        Yff_i=Yff.imag,
        Yft_r=Yft.real,
        Yft_i=Yft.imag,
    )
    kw_t = dict(
        a_f=a_f,
        a_t=a_t,
        Vm_t=Vm_ex,
        theta_t=theta_ex,
        Vm_f1=Vm_f1,
        theta_f1=theta_f1,
        Vm_f2=Vm_f2,
        theta_f2=theta_f2,
        Ytt_r=Ytt.real,
        Ytt_i=Ytt.imag,
        Ytf_r=Ytf.real,
        Ytf_i=Ytf.imag,
    )

    base = sc.sn_mva
    return (
        _P_f1(**kw) * base,
        _Q_f1(**kw) * base,
        _P_f2(**kw) * base,
        _Q_f2(**kw) * base,
        _P_t1(**kw_t) * base,
        _Q_t1(**kw_t) * base,
        _P_t2(**kw_t) * base,
        _Q_t2(**kw_t) * base,
    )


# ---------------------------------------------------------------------------
# Shared test logic
# ---------------------------------------------------------------------------

ABS_TOL = 1e-3  # MW / Mvar


def _assert_scenario_powers(sc: Scenario, env: Environment) -> None:
    n_line = len(sc.p_or)
    for i in range(n_line):
        Pf1, Qf1, Pf2, Qf2, Pt1, Qt1, Pt2, Qt2 = _compute_line_powers(sc, env, i)
        a_f = int(sc.topo_vect[env.line_or_pos_topo_vect[i]]) - 1
        a_t = int(sc.topo_vect[env.line_ex_pos_topo_vect[i]]) - 1

        # Total from/to powers must match obs (sum of both busbar contributions)
        np.testing.assert_allclose(Pf1 + Pf2, sc.p_or[i], atol=ABS_TOL, err_msg=f"line {i}: P_or mismatch")
        np.testing.assert_allclose(Qf1 + Qf2, sc.q_or[i], atol=ABS_TOL, err_msg=f"line {i}: Q_or mismatch")
        np.testing.assert_allclose(Pt1 + Pt2, sc.p_ex[i], atol=ABS_TOL, err_msg=f"line {i}: P_ex mismatch")
        np.testing.assert_allclose(Qt1 + Qt2, sc.q_ex[i], atol=ABS_TOL, err_msg=f"line {i}: Q_ex mismatch")

        # Inactive busbar contributions must be zero
        if a_f == 0:
            np.testing.assert_allclose(Pf2, 0.0, atol=ABS_TOL, err_msg=f"line {i}: P_f2 should be 0 (a_f=0)")
            np.testing.assert_allclose(Qf2, 0.0, atol=ABS_TOL, err_msg=f"line {i}: Q_f2 should be 0 (a_f=0)")
        else:
            np.testing.assert_allclose(Pf1, 0.0, atol=ABS_TOL, err_msg=f"line {i}: P_f1 should be 0 (a_f=1)")
            np.testing.assert_allclose(Qf1, 0.0, atol=ABS_TOL, err_msg=f"line {i}: Q_f1 should be 0 (a_f=1)")

        if a_t == 0:
            np.testing.assert_allclose(Pt2, 0.0, atol=ABS_TOL, err_msg=f"line {i}: P_t2 should be 0 (a_t=0)")
            np.testing.assert_allclose(Qt2, 0.0, atol=ABS_TOL, err_msg=f"line {i}: Q_t2 should be 0 (a_t=0)")
        else:
            np.testing.assert_allclose(Pt1, 0.0, atol=ABS_TOL, err_msg=f"line {i}: P_t1 should be 0 (a_t=1)")
            np.testing.assert_allclose(Qt1, 0.0, atol=ABS_TOL, err_msg=f"line {i}: Q_t1 should be 0 (a_t=1)")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_default_topology(default_scenario: Scenario, env: Environment) -> None:
    """All lines on busbar 1 – baseline validation of the power equations."""
    _assert_scenario_powers(default_scenario, env)


def test_sub1_split(sub1_split_scenario: Scenario, env: Environment) -> None:
    """Sub 1 split: gen[0] and line_or[2] on busbar 2."""
    _assert_scenario_powers(sub1_split_scenario, env)


def test_sub3_split(sub3_split_scenario: Scenario, env: Environment) -> None:
    """Sub 3 split: line_or[16] and line_ex[5] on busbar 2."""
    _assert_scenario_powers(sub3_split_scenario, env)


def test_sub5_split(sub5_split_scenario: Scenario, env: Environment) -> None:
    """Sub 5 split: gen[2] and line_or[7] on busbar 2."""
    _assert_scenario_powers(sub5_split_scenario, env)


def test_sub0_split(sub0_split_scenario: Scenario, env: Environment) -> None:
    """Sub 0 split: gen[5] and line_or[1] on busbar 2."""
    _assert_scenario_powers(sub0_split_scenario, env)


def test_sub2_split_load_bus2(sub2_split_load_bus2_scenario: Scenario, env: Environment) -> None:
    """Sub 2 split: load[1] and line_ex[2] on busbar 2 (load on busbar 2)."""
    _assert_scenario_powers(sub2_split_load_bus2_scenario, env)


def test_sub9_split_load_bus2(sub9_split_load_bus2_scenario: Scenario, env: Environment) -> None:
    """Sub 9 split: load[6] and line_ex[10] on busbar 2 (load on busbar 2)."""
    _assert_scenario_powers(sub9_split_load_bus2_scenario, env)


def test_sub10_all_bus2(sub10_all_bus2_scenario: Scenario, env: Environment) -> None:
    """Sub 10: all elements (line_ex[7], line_ex[12], load[7]) on busbar 2."""
    _assert_scenario_powers(sub10_all_bus2_scenario, env)


def test_sub13_all_bus2(sub13_all_bus2_scenario: Scenario, env: Environment) -> None:
    """Sub 13: all elements (line_ex[11], line_ex[14], load[10]) on busbar 2."""
    _assert_scenario_powers(sub13_all_bus2_scenario, env)


def test_line7_both_bus2(line7_both_bus2_scenario: Scenario, env: Environment) -> None:
    """Line 7 with both or-end (sub 5 bus 2) and ex-end (sub 10 bus 2), applied in two steps."""
    _assert_scenario_powers(line7_both_bus2_scenario, env)


def test_sub8_split_load_bus2(sub8_split_load_bus2_scenario: Scenario, env: Environment) -> None:
    """Sub 8 split: load[5] and line_or[19] on busbar 2 (load on busbar 2)."""
    _assert_scenario_powers(sub8_split_load_bus2_scenario, env)


def test_sub11_split_load_bus2(sub11_split_load_bus2_scenario: Scenario, env: Environment) -> None:
    """Sub 11 split: load[8] and line_ex[8] on busbar 2 (load on busbar 2)."""
    _assert_scenario_powers(sub11_split_load_bus2_scenario, env)


def test_sub4_split(sub4_split_scenario: Scenario, env: Environment) -> None:
    """Sub 4 split: line_ex[4], line_ex[6], load[3] on busbar 2."""
    _assert_scenario_powers(sub4_split_scenario, env)


def test_line10_both_bus2(line10_both_bus2_scenario: Scenario, env: Environment) -> None:
    """Line 10 (sub8→sub9): or-end and ex-end both on busbar 2."""
    _assert_scenario_powers(line10_both_bus2_scenario, env)


def test_line11_both_bus2(line11_both_bus2_scenario: Scenario, env: Environment) -> None:
    """Line 11 (sub8→sub13): or-end and ex-end both on busbar 2."""
    _assert_scenario_powers(line11_both_bus2_scenario, env)


def test_line12_both_bus2(line12_both_bus2_scenario: Scenario, env: Environment) -> None:
    """Line 12 (sub9→sub10): or-end and ex-end both on busbar 2 (all of sub9 and sub10 on bus2)."""
    _assert_scenario_powers(line12_both_bus2_scenario, env)


def test_sub1_sub8_split(sub1_sub8_split_scenario: Scenario, env: Environment) -> None:
    """Sub 1 and sub 8 split in two sequential steps."""
    _assert_scenario_powers(sub1_sub8_split_scenario, env)
