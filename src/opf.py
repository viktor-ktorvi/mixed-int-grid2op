"""SCIP MINLP model (via pyscipopt) for one-substation topology optimization.

This is a *real* AC-power-flow-constrained MINLP: voltages are free variables
determined by per-bus power balance equations (not fixed to an observation),
generator dispatch follows slack/PV bus-type rules, and bus types themselves
switch with the binary topology variables via complementarity constraints.

All power quantities are in per-unit (divide by sn_mva to convert from MW/Mvar).
Bus assignment convention: a=0 → busbar 1, a=1 → busbar 2 (matches grid2op topo_vect - 1).
"""

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from grid2op.Environment import Environment
from pyscipopt import SCIP_PARAMEMPHASIS  # type: ignore[attr-defined]
from pyscipopt import Expr, Model, cos, quicksum, sin

from src.scenarios import Scenario

BUSES = (1, 2)

# Operational bounds (per-unit / radians) — tight enough to keep each
# NLP-relaxation node cheap to solve (the search was spending nearly all its
# budget re-solving trig-heavy relaxations over an unnecessarily large box),
# generous enough to never exclude a real grid2op-observed operating point.
# Empirically (across all SCENARIOS in src/scenarios.py, including stressed
# post-split states): |V| in [0.80, 1.10], |theta| in [-0.28, 0.19] rad,
# |Qg| up to ~1.6 pu — note net.gen's min/max_q_mvar ratings are NOT honoured
# by the backend (observed Q routinely exceeds them), so Qg gets a generic
# bound rather than one derived from those ratings. Pg (slack only) uses the
# real env.gen_pmin/pmax, which the observations always respect.
#
# theta in particular was previously left at +-pi/2 — ~6-9x wider than the
# observed +-0.28 rad envelope — which is the single most expensive box
# dimension to relax (every branch-flow expression is full of sin/cos terms
# of bus-angle differences); tightening it gives the relaxation by far the
# biggest per-node speedup of the three.
V_MIN, V_MAX = 0.78, 1.15
THETA_MIN, THETA_MAX = -0.45, 0.45
QG_MIN, QG_MAX = -3.0, 3.0


# ---------------------------------------------------------------------------
# Data extraction helpers (pure numpy — used for warm starts and references)
# ---------------------------------------------------------------------------


def extract_bus_voltages_pu(sc: Scenario, env: Environment) -> tuple[np.ndarray, np.ndarray]:
    """Per-bus voltages from a scenario observation.

    Returns V[n_sub, 2] (pu) and theta[n_sub, 2] (radians).
    Column 0 = busbar 1, column 1 = busbar 2.
    Unoccupied busbars default to 1.0 pu / 0.0 rad.
    """
    V = np.ones((env.n_sub, 2))
    theta = np.zeros((env.n_sub, 2))
    for line_id in range(env.n_line):
        for sub, v_kv, th_deg, pos in (
            (env.line_or_to_subid[line_id], sc.v_or[line_id], sc.theta_or[line_id], env.line_or_pos_topo_vect[line_id]),
            (env.line_ex_to_subid[line_id], sc.v_ex[line_id], sc.theta_ex[line_id], env.line_ex_pos_topo_vect[line_id]),
        ):
            b = int(sc.topo_vect[pos]) - 1  # 0-indexed: 0=busbar1, 1=busbar2
            V[int(sub), b] = float(v_kv) / float(sc.vn_kv_by_sub[int(sub)])
            theta[int(sub), b] = float(np.deg2rad(th_deg))
    return V, theta


def extract_binary_assignments(sc: Scenario) -> np.ndarray:
    """Bus assignments as 0/1 int array indexed by topo_vect position."""
    return (sc.topo_vect - 1).astype(int)


def _admittances(
    ppc_branch: np.ndarray, n_line: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Yff_r = np.zeros(n_line)
    Yff_i = np.zeros(n_line)
    Yft_r = np.zeros(n_line)
    Yft_i = np.zeros(n_line)
    Ytf_r = np.zeros(n_line)
    Ytf_i = np.zeros(n_line)
    Ytt_r = np.zeros(n_line)
    Ytt_i = np.zeros(n_line)
    for line_id in range(n_line):
        r, x, bc = ppc_branch[line_id, 2], ppc_branch[line_id, 3], ppc_branch[line_id, 4]
        tap, shift = ppc_branch[line_id, 8], ppc_branch[line_id, 9]
        tau = tap * np.exp(1j * np.deg2rad(shift))
        y = 1.0 / (r + 1j * x)
        Yff = (y + 1j * bc / 2) / abs(tau) ** 2
        Yft = -y / np.conj(tau)
        Ytf = -y / tau
        Ytt = y + 1j * bc / 2
        Yff_r[line_id], Yff_i[line_id] = Yff.real, Yff.imag
        Yft_r[line_id], Yft_i[line_id] = Yft.real, Yft.imag
        Ytf_r[line_id], Ytf_i[line_id] = Ytf.real, Ytf.imag
        Ytt_r[line_id], Ytt_i[line_id] = Ytt.real, Ytt.imag
    return Yff_r, Yff_i, Yft_r, Yft_i, Ytf_r, Ytf_i, Ytt_r, Ytt_i


# ---------------------------------------------------------------------------
# Branch power equations — structurally identical to test_branch_power_equations.py
# but using pyscipopt's sin/cos so inputs can be Var/Expr objects.
#
# Calling convention:
#   _scip_P_f1: Vm_f = V[sf, 1]  (busbar-1 voltage at from-sub)
#   _scip_P_f2: Vm_f = V[sf, 2]  (busbar-2 voltage at from-sub)
#   _scip_P_t1: Vm_t = V[st, 1], Vm_f1 = V[sf, 1], Vm_f2 = V[sf, 2]
#   _scip_P_t2: Vm_t = V[st, 2], same cross terms
# The (1-a_f)/a_f multipliers in the equations zero out the inactive busbar.
# ---------------------------------------------------------------------------


def _scip_P_f1(
    a_f: Any,
    a_t: Any,
    Vm_f: Any,
    theta_f: Any,
    Vm_t1: Any,
    theta_t1: Any,
    Vm_t2: Any,
    theta_t2: Any,
    Yff_r: Any,
    Yff_i: Any,
    Yft_r: Any,
    Yft_i: Any,
) -> Any:
    return (
        Vm_f
        * (1 - a_f)
        * (
            Vm_f * (1 - a_f) * (-Yff_i * sin(theta_f) + Yff_r * cos(theta_f)) * cos(theta_f)
            - Vm_f * (1 - a_f) * (-Yff_i * cos(theta_f) - Yff_r * sin(theta_f)) * sin(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * sin(theta_t1)
                + Vm_t1 * Yft_r * (1 - a_t) * cos(theta_t1)
                - Vm_t2 * Yft_i * a_t * sin(theta_t2)
                + Vm_t2 * Yft_r * a_t * cos(theta_t2)
            )
            * cos(theta_f)
            - (
                -Vm_t1 * Yft_i * (1 - a_t) * cos(theta_t1)
                - Vm_t1 * Yft_r * (1 - a_t) * sin(theta_t1)
                - Vm_t2 * Yft_i * a_t * cos(theta_t2)
                - Vm_t2 * Yft_r * a_t * sin(theta_t2)
            )
            * sin(theta_f)
        )
    )


def _scip_Q_f1(
    a_f: Any,
    a_t: Any,
    Vm_f: Any,
    theta_f: Any,
    Vm_t1: Any,
    theta_t1: Any,
    Vm_t2: Any,
    theta_t2: Any,
    Yff_r: Any,
    Yff_i: Any,
    Yft_r: Any,
    Yft_i: Any,
) -> Any:
    return (
        Vm_f
        * (1 - a_f)
        * (
            Vm_f * (1 - a_f) * (-Yff_i * sin(theta_f) + Yff_r * cos(theta_f)) * sin(theta_f)
            + Vm_f * (1 - a_f) * (-Yff_i * cos(theta_f) - Yff_r * sin(theta_f)) * cos(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * sin(theta_t1)
                + Vm_t1 * Yft_r * (1 - a_t) * cos(theta_t1)
                - Vm_t2 * Yft_i * a_t * sin(theta_t2)
                + Vm_t2 * Yft_r * a_t * cos(theta_t2)
            )
            * sin(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * cos(theta_t1)
                - Vm_t1 * Yft_r * (1 - a_t) * sin(theta_t1)
                - Vm_t2 * Yft_i * a_t * cos(theta_t2)
                - Vm_t2 * Yft_r * a_t * sin(theta_t2)
            )
            * cos(theta_f)
        )
    )


def _scip_P_f2(
    a_f: Any,
    a_t: Any,
    Vm_f: Any,
    theta_f: Any,
    Vm_t1: Any,
    theta_t1: Any,
    Vm_t2: Any,
    theta_t2: Any,
    Yff_r: Any,
    Yff_i: Any,
    Yft_r: Any,
    Yft_i: Any,
) -> Any:
    return (
        Vm_f
        * a_f
        * (
            Vm_f * a_f * (-Yff_i * sin(theta_f) + Yff_r * cos(theta_f)) * cos(theta_f)
            - Vm_f * a_f * (-Yff_i * cos(theta_f) - Yff_r * sin(theta_f)) * sin(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * sin(theta_t1)
                + Vm_t1 * Yft_r * (1 - a_t) * cos(theta_t1)
                - Vm_t2 * Yft_i * a_t * sin(theta_t2)
                + Vm_t2 * Yft_r * a_t * cos(theta_t2)
            )
            * cos(theta_f)
            - (
                -Vm_t1 * Yft_i * (1 - a_t) * cos(theta_t1)
                - Vm_t1 * Yft_r * (1 - a_t) * sin(theta_t1)
                - Vm_t2 * Yft_i * a_t * cos(theta_t2)
                - Vm_t2 * Yft_r * a_t * sin(theta_t2)
            )
            * sin(theta_f)
        )
    )


def _scip_Q_f2(
    a_f: Any,
    a_t: Any,
    Vm_f: Any,
    theta_f: Any,
    Vm_t1: Any,
    theta_t1: Any,
    Vm_t2: Any,
    theta_t2: Any,
    Yff_r: Any,
    Yff_i: Any,
    Yft_r: Any,
    Yft_i: Any,
) -> Any:
    return (
        Vm_f
        * a_f
        * (
            Vm_f * a_f * (-Yff_i * sin(theta_f) + Yff_r * cos(theta_f)) * sin(theta_f)
            + Vm_f * a_f * (-Yff_i * cos(theta_f) - Yff_r * sin(theta_f)) * cos(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * sin(theta_t1)
                + Vm_t1 * Yft_r * (1 - a_t) * cos(theta_t1)
                - Vm_t2 * Yft_i * a_t * sin(theta_t2)
                + Vm_t2 * Yft_r * a_t * cos(theta_t2)
            )
            * sin(theta_f)
            + (
                -Vm_t1 * Yft_i * (1 - a_t) * cos(theta_t1)
                - Vm_t1 * Yft_r * (1 - a_t) * sin(theta_t1)
                - Vm_t2 * Yft_i * a_t * cos(theta_t2)
                - Vm_t2 * Yft_r * a_t * sin(theta_t2)
            )
            * cos(theta_f)
        )
    )


def _scip_P_t1(
    a_f: Any,
    a_t: Any,
    Vm_t: Any,
    theta_t: Any,
    Vm_f1: Any,
    theta_f1: Any,
    Vm_f2: Any,
    theta_f2: Any,
    Ytt_r: Any,
    Ytt_i: Any,
    Ytf_r: Any,
    Ytf_i: Any,
) -> Any:
    return (
        Vm_t
        * (1 - a_t)
        * (
            Vm_t * (1 - a_t) * (-Ytt_i * sin(theta_t) + Ytt_r * cos(theta_t)) * cos(theta_t)
            - Vm_t * (1 - a_t) * (-Ytt_i * cos(theta_t) - Ytt_r * sin(theta_t)) * sin(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * sin(theta_f1)
                + Vm_f1 * Ytf_r * (1 - a_f) * cos(theta_f1)
                - Vm_f2 * Ytf_i * a_f * sin(theta_f2)
                + Vm_f2 * Ytf_r * a_f * cos(theta_f2)
            )
            * cos(theta_t)
            - (
                -Vm_f1 * Ytf_i * (1 - a_f) * cos(theta_f1)
                - Vm_f1 * Ytf_r * (1 - a_f) * sin(theta_f1)
                - Vm_f2 * Ytf_i * a_f * cos(theta_f2)
                - Vm_f2 * Ytf_r * a_f * sin(theta_f2)
            )
            * sin(theta_t)
        )
    )


def _scip_Q_t1(
    a_f: Any,
    a_t: Any,
    Vm_t: Any,
    theta_t: Any,
    Vm_f1: Any,
    theta_f1: Any,
    Vm_f2: Any,
    theta_f2: Any,
    Ytt_r: Any,
    Ytt_i: Any,
    Ytf_r: Any,
    Ytf_i: Any,
) -> Any:
    return (
        Vm_t
        * (1 - a_t)
        * (
            Vm_t * (1 - a_t) * (-Ytt_i * sin(theta_t) + Ytt_r * cos(theta_t)) * sin(theta_t)
            + Vm_t * (1 - a_t) * (-Ytt_i * cos(theta_t) - Ytt_r * sin(theta_t)) * cos(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * sin(theta_f1)
                + Vm_f1 * Ytf_r * (1 - a_f) * cos(theta_f1)
                - Vm_f2 * Ytf_i * a_f * sin(theta_f2)
                + Vm_f2 * Ytf_r * a_f * cos(theta_f2)
            )
            * sin(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * cos(theta_f1)
                - Vm_f1 * Ytf_r * (1 - a_f) * sin(theta_f1)
                - Vm_f2 * Ytf_i * a_f * cos(theta_f2)
                - Vm_f2 * Ytf_r * a_f * sin(theta_f2)
            )
            * cos(theta_t)
        )
    )


def _scip_P_t2(
    a_f: Any,
    a_t: Any,
    Vm_t: Any,
    theta_t: Any,
    Vm_f1: Any,
    theta_f1: Any,
    Vm_f2: Any,
    theta_f2: Any,
    Ytt_r: Any,
    Ytt_i: Any,
    Ytf_r: Any,
    Ytf_i: Any,
) -> Any:
    return (
        Vm_t
        * a_t
        * (
            Vm_t * a_t * (-Ytt_i * sin(theta_t) + Ytt_r * cos(theta_t)) * cos(theta_t)
            - Vm_t * a_t * (-Ytt_i * cos(theta_t) - Ytt_r * sin(theta_t)) * sin(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * sin(theta_f1)
                + Vm_f1 * Ytf_r * (1 - a_f) * cos(theta_f1)
                - Vm_f2 * Ytf_i * a_f * sin(theta_f2)
                + Vm_f2 * Ytf_r * a_f * cos(theta_f2)
            )
            * cos(theta_t)
            - (
                -Vm_f1 * Ytf_i * (1 - a_f) * cos(theta_f1)
                - Vm_f1 * Ytf_r * (1 - a_f) * sin(theta_f1)
                - Vm_f2 * Ytf_i * a_f * cos(theta_f2)
                - Vm_f2 * Ytf_r * a_f * sin(theta_f2)
            )
            * sin(theta_t)
        )
    )


def _scip_Q_t2(
    a_f: Any,
    a_t: Any,
    Vm_t: Any,
    theta_t: Any,
    Vm_f1: Any,
    theta_f1: Any,
    Vm_f2: Any,
    theta_f2: Any,
    Ytt_r: Any,
    Ytt_i: Any,
    Ytf_r: Any,
    Ytf_i: Any,
) -> Any:
    return (
        Vm_t
        * a_t
        * (
            Vm_t * a_t * (-Ytt_i * sin(theta_t) + Ytt_r * cos(theta_t)) * sin(theta_t)
            + Vm_t * a_t * (-Ytt_i * cos(theta_t) - Ytt_r * sin(theta_t)) * cos(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * sin(theta_f1)
                + Vm_f1 * Ytf_r * (1 - a_f) * cos(theta_f1)
                - Vm_f2 * Ytf_i * a_f * sin(theta_f2)
                + Vm_f2 * Ytf_r * a_f * cos(theta_f2)
            )
            * sin(theta_t)
            + (
                -Vm_f1 * Ytf_i * (1 - a_f) * cos(theta_f1)
                - Vm_f1 * Ytf_r * (1 - a_f) * sin(theta_f1)
                - Vm_f2 * Ytf_i * a_f * cos(theta_f2)
                - Vm_f2 * Ytf_r * a_f * sin(theta_f2)
            )
            * cos(theta_t)
        )
    )


# ---------------------------------------------------------------------------
# build_model helpers — split out to keep build_model's complexity in check.
# ---------------------------------------------------------------------------


def _build_branch_flow_expressions(
    env: Environment,
    a: dict[int, Any],
    V: dict[tuple[int, int], Any],
    theta: dict[tuple[int, int], Any],
    admittances: tuple[np.ndarray, ...],
) -> tuple[dict[int, Any], ...]:
    """Build per-line, per-busbar branch-power expressions.

    Returns (P_f1, Q_f1, P_f2, Q_f2, P_t1, Q_t1, P_t2, Q_t2, P_or_pu, Q_or_pu, V_or_expr),
    each a dict keyed by line id.
    """
    Yff_r, Yff_i, Yft_r, Yft_i, Ytf_r, Ytf_i, Ytt_r, Ytt_i = admittances
    or_sub, ex_sub = env.line_or_to_subid, env.line_ex_to_subid
    or_pos, ex_pos = env.line_or_pos_topo_vect, env.line_ex_pos_topo_vect

    P_f1, Q_f1, P_f2, Q_f2 = {}, {}, {}, {}
    P_t1, Q_t1, P_t2, Q_t2 = {}, {}, {}, {}
    P_or_pu, Q_or_pu, V_or_expr = {}, {}, {}

    for line_id in range(env.n_line):
        sf, st = int(or_sub[line_id]), int(ex_sub[line_id])
        af, at = a[int(or_pos[line_id])], a[int(ex_pos[line_id])]

        f_kw = dict(
            a_f=af,
            a_t=at,
            Vm_t1=V[st, 1],
            theta_t1=theta[st, 1],
            Vm_t2=V[st, 2],
            theta_t2=theta[st, 2],
            Yff_r=Yff_r[line_id],
            Yff_i=Yff_i[line_id],
            Yft_r=Yft_r[line_id],
            Yft_i=Yft_i[line_id],
        )
        t_kw = dict(
            a_f=af,
            a_t=at,
            Vm_f1=V[sf, 1],
            theta_f1=theta[sf, 1],
            Vm_f2=V[sf, 2],
            theta_f2=theta[sf, 2],
            Ytt_r=Ytt_r[line_id],
            Ytt_i=Ytt_i[line_id],
            Ytf_r=Ytf_r[line_id],
            Ytf_i=Ytf_i[line_id],
        )

        P_f1[line_id] = _scip_P_f1(Vm_f=V[sf, 1], theta_f=theta[sf, 1], **f_kw)
        Q_f1[line_id] = _scip_Q_f1(Vm_f=V[sf, 1], theta_f=theta[sf, 1], **f_kw)
        P_f2[line_id] = _scip_P_f2(Vm_f=V[sf, 2], theta_f=theta[sf, 2], **f_kw)
        Q_f2[line_id] = _scip_Q_f2(Vm_f=V[sf, 2], theta_f=theta[sf, 2], **f_kw)

        P_t1[line_id] = _scip_P_t1(Vm_t=V[st, 1], theta_t=theta[st, 1], **t_kw)
        Q_t1[line_id] = _scip_Q_t1(Vm_t=V[st, 1], theta_t=theta[st, 1], **t_kw)
        P_t2[line_id] = _scip_P_t2(Vm_t=V[st, 2], theta_t=theta[st, 2], **t_kw)
        Q_t2[line_id] = _scip_Q_t2(Vm_t=V[st, 2], theta_t=theta[st, 2], **t_kw)

        P_or_pu[line_id] = P_f1[line_id] + P_f2[line_id]
        Q_or_pu[line_id] = Q_f1[line_id] + Q_f2[line_id]
        V_or_expr[line_id] = V[sf, 1] * (1 - af) + V[sf, 2] * af

    return P_f1, Q_f1, P_f2, Q_f2, P_t1, Q_t1, P_t2, Q_t2, P_or_pu, Q_or_pu, V_or_expr


def _add_power_balance_constraints(
    m: Model,
    env: Environment,
    sc: Scenario,
    a: dict[int, Any],
    V: dict[tuple[int, int], Any],
    Pg: dict[int, Any],
    Qg: dict[int, Any],
    branch_flows: tuple[dict[int, Any], ...],
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any]]:
    """Add per-(substation, busbar) P and Q balance constraints:
    injections == branch power leaving that bus. Returns the residual
    expressions (LHS - RHS), stored for constraint-checking tests.
    """
    P_f1, Q_f1, P_f2, Q_f2, P_t1, Q_t1, P_t2, Q_t2 = branch_flows
    n_sub = env.n_sub
    or_sub, ex_sub = env.line_or_to_subid, env.line_ex_to_subid

    gens_at_sub: list[list[int]] = [[] for _ in range(n_sub)]
    for g in range(env.n_gen):
        gens_at_sub[int(env.gen_to_subid[g])].append(g)

    loads_at_sub: list[list[int]] = [[] for _ in range(n_sub)]
    for d in range(env.n_load):
        loads_at_sub[int(env.load_to_subid[d])].append(d)

    # Shunts (e.g. reactive compensation) are not part of grid2op's action
    # space — they sit permanently on busbar 1 of their substation.
    shunts_at_sub: list[list[int]] = [[] for _ in range(n_sub)]
    for sh in range(len(sc.shunt_subs)):
        shunts_at_sub[int(sc.shunt_subs[sh])].append(sh)

    or_lines_at_sub: list[list[int]] = [[] for _ in range(n_sub)]
    ex_lines_at_sub: list[list[int]] = [[] for _ in range(n_sub)]
    for line_id in range(env.n_line):
        or_lines_at_sub[int(or_sub[line_id])].append(line_id)
        ex_lines_at_sub[int(ex_sub[line_id])].append(line_id)

    def _indicator(pos: int, b: int) -> Any:
        return a[pos] if b == 2 else (1 - a[pos])

    def _injection(
        s: int, b: int, gen_dispatch: dict[int, Any], load_power: np.ndarray, shunt_rated: np.ndarray
    ) -> Any:
        terms = [gen_dispatch[g] * _indicator(int(env.gen_pos_topo_vect[g]), b) for g in gens_at_sub[s]]
        terms += [
            -(float(load_power[d]) / sc.sn_mva) * _indicator(int(env.load_pos_topo_vect[d]), b) for d in loads_at_sub[s]
        ]
        if b == 1:
            # A shunt is a fixed admittance: its actual injection scales with
            # the square of its per-unit bus voltage, S_actual = S_rated * V_pu**2
            # — expressed via the free voltage variable V[s,1] (not a snapshot
            # constant, so it stays AC-consistent under any solved V).
            # net.shunt.{p,q}_mvar follow the load (consumption) sign convention;
            # negate to express as an injection like Pg/Qg.
            terms += [-(float(shunt_rated[sh]) / sc.sn_mva) * V[s, 1] ** 2 for sh in shunts_at_sub[s]]
        return quicksum(terms) if terms else Expr()

    def _branch_flow(
        s: int,
        b: int,
        or_flow1: dict[int, Any],
        or_flow2: dict[int, Any],
        ex_flow1: dict[int, Any],
        ex_flow2: dict[int, Any],
    ) -> Any:
        terms = [or_flow1[line_id] if b == 1 else or_flow2[line_id] for line_id in or_lines_at_sub[s]]
        terms += [ex_flow1[line_id] if b == 1 else ex_flow2[line_id] for line_id in ex_lines_at_sub[s]]
        return quicksum(terms) if terms else Expr()

    P_balance: dict[tuple[int, int], Any] = {}
    Q_balance: dict[tuple[int, int], Any] = {}

    for s in range(n_sub):
        for b in BUSES:
            P_inj = _injection(s, b, Pg, sc.load_p, sc.shunt_p_rated)
            Q_inj = _injection(s, b, Qg, sc.load_q, sc.shunt_q_rated)
            P_branch = _branch_flow(s, b, P_f1, P_f2, P_t1, P_t2)
            Q_branch = _branch_flow(s, b, Q_f1, Q_f2, Q_t1, Q_t2)

            P_balance[s, b] = P_inj - P_branch
            Q_balance[s, b] = Q_inj - Q_branch
            m.addCons(P_balance[s, b] == 0, name=f"P_balance_s{s}_b{b}")
            m.addCons(Q_balance[s, b] == 0, name=f"Q_balance_s{s}_b{b}")

    return P_balance, Q_balance


# ---------------------------------------------------------------------------
# Model bundle
# ---------------------------------------------------------------------------


@dataclass
class MINLPModel:
    """Bundles the SCIP model with all variables/expressions tests and the
    agent need to access (pyscipopt has no Pyomo-style component lookup)."""

    model: Model
    env: Environment
    sc: Scenario
    free_subs: tuple[int, ...] | None

    a: dict[int, Any]  # binary bus-assignment vars, by topo_vect position
    V: dict[tuple[int, int], Any]  # voltage magnitude vars (pu), by (sub, bus)
    theta: dict[tuple[int, int], Any]  # voltage angle vars (rad), by (sub, bus)
    Pg: dict[int, Any]  # gen active power (pu): Var for slack, float for PV
    Qg: dict[int, Any]  # gen reactive power (pu): Var for all gens

    P_or_pu: dict[int, Any] = field(default_factory=dict)  # line-power expressions
    Q_or_pu: dict[int, Any] = field(default_factory=dict)
    V_or: dict[int, Any] = field(default_factory=dict)  # or-end voltage expression

    # Residual expressions (LHS - RHS), stored for constraint-checking tests:
    P_balance: dict[tuple[int, int], Any] = field(default_factory=dict)  # (sub, bus) -> P_inj - P_branch
    Q_balance: dict[tuple[int, int], Any] = field(default_factory=dict)
    vset_residual: dict[tuple[int, int], Any] = field(default_factory=dict)  # (gen, bus) -> a_gate * (V - V_set)
    slack_theta_residual: dict[tuple[int, int], Any] = field(default_factory=dict)  # (gen, bus) -> a_gate * theta

    rho_sq: Any = None  # objective var: max_l rho[line_id]^2
    I_lim_pu: np.ndarray = field(default_factory=lambda: np.empty(0))  # per-line thermal limit (pu current)


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------


def build_model(
    env: Environment,
    sc: Scenario,
    target_sub: int | Sequence[int] | None = None,
) -> MINLPModel:
    """Build the SCIP MINLP model for AC-feasible topology optimization.

    Variables:
      a[pos]      binary bus assignment (0 → busbar 1, 1 → busbar 2)
      V[s,b]      voltage magnitude (pu),  free, bounded
      theta[s,b]  voltage angle (rad),     free, bounded
      Pg[g]/Qg[g] generator dispatch (pu); Pg is a Var only for the slack
                  generator (PV generators keep their observed P setpoint).

    Constraints:
      - complementarity bus-type constraints: pin V (and, for slack, theta=0)
        to the generator's setpoint on whichever busbar it ends up connected.
      - per-bus P and Q power balance (injections = branch flows out).
      - no-isolated-injection (linear in the binaries).

    Objective: minimize rho_sq = max_l (|S_or[line_id]| / (I_lim_pu[line_id]·V_or[line_id]))^2,
    via the epigraph reformulation  P_or² + Q_or² ≤ rho_sq · (I_lim_pu·V_or)².

    Args:
        target_sub: substation (or substations) whose bus-assignment binaries
                    are free. All other binaries are fixed to their current
                    sc.topo_vect values. Pass a single int to free one
                    substation, a sequence of ints to free several jointly
                    (e.g. a connected pair), or None to leave every binary
                    free (used for constraint-checking tests against a full
                    observation).
    """
    n_sub = env.n_sub
    n_line = env.n_line

    Yff_r, Yff_i, Yft_r, Yft_i, Ytf_r, Ytf_i, Ytt_r, Ytt_i = _admittances(sc.ppc_branch, n_line)

    vn_or = sc.vn_kv_by_sub[env.line_or_to_subid]
    I_lim_pu = env.get_thermal_limit() * np.sqrt(3) * vn_or / (sc.sn_mva * 1000.0)

    or_sub = env.line_or_to_subid
    ex_sub = env.line_ex_to_subid
    or_pos = env.line_or_pos_topo_vect
    ex_pos = env.line_ex_pos_topo_vect

    sub_positions: list[list[int]] = []
    offset = 0
    for s in range(n_sub):
        k = int(env.sub_info[s])
        sub_positions.append(list(range(offset, offset + k)))
        offset += k
    n_topo = int(sum(env.sub_info))

    m = Model("topology_minlp")
    m.hideOutput()

    vset_residual: dict[tuple[int, int], Any] = {}
    slack_theta_residual: dict[tuple[int, int], Any] = {}

    # ------------------------------------------------------------------
    # Binary bus-assignment variables
    # ------------------------------------------------------------------
    a: dict[int, Any] = {pos: m.addVar(f"a_{pos}", vtype="B") for pos in range(n_topo)}

    free_subs: tuple[int, ...] | None
    if target_sub is None:
        free_subs = None
    elif isinstance(target_sub, int):
        free_subs = (target_sub,)
    else:
        free_subs = tuple(target_sub)

    a_current = (sc.topo_vect - 1).astype(int)
    if free_subs is not None:
        free_positions = {pos for s in free_subs for pos in sub_positions[s]}
        for pos in range(n_topo):
            if pos not in free_positions:
                m.chgVarLb(a[pos], float(a_current[pos]))
                m.chgVarUb(a[pos], float(a_current[pos]))

    # ------------------------------------------------------------------
    # Voltage variables — free, AC-power-flow-determined (NOT fixed)
    # ------------------------------------------------------------------
    V: dict[tuple[int, int], Any] = {}
    theta: dict[tuple[int, int], Any] = {}
    for s in range(n_sub):
        for b in BUSES:
            V[s, b] = m.addVar(f"V_{s}_{b}", lb=V_MIN, ub=V_MAX)
            theta[s, b] = m.addVar(f"theta_{s}_{b}", lb=THETA_MIN, ub=THETA_MAX)

    # ------------------------------------------------------------------
    # Generator dispatch variables — slack: Pg & Qg free; PV: Pg fixed at
    # setpoint (pandapower convention), Qg free.
    # ------------------------------------------------------------------
    Pg: dict[int, Any] = {}
    Qg: dict[int, Any] = {}
    for g in range(env.n_gen):
        if bool(sc.gen_slack[g]):
            Pg[g] = m.addVar(
                f"Pg_{g}",
                lb=float(env.gen_pmin[g]) / sc.sn_mva,
                ub=float(env.gen_pmax[g]) / sc.sn_mva,
            )
        else:
            Pg[g] = float(sc.gen_p[g] / sc.sn_mva)
        Qg[g] = m.addVar(f"Qg_{g}", lb=QG_MIN, ub=QG_MAX)

    # ------------------------------------------------------------------
    # Complementarity bus-type constraints.
    # A generator g sitting on busbar b pins that bus's voltage magnitude
    # to its setpoint; if g is the slack it additionally pins theta = 0
    # (angle reference).  The (1-a)/a gating means the constraint is only
    # active for the busbar the generator actually ends up on.
    # ------------------------------------------------------------------
    for g in range(env.n_gen):
        s = int(env.gen_to_subid[g])
        pos = int(env.gen_pos_topo_vect[g])
        V_set = float(sc.gen_v[g] / sc.vn_kv_by_sub[s])
        vset_residual[g, 1] = (1 - a[pos]) * (V[s, 1] - V_set)
        vset_residual[g, 2] = a[pos] * (V[s, 2] - V_set)
        m.addCons(vset_residual[g, 1] == 0, name=f"vset_g{g}_b1")
        m.addCons(vset_residual[g, 2] == 0, name=f"vset_g{g}_b2")
        if bool(sc.gen_slack[g]):
            slack_theta_residual[g, 1] = (1 - a[pos]) * theta[s, 1]
            slack_theta_residual[g, 2] = a[pos] * theta[s, 2]
            m.addCons(slack_theta_residual[g, 1] == 0, name=f"slack_theta_g{g}_b1")
            m.addCons(slack_theta_residual[g, 2] == 0, name=f"slack_theta_g{g}_b2")

    # ------------------------------------------------------------------
    # Branch power expressions (per-unit, busbar-decomposed)
    # ------------------------------------------------------------------
    admittances = (Yff_r, Yff_i, Yft_r, Yft_i, Ytf_r, Ytf_i, Ytt_r, Ytt_i)
    P_f1, Q_f1, P_f2, Q_f2, P_t1, Q_t1, P_t2, Q_t2, P_or_pu, Q_or_pu, V_or_expr = _build_branch_flow_expressions(
        env, a, V, theta, admittances
    )

    # ------------------------------------------------------------------
    # Per-bus power balance:  injections(s,b) == branch power leaving (s,b)
    # ------------------------------------------------------------------
    branch_flows = (P_f1, Q_f1, P_f2, Q_f2, P_t1, Q_t1, P_t2, Q_t2)
    P_balance, Q_balance = _add_power_balance_constraints(m, env, sc, a, V, Pg, Qg, branch_flows)

    # ------------------------------------------------------------------
    # No-isolated-injection constraints (linear in the binaries):
    # a load/generator must share its busbar with at least one line endpoint.
    # ------------------------------------------------------------------
    line_pos_at_sub: list[list[int]] = [[] for _ in range(n_sub)]
    for line_id in range(n_line):
        line_pos_at_sub[int(or_sub[line_id])].append(int(or_pos[line_id]))
        line_pos_at_sub[int(ex_sub[line_id])].append(int(ex_pos[line_id]))

    nonline_pos_at_sub: list[list[int]] = [[] for _ in range(n_sub)]
    for g in range(env.n_gen):
        nonline_pos_at_sub[int(env.gen_to_subid[g])].append(int(env.gen_pos_topo_vect[g]))
    for d in range(env.n_load):
        nonline_pos_at_sub[int(env.load_to_subid[d])].append(int(env.load_pos_topo_vect[d]))

    for s in range(n_sub):
        line_positions = line_pos_at_sub[s]
        for p in nonline_pos_at_sub[s]:
            m.addCons(quicksum(a[q] for q in line_positions) >= a[p], name=f"no_isolated_bus2_s{s}_p{p}")
            m.addCons(quicksum(1 - a[q] for q in line_positions) >= (1 - a[p]), name=f"no_isolated_bus1_s{s}_p{p}")

    # ------------------------------------------------------------------
    # Objective: minimize rho_sq = max_l rho[line_id]^2 via epigraph constraints
    #   P_or[line_id]^2 + Q_or[line_id]^2 <= rho_sq * (I_lim_pu[line_id] * V_or[line_id])^2
    # ------------------------------------------------------------------
    rho_sq = m.addVar("rho_sq", lb=0.0, ub=10.0)
    for line_id in range(n_line):
        lhs = P_or_pu[line_id] ** 2 + Q_or_pu[line_id] ** 2
        rhs = rho_sq * (float(I_lim_pu[line_id]) * V_or_expr[line_id]) ** 2
        m.addCons(lhs <= rhs, name=f"rho_epigraph_l{line_id}")
    m.setObjective(rho_sq, sense="minimize")

    return MINLPModel(
        model=m,
        env=env,
        sc=sc,
        free_subs=free_subs,
        a=a,
        V=V,
        theta=theta,
        Pg=Pg,
        Qg=Qg,
        P_or_pu=P_or_pu,
        Q_or_pu=Q_or_pu,
        V_or=V_or_expr,
        P_balance=P_balance,
        Q_balance=Q_balance,
        vset_residual=vset_residual,
        slack_theta_residual=slack_theta_residual,
        rho_sq=rho_sq,
        I_lim_pu=I_lim_pu,
    )


# ---------------------------------------------------------------------------
# Observation feeding, solving, and solution extraction
# ---------------------------------------------------------------------------


def observation_solution(mm: MINLPModel) -> Any:
    """Build a (non-solved) SCIP Solution with every variable set to its
    observed value — mirrors the old Pyomo "fix and evaluate" pattern without
    asking the solver to *certify* feasibility (its tolerances are tighter
    than the small numerical mismatch between recomputed trig expressions and
    grid2op's reported flows; see ABS_TOL in test_branch_power_equations.py).

    Use evaluate_at_solution(mm, expr, sol) to read out constraint residuals.
    """
    sc, env = mm.sc, mm.env
    m = mm.model
    sol = m.createSol()

    V_pu, theta_rad = extract_bus_voltages_pu(sc, env)
    a_obs = extract_binary_assignments(sc)

    for s in range(env.n_sub):
        for b_idx, b in enumerate(BUSES):
            m.setSolVal(sol, mm.V[s, b], float(V_pu[s, b_idx]))
            m.setSolVal(sol, mm.theta[s, b], float(theta_rad[s, b_idx]))

    for pos, var in mm.a.items():
        m.setSolVal(sol, var, float(a_obs[pos]))

    for g in range(env.n_gen):
        if not isinstance(mm.Pg[g], (int, float)):
            m.setSolVal(sol, mm.Pg[g], float(sc.gen_p[g] / sc.sn_mva))
        m.setSolVal(sol, mm.Qg[g], float(sc.gen_q[g] / sc.sn_mva))

    m.setSolVal(sol, mm.rho_sq, 4.0)  # generous — keeps epigraph constraints loose
    return sol


def solve(mm: MINLPModel, time_limit: float | None = 30.0, warm_start: bool = True) -> str:
    """Run SCIP on the model. Returns the solver status string.

    With warm_start=True (default), the observation is fed to SCIP as an
    initial incumbent solution via addSol — since the current topology is
    always AC-feasible, this gives the (non-convex, trig-heavy) solver a
    known-good starting point and dramatically improves practical behaviour
    under a time limit (it never returns worse than the status quo).

    We don't care about proving optimality (the time limit always cuts the
    search off long before the gap closes on a nonconvex MINLP) — only about
    finding as many *distinct, improving* topology assignments as possible
    within the budget. SCIP_PARAMEMPHASIS.FEASIBILITY retunes node selection,
    branching and heuristic frequencies toward exactly that: spend the budget
    diving for good incumbents and exploring diverse branches rather than
    tightening the dual bound.
    """
    mm.model.setEmphasis(SCIP_PARAMEMPHASIS.FEASIBILITY)
    # Quasi-Newton Hessian approximation: the exact second derivatives of our
    # sin/cos-laden branch-flow expressions are expensive to form and evaluate,
    # and the B&B relaxation only needs a *bound*, not a tightly converged NLP
    # solution — limited-memory cuts per-node NLP-solve cost substantially
    # (observed ~35% fewer NLP iterations) at no cost to model correctness.
    mm.model.setParam("nlpi/ipopt/hessian_approximation", "limited-memory")
    if time_limit is not None:
        mm.model.setParam("limits/time", time_limit)
    if warm_start:
        mm.model.addSol(observation_solution(mm), free=True)
    mm.model.optimize()
    return str(mm.model.getStatus())


def evaluate_at_solution(mm: MINLPModel, expr: Any, sol: Any = None) -> float:
    """Evaluate an arbitrary model expression at the given (or best known) solution."""
    if sol is None:
        sol = mm.model.getBestSol()
    return float(mm.model.getSolVal(sol, expr))


def get_value(mm: MINLPModel, var: Any, sol: Any = None) -> float:
    """Read a variable's value at the given (or best known) solution."""
    if isinstance(var, (int, float)):
        return float(var)
    if sol is None:
        sol = mm.model.getBestSol()
    return float(mm.model.getSolVal(sol, var))


def extract_sub_assignment(mm: MINLPModel, sub: int, sol: Any = None) -> dict[int, int]:
    """Solved bus assignment (0/1) for each topo_vect position at the given substation.

    `sub` must be one of the substations whose binaries were left free
    (mm.free_subs is None or contains it).
    """
    assert mm.free_subs is None or sub in mm.free_subs
    env = mm.env
    offset = sum(int(env.sub_info[s]) for s in range(sub))
    k = int(env.sub_info[sub])
    return {pos: int(round(get_value(mm, mm.a[pos], sol))) for pos in range(offset, offset + k)}


def compute_predicted_rho(mm: MINLPModel, sol: Any = None) -> np.ndarray:
    """Per-line predicted loading ratio (rho) at the given (or best known) solution."""
    if sol is None:
        sol = mm.model.getBestSol()
    n_line = mm.env.n_line
    rho = np.zeros(n_line)
    for line_id in range(n_line):
        P = evaluate_at_solution(mm, mm.P_or_pu[line_id], sol)
        Q = evaluate_at_solution(mm, mm.Q_or_pu[line_id], sol)
        V_or = evaluate_at_solution(mm, mm.V_or[line_id], sol)
        denom = float(mm.I_lim_pu[line_id]) * V_or
        rho[line_id] = np.sqrt(P**2 + Q**2) / denom if denom > 0 else 0.0
    return rho
