"""Shared binomial market, wealth grid, portfolio menu, and exact MDP utilities.

All three tasks import this module to guarantee an identical finite,
time-homogeneous MDP across Value Iteration (Task 1), Policy Iteration
(Task 2), and First-visit Monte Carlo Control (Task 3).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# 1. Market Parameters (d = 10 US Memory & Data Storage Sector Stocks)
# ---------------------------------------------------------------------------
TICKERS: List[str] = [
    "NTAP", "NTNX", "PSTG", "SIMO", "STX",
    "WDC", "LRCX", "RMBS", "MU", "SNDK",
]
R_PLUS = np.array(
    [0.045, 0.052, 0.058, 0.064, 0.070, 0.076, 0.084, 0.092, 0.102, 0.132],
    dtype=float,
)
R_MINUS = np.array(
    [-0.038, -0.043, -0.048, -0.054, -0.058, -0.062, -0.068, -0.076, -0.082, -0.105],
    dtype=float,
)
P_UP = np.array(
    [0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.49],
    dtype=float,
)

# ---------------------------------------------------------------------------
# 2. Wealth Grid, Utility, and Discount Parameters
# ---------------------------------------------------------------------------
L_BOUND = 93.0
X0 = 100.0
H_BOUND = 107.0
GRID = np.arange(L_BOUND, H_BOUND, 1.0, dtype=float)  # {93, 94, ..., 106}, m = 14
M_STATES = len(GRID)
X0_IDX = int(np.where(GRID == X0)[0][0])

ALPHA = 0.0125  # CARA risk aversion (alpha * x0 = 1.25)
GAMMA = 0.95    # Weekly discount factor

# ---------------------------------------------------------------------------
# 3. Finite Portfolio Menu D (Dollar Allocations Across S1..S10)
# ---------------------------------------------------------------------------
PORTFOLIOS = np.array(
    [
        [28, 24, 20,  0,  0,  0,  0,  0,  0,  0],  # P1: EntDef (b=72)
        [ 9,  9,  9,  9,  9,  9,  9,  9,  9,  9],  # P2: EW10 (b=90)
        [ 0,  0,  0, 20, 24, 24, 24,  0,  0,  0],  # P3: HDDCore (b=92)
        [ 0,  0,  0,  0,  0, 20, 26, 26, 24,  0],  # P4: AI_HBM (b=96)
        [ 0,  0,  0,  0,  0,  0,  0, 20, 50, 30],  # P5: PureMem (b=100)
    ],
    dtype=float,
)
PORTFOLIO_LABELS = ["P1", "P2", "P3", "P4", "P5"]
PORTFOLIO_NAMES = [
    "P1 (EntDef, b=72)",
    "P2 (EW10, b=90)",
    "P3 (HDDCore, b=92)",
    "P4 (AI_HBM, b=96)",
    "P5 (PureMem, b=100)",
]
N_ACTIONS = len(PORTFOLIOS)
BUDGETS = PORTFOLIOS.sum(axis=1)

# Shared figure styling palette
NAVY = "#174778"
TEAL = "#1B9E77"
ORANGE = "#D95F02"


def verify_model_constraints() -> Dict[str, object]:
    """Assert all mathematical constraints specified in the assignment brief."""
    d = len(TICKERS)
    assert d >= 10, "Must have at least 10 stocks."
    assert len(R_PLUS) == d and len(R_MINUS) == d and len(P_UP) == d
    assert np.all(R_PLUS > 0.0), "r_i^+ must be strictly positive."
    assert np.all((R_MINUS > -1.0) & (R_MINUS < 0.0)), "r_i^- must lie in (-1, 0)."
    assert np.all((P_UP > 0.0) & (P_UP < 1.0)), "p_i must lie in (0, 1)."
    assert len(set(P_UP.tolist())) == d, "p_i must be pairwise distinct."

    assert 0.0 < L_BOUND < X0 < H_BOUND
    assert np.all(np.diff(GRID) > 0) and GRID[0] == L_BOUND and GRID[-1] < H_BOUND
    assert X0 in GRID

    assert np.all(PORTFOLIOS >= 0.0) and np.all(BUDGETS > 0.0)
    assert BUDGETS.min() <= L_BOUND, "Require min_{a in D} b(a) <= L."

    mean_z = P_UP * R_PLUS + (1.0 - P_UP) * R_MINUS
    var_z = P_UP * (1.0 - P_UP) * (R_PLUS - R_MINUS) ** 2
    port_mean = PORTFOLIOS @ mean_z
    port_var = (PORTFOLIOS ** 2) @ var_z
    port_sd = np.sqrt(port_var)
    max_up = PORTFOLIOS @ R_PLUS
    max_dn = PORTFOLIOS @ R_MINUS

    # Nontrivial menu at x0: all 5 feasible with strictly increasing mean and variance
    assert np.all(BUDGETS <= X0)
    assert np.all(np.diff(port_mean) > 0.0) and np.all(np.diff(port_var) > 0.0)

    # Single-step reachability of High from x0 under P5
    p5_nz = PORTFOLIOS[4] > 0.0
    p5_all_up_prob = float(np.prod(P_UP[p5_nz]))
    p5_y1_all_up = float(X0 + max_up[4])
    assert p5_all_up_prob > 0.0 and p5_y1_all_up >= H_BOUND

    return {
        "stock_mean": mean_z,
        "stock_sd": np.sqrt(var_z),
        "port_mean": port_mean,
        "port_var": port_var,
        "port_sd": port_sd,
        "max_up": max_up,
        "max_dn": max_dn,
        "p5_all_up_prob": p5_all_up_prob,
        "p5_y1_all_up": p5_y1_all_up,
    }


def build_exact_mdp() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all 2^10 joint return outcomes to build exact MDP kernels."""
    d = len(TICKERS)
    bits = (np.arange(1 << d, dtype=np.uint16)[:, None] >> np.arange(d, dtype=np.uint16)) & 1
    z_all = np.where(bits == 1, R_PLUS, R_MINUS)  # (1024, 10)
    prob_all = np.prod(np.where(bits == 1, P_UP, 1.0 - P_UP), axis=1)
    assert np.isclose(prob_all.sum(), 1.0, atol=1e-14)

    port_dy = z_all @ PORTFOLIOS.T  # (1024, nA)

    feasible = np.zeros((M_STATES, N_ACTIONS), dtype=bool)
    p_trans = np.zeros((M_STATES, N_ACTIONS, M_STATES), dtype=float)
    r_exp = np.zeros((M_STATES, N_ACTIONS), dtype=float)
    p_low = np.zeros((M_STATES, N_ACTIONS), dtype=float)
    p_high = np.zeros((M_STATES, N_ACTIONS), dtype=float)

    for s, x in enumerate(GRID):
        for a in range(N_ACTIONS):
            if BUDGETS[a] > x:
                continue
            feasible[s, a] = True
            y = x + port_dy[:, a]
            # Reward and exit use pre-projection wealth Y_{t+1}
            r_exp[s, a] = float(np.dot(prob_all, 1.0 - np.exp(-ALPHA * y)))

            low_mask = y < L_BOUND
            high_mask = y >= H_BOUND
            cont_mask = (~low_mask) & (~high_mask)

            p_low[s, a] = float(prob_all[low_mask].sum())
            p_high[s, a] = float(prob_all[high_mask].sum())

            # Downward projection onto GRID: max{g in G : g <= y}
            next_s = np.searchsorted(GRID, y[cont_mask], side="right") - 1
            np.add.at(p_trans[s, a], next_s, prob_all[cont_mask])

            total_mass = p_trans[s, a].sum() + p_low[s, a] + p_high[s, a]
            assert np.isclose(total_mass, 1.0, atol=1e-13)

    return feasible, p_trans, r_exp, p_low, p_high


def get_feasible_actions(feasible: np.ndarray) -> List[List[int]]:
    """Return feasible action index lists for each wealth grid state."""
    return [np.where(feasible[s])[0].tolist() for s in range(M_STATES)]


def det_to_probs(pi_det: np.ndarray) -> np.ndarray:
    """Convert deterministic action indices to a one-hot policy matrix."""
    probs = np.zeros((M_STATES, N_ACTIONS), dtype=float)
    probs[np.arange(M_STATES), pi_det] = 1.0
    return probs


def eps_to_probs(g_det: np.ndarray, eps: float, feas_actions: List[List[int]]) -> np.ndarray:
    """Construct an on-policy eps-greedy policy probability matrix."""
    probs = np.zeros((M_STATES, N_ACTIONS), dtype=float)
    for s in range(M_STATES):
        acts = feas_actions[s]
        base = eps / len(acts)
        for a in acts:
            probs[s, a] = base
        probs[s, g_det[s]] += 1.0 - eps
    return probs


def evaluate_policy_exact(
    pi_probs: np.ndarray,
    p_trans: np.ndarray,
    r_exp: np.ndarray,
    p_low: np.ndarray,
    p_high: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve linear systems under the known market law for any Markov policy."""
    p_pi = np.einsum("sa,sat->st", pi_probs, p_trans)
    r_pi = np.einsum("sa,sa->s", pi_probs, r_exp)
    pl_pi = np.einsum("sa,sa->s", pi_probs, p_low)
    ph_pi = np.einsum("sa,sa->s", pi_probs, p_high)

    eye = np.eye(M_STATES)
    a_v = eye - GAMMA * p_pi
    v_pi = np.linalg.solve(a_v, r_pi)
    residual = float(np.max(np.abs(a_v @ v_pi - r_pi)))

    a_t = eye - p_pi
    tau_pi = np.linalg.solve(a_t, np.ones(M_STATES))
    prob_low_exit = np.linalg.solve(a_t, pl_pi)
    prob_high_exit = np.linalg.solve(a_t, ph_pi)
    return v_pi, tau_pi, prob_low_exit, prob_high_exit, residual


def _build_fast_step_spec():
    """Precompute non-zero stock allocations per portfolio for simulation."""
    specs = []
    for a in range(N_ACTIONS):
        nz = np.where(PORTFOLIOS[a] > 0.0)[0]
        specs.append((nz, PORTFOLIOS[a, nz], P_UP[nz], R_PLUS[nz], R_MINUS[nz]))
    return specs


_STEP_SPECS = _build_fast_step_spec()


def simulate_step(s: int, a: int, rng: np.random.Generator) -> Tuple[int, float, bool]:
    """Simulate one weekly transition from grid index s under portfolio index a.

    Returns (next_state_idx_or_-1, pre_projection_reward, exited_low).
    """
    x = GRID[s]
    _, weights, p_nz, rp_nz, rm_nz = _STEP_SPECS[a]
    u = rng.random(len(weights))
    z = np.where(u < p_nz, rp_nz, rm_nz)
    y = float(x + np.dot(weights, z))
    reward = 1.0 - math.exp(-ALPHA * y)
    if y < L_BOUND:
        return -1, reward, True
    if y >= H_BOUND:
        return -1, reward, False
    next_s = int(math.floor(y - L_BOUND))
    return next_s, reward, False


def configure_matplotlib() -> None:
    """Apply consistent publication-style Matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
        }
    )
