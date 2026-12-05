"""Task 2: Policy Iteration under the exact binomial market law.

Reproduces Figure 2 (policy_iteration.pdf), Table 1 (portfolio evolution at
selected wealth levels), and verifies numerical agreement with Task 1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from mdp_market import (
    GAMMA,
    GRID,
    M_STATES,
    N_ACTIONS,
    NAVY,
    PORTFOLIO_LABELS,
    X0,
    X0_IDX,
    build_exact_mdp,
    configure_matplotlib,
    det_to_probs,
    evaluate_policy_exact,
    get_feasible_actions,
    verify_model_constraints,
)
from task1_value_iteration import VI_TOL, run_value_iteration

PI_TIE_TOL = 1e-13
TABLE1_WEALTHS = [93, 97, 100, 106]


def run_policy_iteration(
    p_trans: np.ndarray,
    r_exp: np.ndarray,
    p_low: np.ndarray,
    p_high: np.ndarray,
    feas_actions: List[List[int]],
    tie_tol: float = PI_TIE_TOL,
) -> Dict[str, object]:
    """Run exact policy iteration starting from the maximum-budget feasible policy."""
    # Initial feasible deterministic policy: highest-budget feasible portfolio at each state
    pi = np.array([feas_actions[s][-1] for s in range(M_STATES)], dtype=int)

    v_x0_rounds: List[float] = []
    tau_x0_rounds: List[float] = []
    pl_x0_rounds: List[float] = []
    ph_x0_rounds: List[float] = []
    pi_rounds: List[List[int]] = []
    max_residual = 0.0

    while True:
        v_pi, tau_pi, pl_ex, ph_ex, res = evaluate_policy_exact(
            det_to_probs(pi), p_trans, r_exp, p_low, p_high
        )
        max_residual = max(max_residual, res)
        v_x0_rounds.append(float(v_pi[X0_IDX]))
        tau_x0_rounds.append(float(tau_pi[X0_IDX]))
        pl_x0_rounds.append(float(pl_ex[X0_IDX]))
        ph_x0_rounds.append(float(ph_ex[X0_IDX]))
        pi_rounds.append(pi.tolist())

        new_pi = pi.copy()
        future_v = p_trans @ v_pi
        for s in range(M_STATES):
            q_s = np.full(N_ACTIONS, -np.inf, dtype=float)
            for a in feas_actions[s]:
                q_s[a] = r_exp[s, a] + GAMMA * future_v[s, a]
            best_val = float(q_s.max())
            # Keep the incumbent portfolio in a tie
            if q_s[pi[s]] < best_val - tie_tol:
                new_pi[s] = int(np.argmax(q_s))

        if np.array_equal(new_pi, pi):
            v_star = v_pi
            pi_star = pi
            tau_star = tau_pi
            pl_star = pl_ex
            ph_star = ph_ex
            break
        pi = new_pi

    # Compute minimum optimality Q*-margin across all states
    future_v_star = p_trans @ v_star
    min_margin = float("inf")
    for s in range(M_STATES):
        q_vals = sorted(
            [float(r_exp[s, a] + GAMMA * future_v_star[s, a]) for a in feas_actions[s]],
            reverse=True,
        )
        min_margin = min(min_margin, q_vals[0] - q_vals[1])

    return {
        "n_rounds": len(v_x0_rounds) - 1,
        "v_x0_rounds": v_x0_rounds,
        "tau_x0_rounds": tau_x0_rounds,
        "pl_x0_rounds": pl_x0_rounds,
        "ph_x0_rounds": ph_x0_rounds,
        "pi_rounds": pi_rounds,
        "v_star": v_star,
        "pi_star": pi_star,
        "tau_star": tau_star,
        "pl_star": pl_star,
        "ph_star": ph_star,
        "max_eval_residual": max_residual,
        "min_q_margin": min_margin,
    }


def plot_policy_iteration(pi_res: Dict[str, object], out_path: Path) -> None:
    """Generate Figure 2: v_{pi_j}(x0) versus policy iteration round j."""
    configure_matplotlib()
    vals = np.asarray(pi_res["v_x0_rounds"], dtype=float)
    rounds = np.arange(len(vals))
    v_star_x0 = float(vals[-1])

    fig, ax = plt.subplots(figsize=(6.2, 2.2), dpi=300)
    ax.plot(
        rounds,
        vals,
        color=NAVY,
        marker="o",
        markersize=5.5,
        linewidth=1.8,
        label=r"$v_{\pi_j}(x_0)$",
    )
    ax.axhline(
        v_star_x0,
        color="#666666",
        linestyle="--",
        linewidth=1.0,
        label=rf"$v^*(x_0) = {v_star_x0:.4f}$",
    )

    offsets = [(10, -6), (8, -13), (-10, 7), (-36, -15)]
    for j, val in enumerate(vals):
        dx, dy = offsets[j] if j < len(offsets) else (0, 6)
        ax.annotate(
            f"{val:.4f}",
            xy=(j, val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            color="#222222",
        )

    ax.set_xticks(rounds)
    ax.set_xlabel(r"Policy iteration round $j$")
    ax.set_ylabel(r"Value $v_{\pi_j}(x_0)$")
    ax.set_xlim(-0.2, len(rounds) - 0.75)
    ax.set_ylim(min(vals) - 0.9, v_star_x0 + 1.25)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    verify_model_constraints()
    feasible, p_trans, r_exp, p_low, p_high = build_exact_mdp()
    feas_actions = get_feasible_actions(feasible)

    pi_res = run_policy_iteration(p_trans, r_exp, p_low, p_high, feas_actions)
    vi_res = run_value_iteration(feasible, p_trans, r_exp, tol=VI_TOL)

    v_star = pi_res["v_star"]
    pi_star = pi_res["pi_star"]
    max_vi_pi_diff = float(np.max(np.abs(v_star - vi_res["v_vi"])))
    tie_diff_states = [int(GRID[s]) for s in range(M_STATES) if pi_star[s] != vi_res["pi_vi"][s]]

    fig_path = out_dir / "policy_iteration.pdf"
    plot_policy_iteration(pi_res, fig_path)

    print("=== Task 2: Policy Iteration ===")
    print(f"Converged in rounds        : {pi_res['n_rounds']} (j = 0..{pi_res['n_rounds']})")
    print(f"Max linear-solve residual  : {pi_res['max_eval_residual']:.2e}")
    print(f"Tie retention tolerance    : {PI_TIE_TOL:.1e}")
    print(f"Benchmark v*(x0={int(X0)})       : {v_star[X0_IDX]:.6f}")
    print(f"Max |v_PI - v_VI| on G     : {max_vi_pi_diff:.2e}  (VI eta={VI_TOL:.1e})")
    print(f"Differing actions (ties)   : {tie_diff_states}")
    print(f"Minimum Q*-margin on G     : {pi_res['min_q_margin']:.4f}")

    print("\nRound-by-round values at x0:")
    for j, (v_val, tau_val) in enumerate(zip(pi_res["v_x0_rounds"], pi_res["tau_x0_rounds"])):
        print(f"  Round {j}: v(x0)={v_val:.6f}, E[tau]={tau_val:.2f} weeks")

    print("\nTable 1: Portfolio choices at selected wealth levels")
    print(f"  {'Wealth':>8s} | {'Initial':>7s} | {'Round 1':>7s} | {'Final':>7s}")
    print("  " + "-" * 38)
    for w in TABLE1_WEALTHS:
        s_idx = int(np.where(GRID == float(w))[0][0])
        p0 = PORTFOLIO_LABELS[pi_res["pi_rounds"][0][s_idx]]
        p1 = PORTFOLIO_LABELS[pi_res["pi_rounds"][1][s_idx]]
        pf = PORTFOLIO_LABELS[pi_res["pi_rounds"][-1][s_idx]]
        print(f"  {w:8d} | {p0:>7s} | {p1:>7s} | {pf:>7s}")

    print(f"\nSaved Figure 2 to: {fig_path}")


if __name__ == "__main__":
    main()
