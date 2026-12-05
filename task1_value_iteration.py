"""Task 1: Value Iteration under the exact binomial market law.

Reproduces Figure 1 (value_iteration.pdf) and reports the converged value
function v_K(x0) and greedy portfolio at x0 = 100.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

from mdp_market import (
    GAMMA,
    GRID,
    M_STATES,
    N_ACTIONS,
    NAVY,
    ORANGE,
    PORTFOLIO_LABELS,
    PORTFOLIO_NAMES,
    X0,
    X0_IDX,
    build_exact_mdp,
    configure_matplotlib,
    verify_model_constraints,
)

VI_TOL = 1e-9


def run_value_iteration(
    feasible: np.ndarray,
    p_trans: np.ndarray,
    r_exp: np.ndarray,
    tol: float = VI_TOL,
) -> Dict[str, object]:
    """Run synchronous value iteration from v_0 = 0 until max-norm <= tol."""
    v = np.zeros(M_STATES, dtype=float)
    v_x0_history = [float(v[X0_IDX])]
    diffs = []

    k = 0
    while True:
        k += 1
        q_mat = np.full((M_STATES, N_ACTIONS), -np.inf, dtype=float)
        future_v = p_trans @ v  # terminal values remain fixed at 0
        q_mat[feasible] = r_exp[feasible] + GAMMA * future_v[feasible]

        v_new = q_mat.max(axis=1)
        diff = float(np.max(np.abs(v_new - v)))
        v = v_new
        v_x0_history.append(float(v[X0_IDX]))
        diffs.append(diff)
        if diff <= tol:
            break

    # Greedy policy extraction with lowest-index tie-breaking
    q_final = np.full((M_STATES, N_ACTIONS), -np.inf, dtype=float)
    q_final[feasible] = r_exp[feasible] + GAMMA * (p_trans @ v)[feasible]
    pi_vi = np.argmax(q_final, axis=1)

    return {
        "sweeps": k,
        "v_vi": v,
        "pi_vi": pi_vi,
        "v_x0_history": v_x0_history,
        "final_diff": diffs[-1],
    }


def plot_value_iteration(vi_res: Dict[str, object], out_path: Path) -> None:
    """Generate Figure 1: v_k(x0) versus sweep number k."""
    configure_matplotlib()
    v_hist = np.asarray(vi_res["v_x0_history"], dtype=float)
    sweeps = np.arange(len(v_hist))
    k_conv = int(vi_res["sweeps"])
    v_final = float(v_hist[-1])

    fig, ax = plt.subplots(figsize=(6.2, 2.2), dpi=300)
    ax.plot(sweeps, v_hist, color=NAVY, linewidth=1.8, label=r"$v_k(x_0)$")
    ax.axhline(
        v_final,
        color="#666666",
        linestyle="--",
        linewidth=1.0,
        label=rf"$v^*(x_0) = {v_final:.4f}$",
    )
    ax.scatter([k_conv], [v_final], color=ORANGE, s=26, zorder=4)
    ax.annotate(
        rf"Converged: $k={k_conv}$, $v_K(x_0)={v_final:.4f}$",
        xy=(k_conv, v_final),
        xytext=(k_conv * 0.50, v_final * 0.68),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F7F9FC", ec="#CCCCCC", lw=0.6),
    )
    ax.set_xlabel(r"Sweep number $k$")
    ax.set_ylabel(r"Value $v_k(x_0)$")
    ax.set_xlim(0, k_conv + 6)
    ax.set_ylim(0.0, v_final * 1.12)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    verify_model_constraints()
    feasible, p_trans, r_exp, _, _ = build_exact_mdp()

    vi_res = run_value_iteration(feasible, p_trans, r_exp, tol=VI_TOL)
    fig_path = out_dir / "value_iteration.pdf"
    plot_value_iteration(vi_res, fig_path)

    v_vi = vi_res["v_vi"]
    pi_vi = vi_res["pi_vi"]
    print("=== Task 1: Value Iteration ===")
    print(f"Stopping tolerance eta : {VI_TOL:.1e}")
    print(f"Converged sweeps K     : {vi_res['sweeps']}")
    print(f"Final max-norm change  : {vi_res['final_diff']:.3e}")
    print(f"Final value v_K(x0={int(X0)}): {v_vi[X0_IDX]:.6f}")
    print(f"Greedy portfolio at x0 : {PORTFOLIO_NAMES[int(pi_vi[X0_IDX])]}")
    print("Full greedy policy across wealth grid:")
    for s, x in enumerate(GRID):
        print(f"  x={int(x):3d}: {PORTFOLIO_LABELS[int(pi_vi[s])]}  (v={v_vi[s]:.6f})")
    print(f"Saved Figure 1 to: {fig_path}")


if __name__ == "__main__":
    main()
