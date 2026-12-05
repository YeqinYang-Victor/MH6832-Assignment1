"""Task 3: First-Visit Monte Carlo Control (Exploring Starts & On-Policy eps-Greedy).

Reproduces Figure 3 (exploration_sensitivity.pdf) and Table 2 (exit outcomes
from x0 = 100 over N = 10,000 fresh episodes per final policy).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from mdp_market import (
    GAMMA,
    M_STATES,
    N_ACTIONS,
    NAVY,
    ORANGE,
    PORTFOLIO_LABELS,
    TEAL,
    X0,
    X0_IDX,
    build_exact_mdp,
    configure_matplotlib,
    det_to_probs,
    eps_to_probs,
    evaluate_policy_exact,
    get_feasible_actions,
    simulate_step,
    verify_model_constraints,
)
from task2_policy_iteration import run_policy_iteration

MC_EPISODES = 80_000
CHECKPOINTS = [500, 1000, 2500, 5000, 10000, 20000, 40000, 80000]
EPSILONS = [0.05, 0.20]
SEEDS = {
    "es": 2026,
    "eps_0.05": 2027,
    "eps_0.20": 2028,
    "test_es": 3001,
    "test_eps": 3002,
}
N_TEST_EPISODES = 10_000


def run_first_visit_mc(
    mode: str,
    eps: float,
    seed: int,
    n_episodes: int,
    checkpoints: List[int],
    feas_actions: List[List[int]],
    v_star_x0: float,
    p_trans: np.ndarray,
    r_exp: np.ndarray,
    p_low: np.ndarray,
    p_high: np.ndarray,
) -> Dict[str, object]:
    """Run First-visit Monte Carlo Control (Exploring Starts or on-policy eps-greedy)."""
    rng = np.random.default_rng(seed)
    all_pairs = [(s, a) for s in range(M_STATES) for a in feas_actions[s]]
    n_pairs = len(all_pairs)

    q_hat = np.zeros((M_STATES, N_ACTIONS), dtype=float)
    n_visits = np.zeros((M_STATES, N_ACTIONS), dtype=int)
    # Start greedy policy from Task 2's maximum-feasible initial policy
    g_pi = np.array([feas_actions[s][-1] for s in range(M_STATES)], dtype=int)

    checkpoint_set = set(checkpoints)
    ckpt_records = []

    for ep in range(1, n_episodes + 1):
        traj: List[Tuple[int, int, float]] = []
        if mode == "es":
            pair_idx = int(rng.integers(n_pairs))
            s, a = all_pairs[pair_idx]
            ns, rew, _ = simulate_step(s, a, rng)
            traj.append((s, a, rew))
            s = ns
            while s != -1:
                a = int(g_pi[s])
                ns, rew, _ = simulate_step(s, a, rng)
                traj.append((s, a, rew))
                s = ns
        else:
            s = X0_IDX
            while s != -1:
                acts = feas_actions[s]
                if rng.random() < eps:
                    a = acts[int(rng.integers(len(acts)))]
                else:
                    a = int(g_pi[s])
                ns, rew, _ = simulate_step(s, a, rng)
                traj.append((s, a, rew))
                s = ns

        # First-visit index for each visited (state, action) pair
        first_visit: Dict[Tuple[int, int], int] = {}
        for idx_t, (st, ac, _) in enumerate(traj):
            key = (st, ac)
            if key not in first_visit:
                first_visit[key] = idx_t

        # Backward discounted return and first-visit sample-mean update
        g_ret = 0.0
        visited_states = set()
        for idx_t in range(len(traj) - 1, -1, -1):
            st, ac, rw = traj[idx_t]
            g_ret = rw + GAMMA * g_ret
            if first_visit[(st, ac)] == idx_t:
                n_visits[st, ac] += 1
                q_hat[st, ac] += (g_ret - q_hat[st, ac]) / n_visits[st, ac]
                visited_states.add(st)

        # Improve policy ONLY at visited states using fixed lowest-index tie-breaking
        for st in visited_states:
            acts = feas_actions[st]
            best_a = acts[0]
            best_q = q_hat[st, best_a]
            for a in acts[1:]:
                if q_hat[st, a] > best_q:
                    best_q = q_hat[st, a]
                    best_a = a
            g_pi[st] = best_a

        if ep in checkpoint_set:
            # Evaluate frozen pi_n under the exact known market law
            pi_probs = (
                det_to_probs(g_pi)
                if mode == "es"
                else eps_to_probs(g_pi, eps, feas_actions)
            )
            v_curr, _, _, _, _ = evaluate_policy_exact(
                pi_probs, p_trans, r_exp, p_low, p_high
            )
            gap = float(v_star_x0 - v_curr[X0_IDX])
            ckpt_records.append(
                {
                    "episode": ep,
                    "v_pi_x0": float(v_curr[X0_IDX]),
                    "gap": gap,
                    "g_x0_label": PORTFOLIO_LABELS[int(g_pi[X0_IDX])],
                }
            )

    return {
        "mode": mode,
        "eps": eps,
        "seed": seed,
        "checkpoints": ckpt_records,
        "final_g_pi": g_pi,
    }


def evaluate_fresh_episodes(
    g_pi: np.ndarray,
    eps: float,
    seed: int,
    n_episodes: int,
    feas_actions: List[List[int]],
) -> Dict[str, float]:
    """Simulate N fresh test episodes from x0 under a frozen policy."""
    rng = np.random.default_rng(seed)
    low_count = 0
    high_count = 0
    taus = np.empty(n_episodes, dtype=int)

    for i in range(n_episodes):
        s = X0_IDX
        t = 0
        while True:
            t += 1
            if eps > 0.0 and rng.random() < eps:
                acts = feas_actions[s]
                a = acts[int(rng.integers(len(acts)))]
            else:
                a = int(g_pi[s])
            ns, _, is_low = simulate_step(s, a, rng)
            if ns == -1:
                if is_low:
                    low_count += 1
                else:
                    high_count += 1
                taus[i] = t
                break
            s = ns

    return {
        "n_episodes": n_episodes,
        "low_fraction": low_count / n_episodes,
        "high_fraction": high_count / n_episodes,
        "mean_tau": float(taus.mean()),
        "se_tau": float(taus.std(ddof=1) / math.sqrt(n_episodes)),
    }


def plot_exploration_sensitivity(
    mc_results: Dict[str, Dict[str, object]],
    asymptotic_gaps: Dict[float, float],
    out_path: Path,
) -> None:
    """Generate Figure 3: optimality gap v*(x0) - v_{pi_n}(x0) vs episodes n."""
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(6.2, 2.25), dpi=300)

    styles = [
        ("es", "Exploring starts (greedy)", NAVY, "o", "-"),
        ("eps_0.05", r"$\varepsilon$-greedy ($\varepsilon=0.05$)", TEAL, "s", "-"),
        ("eps_0.20", r"$\varepsilon$-greedy ($\varepsilon=0.20$)", ORANGE, "^", "-"),
    ]
    for key, label, color, marker, ls in styles:
        ckpts = mc_results[key]["checkpoints"]
        xs = [c["episode"] for c in ckpts]
        ys = [c["gap"] for c in ckpts]
        ax.plot(
            xs,
            ys,
            label=label,
            color=color,
            marker=marker,
            markersize=4.5,
            linewidth=1.7,
            linestyle=ls,
        )

    ax.axhline(
        asymptotic_gaps[0.05],
        color=TEAL,
        linestyle=":",
        linewidth=1.0,
        alpha=0.8,
        label=rf"$\varepsilon=0.05$ asymp. floor ({asymptotic_gaps[0.05]:.3f})",
    )
    ax.axhline(
        asymptotic_gaps[0.20],
        color=ORANGE,
        linestyle=":",
        linewidth=1.0,
        alpha=0.8,
        label=rf"$\varepsilon=0.20$ asymp. floor ({asymptotic_gaps[0.20]:.3f})",
    )

    ax.set_xscale("log")
    ax.set_xticks(CHECKPOINTS)
    ax.set_xticklabels(["0.5k", "1k", "2.5k", "5k", "10k", "20k", "40k", "80k"])
    ax.minorticks_off()
    ax.set_xlabel(r"Training episodes $n$ (log scale)")
    ax.set_ylabel(r"Gap $v^*(x_0) - v_{\pi_n}(x_0)$")
    ax.set_ylim(-0.08, 3.05)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        edgecolor="#DDDDDD",
        fontsize=7.2,
    )
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    out_dir = Path(__file__).resolve().parent
    verify_model_constraints()
    feasible, p_trans, r_exp, p_low, p_high = build_exact_mdp()
    feas_actions = get_feasible_actions(feasible)

    # Exact benchmark v* from Policy Iteration (Task 2)
    pi_res = run_policy_iteration(p_trans, r_exp, p_low, p_high, feas_actions)
    v_star_x0 = float(pi_res["v_star"][X0_IDX])
    pi_star = pi_res["pi_star"]

    asymptotic_gaps: Dict[float, float] = {}
    for eps in EPSILONS:
        v_eps, _, _, _, _ = evaluate_policy_exact(
            eps_to_probs(pi_star, eps, feas_actions), p_trans, r_exp, p_low, p_high
        )
        asymptotic_gaps[eps] = float(v_star_x0 - v_eps[X0_IDX])

    mc_results = {
        "es": run_first_visit_mc(
            "es", 0.0, SEEDS["es"], MC_EPISODES, CHECKPOINTS,
            feas_actions, v_star_x0, p_trans, r_exp, p_low, p_high,
        ),
        "eps_0.05": run_first_visit_mc(
            "eps_greedy", 0.05, SEEDS["eps_0.05"], MC_EPISODES, CHECKPOINTS,
            feas_actions, v_star_x0, p_trans, r_exp, p_low, p_high,
        ),
        "eps_0.20": run_first_visit_mc(
            "eps_greedy", 0.20, SEEDS["eps_0.20"], MC_EPISODES, CHECKPOINTS,
            feas_actions, v_star_x0, p_trans, r_exp, p_low, p_high,
        ),
    }

    fig_path = out_dir / "exploration_sensitivity.pdf"
    plot_exploration_sensitivity(mc_results, asymptotic_gaps, fig_path)

    # Table 2: Fresh test episodes from x0 = 100
    final_es_g = mc_results["es"]["final_g_pi"]
    final_e20_g = mc_results["eps_0.20"]["final_g_pi"]
    sim_es = evaluate_fresh_episodes(
        final_es_g, 0.0, SEEDS["test_es"], N_TEST_EPISODES, feas_actions
    )
    sim_e20 = evaluate_fresh_episodes(
        final_e20_g, 0.20, SEEDS["test_eps"], N_TEST_EPISODES, feas_actions
    )
    _, tau_es_ex, pl_es_ex, ph_es_ex, _ = evaluate_policy_exact(
        det_to_probs(final_es_g), p_trans, r_exp, p_low, p_high
    )
    _, tau_e20_ex, pl_e20_ex, ph_e20_ex, _ = evaluate_policy_exact(
        eps_to_probs(final_e20_g, 0.20, feas_actions), p_trans, r_exp, p_low, p_high
    )

    print(f"=== Task 3: First-Visit Monte Carlo Control ({time.time() - t0:.2f}s) ===")
    print(f"Benchmark v*(x0={int(X0)}) : {v_star_x0:.6f}")
    print(f"Training budget      : {MC_EPISODES:,} episodes | Seeds: {SEEDS}")
    print(
        f"Asymptotic floors    : eps=0.05 -> {asymptotic_gaps[0.05]:.4f}, "
        f"eps=0.20 -> {asymptotic_gaps[0.20]:.4f}"
    )

    print("\nCheckpoint optimality gaps v*(x0) - v_{pi_n}(x0) and g_n(x0):")
    for key in ["es", "eps_0.05", "eps_0.20"]:
        ckpts = mc_results[key]["checkpoints"]
        line = ", ".join(f"{c['episode']}: {c['gap']:.4f} ({c['g_x0_label']})" for c in ckpts)
        n_match = int(np.sum(mc_results[key]["final_g_pi"] == pi_star))
        print(f"  {key:8s}: {line}")
        print(f"            first->last g_n(x0): {ckpts[0]['g_x0_label']} -> {ckpts[-1]['g_x0_label']} | matches pi* on {n_match}/{M_STATES} states")

    print(f"\nTable 2: Exit outcomes from x0={int(X0)} (N={N_TEST_EPISODES:,} fresh episodes)")
    print(f"  {'Policy':32s} | {'Y_tau < L':>9s} | {'Y_tau >= H':>10s} | {'Mean tau (wk)':>13s}")
    print("  " + "-" * 74)
    print(
        f"  {'Greedy after exploring starts':32s} | {sim_es['low_fraction']:9.4f} | "
        f"{sim_es['high_fraction']:10.4f} | {sim_es['mean_tau']:13.2f}"
    )
    print(
        f"  {'  (exact frozen-policy values)':32s} | {pl_es_ex[X0_IDX]:9.4f} | "
        f"{ph_es_ex[X0_IDX]:10.4f} | {tau_es_ex[X0_IDX]:13.2f}"
    )
    print(
        f"  {'eps-greedy (eps = 0.20)':32s} | {sim_e20['low_fraction']:9.4f} | "
        f"{sim_e20['high_fraction']:10.4f} | {sim_e20['mean_tau']:13.2f}"
    )
    print(
        f"  {'  (exact frozen-policy values)':32s} | {pl_e20_ex[X0_IDX]:9.4f} | "
        f"{ph_e20_ex[X0_IDX]:10.4f} | {tau_e20_ex[X0_IDX]:13.2f}"
    )
    print(f"\nSaved Figure 3 to: {fig_path}")


if __name__ == "__main__":
    main()
