# MH6832 Assignment 1: Portfolio Optimization in a Binomial Market

**Author:** Yang Yeqin (Matriculation Number: `G2603662D`)  
**Course:** MH6832 Reinforcement Learning for Finance (Nanyang Technological University, Trimester 1 2026)

This repository implements and compares three reinforcement learning / dynamic programming methods for maximizing expected discounted cumulative CARA utility over a random horizon in a stylized $d = 10$ US memory and data storage binomial market (`NTAP`, `NTNX`, `PSTG`, `SIMO`, `STX`, `WDC`, `LRCX`, `RMBS`, `MU`, `SNDK`), on the whole-dollar wealth grid $\mathcal{G} = \{93, 94, \dots, 106\}$ ($L = 93$, $x_0 = 100$, $H = 107$) with $\alpha = 0.0125$, $\gamma = 0.95$, and five dollar-denominated portfolios ($P_1$–$P_5$, 60 feasible state–action pairs).

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `README.md` | Task overview, environment setup, exact commands, and expected outputs for reproducibility. |
| `requirements.txt` | Python package dependencies (`numpy`, `matplotlib`). |
| `mdp_market.py` | Shared market, wealth grid, portfolio menu, constraint assertions, exact $2^{10}=1024$ MDP transition/reward builder, exact linear-system policy evaluator, and weekly return simulator used identically across Tasks 1–3. |
| `task1_value_iteration.py` | **Task 1 — Value Iteration:** runs synchronous Bellman optimality sweeps from $v_0 = 0$ under the exact known law until $\max_{x \in \mathcal{G}} |v_{k+1}(x) - v_k(x)| \le \eta = 10^{-9}$, prints the converged value and greedy portfolio at $x_0 = 100$, and generates **Figure 1** (`value_iteration.pdf`). |
| `task2_policy_iteration.py` | **Task 2 — Policy Iteration:** alternates exact linear-system policy evaluation $(I - \gamma P_{\pi_j}) v_{\pi_j} = r_{\pi_j}$ and greedy policy improvement (retaining the incumbent portfolio under ties within $10^{-13}$) from the maximum-budget feasible initial policy, prints **Table 1** and numerical agreement with Task 1, and generates **Figure 2** (`policy_iteration.pdf`). |
| `task3_monte_carlo.py` | **Task 3 — First-Visit Monte Carlo Control:** trains three independent policies over $80{,}000$ episodes from $\hat{q}_0 = 0$ with fixed lowest-index tie-breaking — Exploring Starts (uniform over all 60 feasible pairs, seed `2026`) and on-policy $\varepsilon$-greedy ($\varepsilon = 0.05$, seed `2027`; $\varepsilon = 0.20$, seed `2028`) — evaluates each frozen checkpoint under the exact known law to generate **Figure 3** (`exploration_sensitivity.pdf`), and tests the final Exploring Starts and $\varepsilon = 0.20$ policies on $N = 10{,}000$ fresh episodes (seeds `3001`, `3002`) to reproduce **Table 2**. |

---

## Dependencies and Setup

- **Python:** 3.9 or newer (tested with Python 3.12 / Anaconda)
- **Packages:** `numpy>=1.24.0`, `matplotlib>=3.7.0`

Clone the repository and install dependencies in a clean virtual environment (or conda environment):

```bash
git clone https://github.com/YeqinYang-Victor/MH6832-Assignment1.git
cd MH6832-Assignment1
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Reproducing Each Task Independently

Each task script is self-contained and can be executed in **any order** from the repository root. All random seeds are fixed via `numpy.random.default_rng`, so outputs match the PDF report exactly.

### Task 1: Value Iteration (Figure 1)

```bash
python task1_value_iteration.py
```

- **Runtime:** `< 1 second`
- **Generated figure:** `value_iteration.pdf` (Figure 1)
- **Expected verified results:**
  - Stopping tolerance: $\eta = 10^{-9}$
  - Converged sweeps: `K = 201` (final max-norm change `9.655e-10`)
  - Final value at $x_0 = 100$: `8.179328`
  - Selected greedy portfolio at $x_0 = 100$: `P1 (EntDef, b=72)`

### Task 2: Policy Iteration (Figure 2 and Table 1)

```bash
python task2_policy_iteration.py
```

- **Runtime:** `< 1 second`
- **Generated figure:** `policy_iteration.pdf` (Figure 2)
- **Expected verified results:**
  - Converged in `3` rounds (`j = 0..3`): `v(100) = 2.114418 -> 8.037482 -> 8.151673 -> 8.179328`
  - Agreement with Task 1: `max |v_PI - v_VI| = 8.90e-09`, `0` tie discrepancies (`min Q*-margin = 0.0293`)
  - **Table 1** (selected wealth levels):
    - `x = 93`: `P3 -> P2 -> P3`
    - `x = 97`: `P4 -> P1 -> P2`
    - `x = 100`: `P5 -> P1 -> P1`
    - `x = 106`: `P5 -> P1 -> P5`

### Task 3: First-Visit Monte Carlo Control (Figure 3 and Table 2)

```bash
python task3_monte_carlo.py
```

- **Runtime:** `~10 seconds`
- **Generated figure:** `exploration_sensitivity.pdf` (Figure 3)
- **Expected verified results:**
  - **Figure 3** optimality gaps $v^*(x_0) - v_{\pi_n}(x_0)$ (first checkpoint $n = 500$ $\to$ final checkpoint $n = 80{,}000$, with greedy $g_n(x_0)$):
    - Exploring starts (seed `2026`): `1.5234 (P2)` $\to$ `0.0277 (P1)` (matches $\pi^*$ on `13/14` states)
    - $\varepsilon$-greedy, $\varepsilon = 0.05$ (seed `2027`): `2.0765 (P2)` $\to$ `0.4890 (P1)` (exact asymptotic floor `0.4523`)
    - $\varepsilon$-greedy, $\varepsilon = 0.20$ (seed `2028`): `1.9517 (P1)` $\to$ `1.5698 (P1)` (exact asymptotic floor `1.5550`)
  - **Table 2** ($N = 10{,}000$ fresh episodes from $x_0 = 100$):
    - Greedy after exploring starts (seed `3001`): `Y_tau < L: 0.2246`, `Y_tau >= H: 0.7754`, `Mean tau: 22.08 weeks`
    - $\varepsilon$-greedy, $\varepsilon = 0.20$ (seed `3002`): `Y_tau < L: 0.2590`, `Y_tau >= H: 0.7410`, `Mean tau: 15.40 weeks`
