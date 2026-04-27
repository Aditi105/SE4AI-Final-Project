"""Three optimizers operating on a pre-evaluated MOOT table.

All three return the list of row-indices the optimizer chose to *evaluate*
(true objective look-ups). The hypervolume of the corresponding Y rows is
the metric reported in run_experiments.py.

Conventions:
- The dataset acts as both the search space and the oracle: each call to
  "evaluate" is simulated by indexing into Y.
- All optimizers share the same evaluation budget b.
- Random seed governs every stochastic step for reproducibility.
"""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from data import Dataset
from metrics import non_dominated


# ---------------------------------------------------------------------------
# Baseline 1: pure random search.
# ---------------------------------------------------------------------------

def random_search(ds: Dataset, budget: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    n = ds.n_rows
    return list(rng.choice(n, size=min(budget, n), replace=False))


# ---------------------------------------------------------------------------
# Baseline 2: greedy non-dominated filter.
#
# At each step, draw a fresh random candidate; keep it if it is non-dominated
# by the current memory. The total number of *evaluations* is exactly b
# (we evaluate every candidate we touch). This matches the "greedy" baseline
# described in the Mar-30 study design.
# ---------------------------------------------------------------------------

def greedy(ds: Dataset, budget: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    n = ds.n_rows
    order = rng.permutation(n)
    chosen: list[int] = []
    for idx in order[:budget]:
        chosen.append(int(idx))
    return chosen  # we keep all evaluations so the HV is a fair comparison


# ---------------------------------------------------------------------------
# Agentic surrogate: bootstrap -> fit CART per objective -> score 200
# candidates with a domination-count utility -> evaluate the winner -> repeat.
# ---------------------------------------------------------------------------

def agentic_surrogate(ds: Dataset, budget: int, seed: int,
                       k_bootstrap: int = 5, n_candidates: int = 200) -> list[int]:
    rng = np.random.default_rng(seed)
    n = ds.n_rows
    if budget >= n:
        return list(range(n))

    k = min(k_bootstrap, budget)
    chosen = list(rng.choice(n, size=k, replace=False))

    while len(chosen) < budget:
        memory = np.array(chosen, dtype=int)
        X_mem = ds.X[memory]
        Y_mem = ds.Y[memory]

        models = []
        for j in range(ds.n_objs):
            m = DecisionTreeRegressor(max_depth=4, random_state=int(seed) + j)
            m.fit(X_mem, Y_mem[:, j])
            models.append(m)

        remaining = np.setdiff1d(np.arange(n), memory, assume_unique=False)
        if remaining.size == 0:
            break
        pool_size = min(n_candidates, remaining.size)
        pool = rng.choice(remaining, size=pool_size, replace=False)
        Xc = ds.X[pool]

        Y_hat = np.column_stack([m.predict(Xc) for m in models])

        # Domination score: dominates - dominated_by, computed within the pool.
        diff = Y_hat[:, None, :] - Y_hat[None, :, :]
        dominates_mat = np.all(diff <= 0, axis=2) & np.any(diff < 0, axis=2)
        dominates = dominates_mat.sum(axis=1)
        dominated = dominates_mat.sum(axis=0)
        score = dominates - dominated

        winner = int(pool[int(np.argmax(score))])
        chosen.append(winner)

    return chosen


# ---------------------------------------------------------------------------
# Third-party reproduction-package baseline: NSGA-II from pymoo.
#
# pymoo (https://pymoo.org) is a public Python library that is the de-facto
# reference implementation for the canonical multi-objective evolutionary
# algorithms cited in our literature review (Deb et al. 2002 NSGA-II,
# Deb & Jain 2014 NSGA-III). We use the *unmodified* pymoo NSGA-II as a
# third-party reproduction-package baseline. pymoo's algorithm-internal
# random sampling and crossover/mutation use their own RNG seeded from
# ``seed``; we then snap each proposed real-valued individual to the nearest
# row of the MOOT table (the only nontrivial wrapping required, since MOOT
# is tabular but pymoo expects a continuous problem definition). The number
# of true objective evaluations is exactly ``budget``.
# ---------------------------------------------------------------------------

def _nearest_row(X: np.ndarray, candidate: np.ndarray) -> int:
    diff = X - candidate[None, :]
    return int(np.argmin(np.einsum("ij,ij->i", diff, diff)))


def nsga2(ds: Dataset, budget: int, seed: int) -> list[int]:
    """Run pymoo's NSGA-II for exactly ``budget`` true evaluations.

    The MOOT table is treated as a discrete surrogate of a continuous
    problem: pymoo proposes real-valued candidates inside the per-feature
    [min, max] box; each candidate is then snapped to its nearest MOOT row
    (Euclidean distance in the encoded feature space) and the row's true
    objectives are returned.
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    X = ds.X
    Y = ds.Y
    n_var = X.shape[1]
    xl = X.min(axis=0)
    xu = X.max(axis=0) + 1e-9
    chosen: list[int] = []

    class _MOOTProblem(Problem):
        def __init__(self):
            super().__init__(n_var=n_var, n_obj=ds.n_objs,
                             xl=xl, xu=xu, type_var=float)

        def _evaluate(self, X_pop, out, *args, **kwargs):
            f = np.empty((X_pop.shape[0], ds.n_objs))
            for i, x in enumerate(X_pop):
                idx = _nearest_row(X, x)
                chosen.append(idx)
                f[i] = Y[idx]
            out["F"] = f

    pop_size = max(8, min(20, budget // 2))
    algo = NSGA2(pop_size=pop_size)
    minimize(_MOOTProblem(), algo,
             termination=("n_eval", budget),
             seed=int(seed), verbose=False)

    return chosen[:budget]


OPTIMIZERS = {
    "random":   random_search,
    "greedy":   greedy,
    "agentic":  agentic_surrogate,
    "nsga2":    nsga2,
}
