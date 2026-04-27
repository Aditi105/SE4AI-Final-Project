"""Pareto-front utilities and multi-metric quality indicators.

Three complementary indicators are computed for every optimizer run:

  HV%   – Normalized hypervolume (higher is better).
           Measures the volume of objective space dominated by the
           non-dominated front A, divided by the volume dominated by
           the full-dataset Pareto front P*.

  IGD   – Inverted Generational Distance (lower is better).
           Mean distance from each point in P* to the nearest point in A.
           Captures how well A *covers* P*; penalises gaps in coverage.

  D2H   – Distance to Heaven (lower is better).
           Mean Euclidean distance from each non-dominated solution in A
           to the ideal point (origin in normalised minimisation space).
           Captures how far the returned solutions are from perfect.

Using all three addresses the known limitation of HV as a standalone
metric: HV can favour a large, spread-out approximation set over a
compact, near-perfect one, whereas IGD and D2H are sensitive to
proximity and coverage respectively.
"""
from __future__ import annotations

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD


def non_dominated(Y: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated rows (minimization)."""
    n = Y.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        diff = Y - Y[i]
        dominated_by = np.all(diff <= 0, axis=1) & np.any(diff < 0, axis=1)
        dominated_by[i] = False
        if dominated_by.any():
            keep[i] = False
    return keep


def pareto_front(Y: np.ndarray) -> np.ndarray:
    return Y[non_dominated(Y)]


def _normalize(Y: np.ndarray, Y_min: np.ndarray, Y_max: np.ndarray) -> np.ndarray:
    rng = np.where(Y_max - Y_min == 0, 1.0, Y_max - Y_min)
    return (Y - Y_min) / rng


def normalized_hv(selected_Y: np.ndarray, dataset_Y_min: np.ndarray,
                  dataset_Y_max: np.ndarray, full_pf: np.ndarray) -> float:
    """Hypervolume of the optimizer's non-dominated set, normalised to [0, 1].

    Reference point = all-ones nadir in [0,1]^m space.
    Returns 1.0 when A exactly spans the full Pareto front.
    """
    ref = np.ones(selected_Y.shape[1])
    hv = HV(ref_point=ref)

    sel_norm = _normalize(selected_Y, dataset_Y_min, dataset_Y_max)
    sel_nd   = sel_norm[non_dominated(sel_norm)]
    hv_sel   = float(hv(sel_nd)) if len(sel_nd) else 0.0

    full_norm = _normalize(full_pf, dataset_Y_min, dataset_Y_max)
    hv_full   = float(hv(full_norm))
    return (hv_sel / hv_full) if hv_full > 0 else 0.0


def normalized_igd(selected_Y: np.ndarray, dataset_Y_min: np.ndarray,
                   dataset_Y_max: np.ndarray, full_pf: np.ndarray) -> float:
    """Inverted Generational Distance of A vs the full Pareto front P*.

    IGD = (1/|P*|) * sum_{p in P*} min_{a in A} ||p - a||_2

    Lower is better (0 = perfect recovery of P*).
    Normalised by dividing by the diameter of [0,1]^m so values lie in
    [0, 1] and are comparable across datasets with different m.
    """
    sel_norm  = _normalize(selected_Y, dataset_Y_min, dataset_Y_max)
    pf_norm   = _normalize(full_pf,    dataset_Y_min, dataset_Y_max)

    sel_nd = sel_norm[non_dominated(sel_norm)]
    if len(sel_nd) == 0:
        # Worst case: all P* points are at distance sqrt(m) from the empty set.
        return 1.0

    indicator = IGD(pf_norm)
    raw_igd   = float(indicator(sel_nd))
    # Divide by sqrt(m) so the score is in [0, 1].
    diameter  = float(np.sqrt(selected_Y.shape[1]))
    return min(raw_igd / diameter, 1.0)


def d2h(selected_Y: np.ndarray, dataset_Y_min: np.ndarray,
        dataset_Y_max: np.ndarray) -> float:
    """Distance to Heaven (D2H) of the non-dominated set.

    D2H = mean Euclidean distance from each non-dominated solution (in
    normalised minimisation space) to the ideal point (origin = [0,...,0]).

    Lower is better (0 = all solutions are at the ideal point).
    Normalised by sqrt(m) so values lie in [0, 1].
    """
    sel_norm = _normalize(selected_Y, dataset_Y_min, dataset_Y_max)
    sel_nd   = sel_norm[non_dominated(sel_norm)]
    if len(sel_nd) == 0:
        return 1.0

    distances = np.sqrt(np.sum(sel_nd ** 2, axis=1))
    diameter  = float(np.sqrt(selected_Y.shape[1]))
    return float(distances.mean() / diameter)
