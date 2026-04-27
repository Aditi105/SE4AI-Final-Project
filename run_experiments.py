"""Run all four MOOT datasets x three optimizers x three budgets x N seeds.

Outputs:
    project/results/raw_results.csv    -- one row per (dataset, opt, b, seed)
    project/results/summary.csv        -- median + IQR per (dataset, opt, b)
"""
from __future__ import annotations

import os
import time
from itertools import product

import numpy as np
import pandas as pd

from data import DATASETS, load
from metrics import non_dominated, normalized_hv, normalized_igd, d2h
from optimizers import OPTIMIZERS

BUDGETS = [20, 50, 100]
SEEDS = list(range(30))
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []

    for name in DATASETS:
        t0 = time.time()
        ds = load(name)
        full_pf = ds.Y[non_dominated(ds.Y)]
        print(f"[{name}] rows={ds.n_rows} objs={ds.n_objs} "
              f"|PF|={full_pf.shape[0]} (loaded in {time.time()-t0:.1f}s)")

        for opt_name, opt_fn in OPTIMIZERS.items():
            for budget, seed in product(BUDGETS, SEEDS):
                idx = opt_fn(ds, budget=budget, seed=seed)
                Y_sel = ds.Y[idx]
                hv  = normalized_hv(Y_sel, ds.Y_min, ds.Y_max, full_pf)
                igd = normalized_igd(Y_sel, ds.Y_min, ds.Y_max, full_pf)
                dh  = d2h(Y_sel, ds.Y_min, ds.Y_max)
                rows.append({
                    "dataset":   name,
                    "optimizer": opt_name,
                    "budget":    budget,
                    "seed":      seed,
                    "hv_norm":   hv,
                    "igd_norm":  igd,
                    "d2h_norm":  dh,
                })
            print(f"   {opt_name:8s} done")

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(RESULTS_DIR, "raw_results.csv"), index=False)

    summary_rows = []
    for metric in ["hv_norm", "igd_norm", "d2h_norm"]:
        g = raw.groupby(["dataset", "optimizer", "budget"])[metric]
        s = g.agg(median="median",
                  q25=lambda s: s.quantile(0.25),
                  q75=lambda s: s.quantile(0.75),
                  mean="mean",
                  std="std").reset_index()
        s["metric"] = metric
        summary_rows.append(s)
    summary = pd.concat(summary_rows, ignore_index=True)
    summary.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)

    print("\nMedian HV% (higher is better):")
    hv_sum = summary[summary["metric"] == "hv_norm"]
    pivot = hv_sum.pivot_table(
        index=["dataset", "budget"], columns="optimizer", values="median"
    )
    print((pivot * 100).round(2).to_string())

    print("\nMedian IGD (lower is better):")
    igd_sum = summary[summary["metric"] == "igd_norm"]
    pivot2 = igd_sum.pivot_table(
        index=["dataset", "budget"], columns="optimizer", values="median"
    )
    print((pivot2 * 100).round(3).to_string())

    print("\nMedian D2H (lower is better):")
    d2h_sum = summary[summary["metric"] == "d2h_norm"]
    pivot3 = d2h_sum.pivot_table(
        index=["dataset", "budget"], columns="optimizer", values="median"
    )
    print((pivot3 * 100).round(3).to_string())


if __name__ == "__main__":
    main()
