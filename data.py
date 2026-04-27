"""Dataset loading for MOOT process-modeling tasks.

MOOT column-naming convention (from timm/moot):
    name+   -> objective to maximize
    name-   -> objective to minimize
    nameX   -> ignored / extra column
    name    -> independent (decision) variable
"""
from __future__ import annotations

import io
import os
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd

MOOT_BASE = "https://raw.githubusercontent.com/timm/moot/master/optimize/process"

DATASETS = {
    # ~100 rows
    "nasa93dem":   f"{MOOT_BASE}/nasa93dem.csv",
    # ~1 000 rows
    "coc1000":     f"{MOOT_BASE}/coc1000.csv",
    # ~10 000 rows  (xomo family: 4 objectives)
    "xomo_flight": f"{MOOT_BASE}/xomo_flight.csv",
    "xomo_ground": f"{MOOT_BASE}/xomo_ground.csv",
    "xomo_osp":    f"{MOOT_BASE}/xomo_osp.csv",
    "xomo_osp2":   f"{MOOT_BASE}/xomo_osp2.csv",
    # ~20 000 rows  (pom3 family: 3 objectives)
    "pom3a":       f"{MOOT_BASE}/pom3a.csv",
    "pom3b":       f"{MOOT_BASE}/pom3b.csv",
    "pom3c":       f"{MOOT_BASE}/pom3c.csv",
    "pom3d":       f"{MOOT_BASE}/pom3d.csv",
}

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")


@dataclass
class Dataset:
    name: str
    df: pd.DataFrame
    feat_cols: list[str]
    obj_cols: list[str]
    X: np.ndarray            # encoded features, shape (n, d)
    Y: np.ndarray            # objectives in *minimization* form, shape (n, m)
    Y_min: np.ndarray        # per-objective min over the full dataset
    Y_max: np.ndarray        # per-objective max over the full dataset

    @property
    def n_rows(self) -> int:
        return self.X.shape[0]

    @property
    def n_feats(self) -> int:
        return self.X.shape[1]

    @property
    def n_objs(self) -> int:
        return self.Y.shape[1]

    def normalize(self, Y: np.ndarray) -> np.ndarray:
        """Min-max normalize an (n, m) array of minimization-form objectives to [0, 1]."""
        rng = np.where(self.Y_max - self.Y_min == 0, 1.0, self.Y_max - self.Y_min)
        return (Y - self.Y_min) / rng


def _download(url: str, name: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{name}.csv")
    if not os.path.exists(path):
        with urllib.request.urlopen(url) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    return path


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df


def _classify_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    obj_cols, feat_cols = [], []
    for c in df.columns:
        if c.endswith("+") or c.endswith("-"):
            obj_cols.append(c)
        else:
            # X-suffix columns are MOOT "ignored" extras; we still treat them as
            # available decision variables to keep the row identifiable.
            feat_cols.append(c)
    return feat_cols, obj_cols


def _encode_features(df: pd.DataFrame, feat_cols: list[str]) -> np.ndarray:
    """Encode categorical features with simple ordinal mapping; numeric pass-through."""
    cocomo_scale = {"vl": 1, "l": 2, "n": 3, "h": 4, "vh": 5, "xh": 6, "sh": 0}
    cols = []
    for c in feat_cols:
        s = df[c]
        if s.dtype == object:
            stripped = s.astype(str).str.strip().str.lower()
            if stripped.isin(cocomo_scale.keys()).all():
                cols.append(stripped.map(cocomo_scale).astype(float).values)
            else:
                # generic ordinal coding by sorted-unique
                uniques = {v: i for i, v in enumerate(sorted(stripped.unique()))}
                cols.append(stripped.map(uniques).astype(float).values)
        else:
            cols.append(s.astype(float).values)
    return np.column_stack(cols)


def load(name: str) -> Dataset:
    if name not in DATASETS:
        raise KeyError(name)
    path = _download(DATASETS[name], name)
    df = pd.read_csv(path)
    df = _strip_columns(df)
    feat_cols, obj_cols = _classify_columns(df)
    X = _encode_features(df, feat_cols)
    Y_raw = df[obj_cols].values.astype(float)
    signs = np.array([-1.0 if c.endswith("+") else 1.0 for c in obj_cols])
    Y = Y_raw * signs                                  # minimize all objectives
    Y_min = Y.min(axis=0)
    Y_max = Y.max(axis=0)
    return Dataset(name=name, df=df, feat_cols=feat_cols, obj_cols=obj_cols,
                   X=X, Y=Y, Y_min=Y_min, Y_max=Y_max)


def load_all() -> dict[str, Dataset]:
    return {name: load(name) for name in DATASETS}


if __name__ == "__main__":
    for name in DATASETS:
        d = load(name)
        print(f"{name:14s}  rows={d.n_rows:5d}  feats={d.n_feats:2d}  "
              f"objs={d.n_objs}  obj_cols={d.obj_cols}")
