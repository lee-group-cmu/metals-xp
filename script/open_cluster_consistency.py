"""
Coverage-count consistency test (table.tex) on the open-cluster set: for each cluster, are
its member stars' LF2I confidence intervals consistent with a single common value of a
cluster-level parameter (default [M/H] and [Fe/H])? Writes a CSV next to the other 1D assets.

    python script/open_cluster_consistency.py [--params m_h fe_h] [--levels 0.68 0.95]
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from lf2i.inference import LF2I  # noqa: F401  (needed to unpickle calibrate_*.pkl)
from metalsxp.consistency import coverage_count_test
from metalsxp.grids import build_two_tier_grid
from metalsxp.paths import get_paths

LEVELS = {"0.68": 2 * norm.cdf(1) - 1, "0.95": 2 * norm.cdf(2) - 1}
GRID_SIZE = 5_000  # dense points, as in 1D_intervals.py

parser = argparse.ArgumentParser()
parser.add_argument("--params", nargs="+", default=["m_h", "fe_h"])
parser.add_argument("--levels", nargs="+", default=["0.68", "0.95"], choices=list(LEVELS))
args = parser.parse_args()

PATHS = get_paths(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PATHS["data_dir"], "andrae_open_cluster_set.pkl"), "rb") as f:
    params, samples = pickle.load(f)
clusters = np.asarray([c.decode().strip() if isinstance(c, bytes) else str(c).strip() for c in params[:, -1]])
x = torch.as_tensor(np.asarray(samples, dtype=float), dtype=torch.float)

rows = []
for param in args.params:
    with open(os.path.join(PATHS["1d_assets_dir"], f"calibrate_{param}.pkl"), "rb") as f:
        lf2i = pickle.load(f)
    grid = build_two_tier_grid(*lf2i.train_grid_bounds, *lf2i.full_grid_bounds, GRID_SIZE)
    eval_grid = torch.as_tensor(grid, dtype=torch.float32).reshape(-1, 1)

    for tag in args.levels:
        level = LEVELS[tag]
        regions = lf2i.inference(
            x=x, evaluation_grid=eval_grid, confidence_level=float(level),
            calibration_method="critical-values", calibration_model="nn", region_form="full",
        )
        # Hull of each star's accepted region; empty region -> NaN (covers nothing)
        lo = np.array([np.min(r) if np.size(r) else np.nan for r in regions])
        hi = np.array([np.max(r) if np.size(r) else np.nan for r in regions])

        for cluster in sorted(set(clusters)):
            m = clusters == cluster
            c_max, p, theta = coverage_count_test(lo[m], hi[m], level)
            rows.append(dict(param=param, level=tag, cluster=cluster, n=int(m.sum()), c_max=c_max,
                             expected=round(level * m.sum(), 1), p_value=p,
                             alpha=1 - level, reject=p < 1 - level, theta_at_cmax=theta))

df = pd.DataFrame(rows)
out = os.path.join(PATHS["1d_assets_dir"], "open_cluster_consistency.csv")
df.to_csv(out, index=False)
pd.set_option("display.width", 200, "display.max_rows", 500)
print(df.groupby(["param", "level"]).agg(clusters=("cluster", "size"), rejected=("reject", "sum")))
print(df[df.reject].to_string(index=False))
print("wrote", out)
