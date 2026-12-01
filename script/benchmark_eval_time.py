"""
Evaluation-time benchmark: the gradient-boosted (XGBoost-style HistGradientBoostingRegressor) mean /
variance estimators vs the NN critical-value model, and the end-to-end LF2I confidence-interval
construction that combines them.

  - gbm_mean / gbm_variance : estimator.predict / cond_variance_estimator.predict on n stars
                              (per-star cost; the test statistic needs both)
  - nn_critical_values      : NN quantile regressor on the evaluation grid, one level. Depends only
                              on the grid, not on the stars, so it is a fixed cost per level
  - lf2i_inference          : calibration_model cached; full Neyman inversion for n stars at one level

    python script/benchmark_eval_time.py [--param log_g] [--n 1 100 10000] [--repeats 5]
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from lf2i.inference import LF2I  # noqa: F401  (needed to unpickle calibrate_*.pkl)
from metalsxp.grids import build_two_tier_grid
from metalsxp.paths import get_paths

LEVELS = {"0.68": 2 * norm.cdf(1) - 1, "0.95": 2 * norm.cdf(2) - 1}
GRID_SIZE = 5_000

parser = argparse.ArgumentParser()
parser.add_argument("--param", default="log_g")
parser.add_argument("--n", nargs="+", type=int, default=[1, 100, 10_000])
parser.add_argument("--repeats", type=int, default=5)
args = parser.parse_args()

PATHS = get_paths(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PATHS["data_dir"], "andrae_train_set.pkl"), "rb") as f:
    _, samples = pickle.load(f)
samples = np.asarray(samples)
with open(os.path.join(PATHS["1d_assets_dir"], f"calibrate_{args.param}.pkl"), "rb") as f:
    lf2i = pickle.load(f)
waldo = lf2i.test_statistic
grid = build_two_tier_grid(*lf2i.train_grid_bounds, *lf2i.full_grid_bounds, GRID_SIZE)
eval_grid = torch.as_tensor(grid, dtype=torch.float32).reshape(-1, 1)


def median_seconds(fn, repeats=args.repeats):
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


rows = []
def record(component, n, seconds):
    rows.append(dict(component=component, n_stars=n, seconds=seconds,
                     ms_per_star=1e3 * seconds / n if n else np.nan))

for tag, level in LEVELS.items():
    nn = lf2i.calibration_model[tag]
    record(f"nn_critical_values[{tag}] ({len(grid)}-pt grid)", 0, median_seconds(lambda: nn.predict(eval_grid)))

for n in args.n:
    x_np = samples[:n]
    x = torch.as_tensor(x_np, dtype=torch.float)
    record("gbm_mean", n, median_seconds(lambda: waldo.estimator.predict(x_np)))
    record("gbm_variance", n, median_seconds(lambda: waldo.cond_variance_estimator.predict(x_np)))
    record("lf2i_inference[0.68]", n, median_seconds(lambda: lf2i.inference(
        x=x, evaluation_grid=eval_grid, confidence_level=float(LEVELS["0.68"]),
        calibration_method="critical-values", calibration_model="nn", region_form="full",
    ), repeats=max(1, min(args.repeats, 3))))

df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(f"param={args.param} torch_threads={torch.get_num_threads()} "
      f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} cuda={torch.cuda.is_available()}")
print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
out = os.path.join(PATHS["1d_assets_dir"], f"benchmark_eval_time_{args.param}.csv")
df.to_csv(out, index=False)
print("wrote", out)
