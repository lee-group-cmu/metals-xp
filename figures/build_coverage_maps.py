"""
Per-parameter maps theta -> local coverage proportion (validation set, tomographic bins of the
true theta), for every interval kind and level. Saved as maps[param][kind][level] -> dict(edges,
coverage, counts, se) in 1D_assets/coverage_maps.pkl. Evaluate with
metalsxp.coverage_map.apply_coverage_map(maps[param][kind][level], theta_hat).
"""
import os
import pickle

import numpy as np

from metalsxp.coverage_map import build_coverage_map
from metalsxp.paths import get_paths
from metalsxp.splits import eval_positions

KINDS = ["confidence", "prediction", "conformal"]
LEVELS = ["0.68", "0.95"]

PATHS = get_paths(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PATHS["data_dir"], "andrae_train_set.pkl"), "rb") as f:
    params, _ = pickle.load(f)
with open(os.path.join(PATHS["data_dir"], "andrae_param_names.pkl"), "rb") as f:
    param_names = pickle.load(f)
params = np.asarray(params, dtype=float)


maps = {}
for pdx, param in enumerate(param_names):
    valid_idx = np.where(~np.isnan(params[:, pdx]))[0]
    true_theta = params[valid_idx[eval_positions(len(valid_idx))], pdx]
    maps[param] = {kind: {} for kind in KINDS}
    for level in LEVELS:
        with open(os.path.join(PATHS["1d_assets_dir"], f"coverage_{param}_{level}.pkl"), "rb") as f:
            coverage = pickle.load(f)
        for kind in KINDS:
            assert len(coverage[kind]) == len(true_theta), (param, kind, level)
            maps[param][kind][level] = build_coverage_map(true_theta, coverage[kind], param=param)
            m = maps[param][kind][level]
            assert m["counts"].sum() == len(true_theta)
            print(f"{param:9s} {kind:10s} {level}  coverage per bin: {np.round(m['coverage'], 2)}")

out = os.path.join(PATHS["1d_assets_dir"], "coverage_maps.pkl")
with open(out, "wb") as f:
    pickle.dump(maps, f)
print("wrote", out)
