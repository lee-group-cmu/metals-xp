"""
Coverage maps (as build_coverage_maps.py) restricted to validation stars whose catalog quality_flags are zero
once the bits in IGNORE_BITS are masked (default bit 7 TRAIN_SOURCE, which every labeled star carries, and bit 4
DISJOINT_CI_LOGG). Needs {1d_assets_dir}/validation_quality_flags.pkl (source_id -> quality_flags of the validation
stars, looked up in partitions/predictions). Output: {1d_assets_dir}/coverage_maps_flag0.pkl, same layout as
coverage_maps.pkl. Same evaluation draw / ordering as build_coverage_maps.py.
"""
import os
import pickle

import numpy as np
import pandas as pd

from metalsxp.coverage_map import build_coverage_map
from metalsxp.paths import get_paths
from metalsxp.splits import eval_positions

KINDS = ["confidence", "prediction", "conformal"]
LEVELS = ["0.68", "0.95"]
PARAMS = ["m_h", "t_eff", "log_g"]
IGNORE_BITS = [7, 4]
IGNORE_MASK = sum(1 << b for b in IGNORE_BITS)

PATHS = get_paths(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PATHS["data_dir"], "andrae_train_set.pkl"), "rb") as f:
    params, _ = pickle.load(f)
with open(os.path.join(PATHS["data_dir"], "andrae_param_names.pkl"), "rb") as f:
    param_names = pickle.load(f)
with open(os.path.join(PATHS["data_dir"], "andrae_heldout_source_ids.pkl"), "rb") as f:
    heldout = pickle.load(f)
params = np.asarray(params, dtype=float)

raw = pd.read_parquet(os.path.join(PATHS["data_dir"], "training_set_complete.parquet"), columns=["source_id"])
raw = raw[~raw["source_id"].isin(heldout)].reset_index(drop=True)
assert len(raw) == len(params)
flags = pd.read_pickle(os.path.join(PATHS["1d_assets_dir"], "validation_quality_flags.pkl"))["quality_flags"]

maps = {}
for param in PARAMS:
    pdx = param_names.index(param)
    valid_idx = np.where(~np.isnan(params[:, pdx]))[0]
    eval_idx = valid_idx[eval_positions(len(valid_idx))]
    true_theta = params[eval_idx, pdx]
    q = flags.reindex(raw.loc[eval_idx, "source_id"].to_numpy()).to_numpy()
    assert not np.isnan(q.astype(float)).any()
    keep = (q.astype(np.int64) & ~IGNORE_MASK) == 0
    print(f"{param}: keeping {keep.sum()} of {len(keep)} validation stars (flags zero ignoring bits {IGNORE_BITS})")
    maps[param] = {kind: {} for kind in KINDS}
    for level in LEVELS:
        with open(os.path.join(PATHS["1d_assets_dir"], f"coverage_{param}_{level}.pkl"), "rb") as f:
            coverage = pickle.load(f)
        for kind in KINDS:
            cov = np.asarray(coverage[kind], float)
            assert len(cov) == len(true_theta)
            maps[param][kind][level] = build_coverage_map(true_theta[keep], cov[keep], param=param)

out = os.path.join(PATHS["1d_assets_dir"], "coverage_maps_flag0.pkl")
with open(out, "wb") as f:
    pickle.dump(maps, f)
print("wrote", out)

with open(os.path.join(PATHS["1d_assets_dir"], "coverage_maps.pkl"), "rb") as f:
    old = pickle.load(f)
for lv in LEVELS:
    for param in PARAMS:
        for kind in KINDS:
            o, n = old[param][kind][lv], maps[param][kind][lv]
            print(f"{lv} {param:5s} {kind:10s} min bin count {n['counts'].min():4d} (was {o['counts'].min():4d})  "
                  f"max |dcov| {np.abs(n['coverage'] - o['coverage']).max():.3f}  "
                  f"cov range {n['coverage'].min():.3f}-{n['coverage'].max():.3f} (was {o['coverage'].min():.3f}-{o['coverage'].max():.3f})")
