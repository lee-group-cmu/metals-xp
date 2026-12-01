"""
Catalog quality flags of the validation (eval-set) stars, for the flag filter of fig_validity.ipynb and
build_coverage_maps_flagged.py.

The validation stars are the union over all parameters of the eval draw of metalsxp.splits.uniform_split
(as in 1D_intervals.py), mapped to source_id through training_set_complete.parquet minus the held-out
open-cluster members (the row order of andrae_train_set.pkl). Their `quality_flags` are read from the catalog
({partitions_dir}/predictions/*.parquet), with bit 6 (PREDICTED_OOD) from the released parameters (metalsxp.flags). Output: {1d_assets_dir}/validation_quality_flags.pkl, a DataFrame
with column `quality_flags` indexed by `source_id`. Env: OUT (output path), N_PROC, MAX_FILES (debug).
"""
import glob
import os
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from metalsxp.flags import OOD_COLS, release_quality_flags
from metalsxp.paths import get_paths
from metalsxp.splits import eval_positions

PATHS = get_paths(os.path.dirname(os.path.abspath(__file__)))
PRED_DIR = f"{PATHS['partitions_dir']}/predictions"
OUT = os.environ.get('OUT', f"{PATHS['1d_assets_dir']}/validation_quality_flags.pkl")


def validation_source_ids():
    with open(f"{PATHS['data_dir']}/andrae_train_set.pkl", 'rb') as f:
        params, _ = pickle.load(f)
    with open(f"{PATHS['data_dir']}/andrae_heldout_source_ids.pkl", 'rb') as f:
        heldout = pickle.load(f)
    params = np.asarray(params, dtype=float)
    raw = pd.read_parquet(f"{PATHS['data_dir']}/training_set_complete.parquet", columns=['source_id'])
    raw = raw[~raw['source_id'].isin(heldout)].reset_index(drop=True)
    assert len(raw) == len(params), 'row misalignment between andrae_train_set.pkl and the raw parquet'
    rows = set()
    for pdx in range(params.shape[1]):
        valid_idx = np.flatnonzero(~np.isnan(params[:, pdx]))
        rows.update(valid_idx[eval_positions(len(valid_idx))].tolist())
    return np.sort(raw.loc[sorted(rows), 'source_id'].to_numpy(np.int64))


def lookup(path):
    t = pq.read_table(path, columns=['source_id', 'quality_flags'] + OOD_COLS)
    sid = t['source_id'].to_numpy()
    hit = np.isin(sid, IDS, assume_unique=False)
    qf = release_quality_flags(t['quality_flags'].to_numpy(), np.column_stack([t[c].to_numpy() for c in OOD_COLS]))
    return sid[hit], qf[hit]


IDS = validation_source_ids()

if __name__ == '__main__':
    files = sorted(glob.glob(f'{PRED_DIR}/*.parquet'))
    if os.environ.get('MAX_FILES'):
        files = files[:int(os.environ['MAX_FILES'])]
    print(f'{len(IDS):,} validation stars; {len(files)} catalog files', flush=True)
    with Pool(int(os.environ.get('N_PROC', os.environ.get('SLURM_CPUS_PER_TASK', 8)))) as pool:
        res = pool.map(lookup, files, chunksize=8)
    sid = np.concatenate([r[0] for r in res])
    qf = np.concatenate([r[1] for r in res])
    flags = pd.DataFrame({'quality_flags': qf}, index=pd.Index(sid, name='source_id')).sort_index()
    assert flags.index.is_unique
    print(f'found {len(flags):,} of {len(IDS):,} validation stars in the catalog')
    flags.to_pickle(OUT)
    print('saved', OUT)
