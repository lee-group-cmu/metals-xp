"""
Per-hexagon histograms of the coverage-map bin of every star's point prediction, over the whole
partitioned catalog (hexagonal lattice in equal-area (l, sin b), metalsxp.sky; spacing HEX_DX deg, env var,
default 0.3 as in the paper's Figure). Keeping the full bin histogram per hexagon lets any per-hexagon coverage
statistic (minimum, a low quantile, a tail-excluded minimum, ...) be computed afterwards from
coverage_maps.pkl without re-reading the catalog.

Histograms are over bin index 0..N_BINS+1 of `assign_bins(point prediction, edges)`, per parameter and
point-estimator column (ci_point: confidence & conformal intervals; pred: standard prediction interval).
Subsets: 'all' stars and 'flag0' (quality_flags == 0, with bit 6 from the released parameters; metalsxp.flags). Output: {1d_assets_dir}/partition_hex_hist_{HEX_DX}.npz
"""
import glob
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from metalsxp.coverage_map import assign_bins
from metalsxp.flags import OOD_COLS, release_quality_flags
from metalsxp.paths import get_paths
from metalsxp.sky import KINDS, PARAMS, hex_id, hex_n_flat, icrs_to_l_sinb

PATHS = get_paths()
PRED_DIR = os.environ.get('PRED_DIR', f"{PATHS['partitions_dir']}/predictions")
HEX_DX = float(os.environ.get('HEX_DX', 0.3))  # deg between hexagon centres along l
N_FLAT = hex_n_flat(HEX_DX)
with open(f"{PATHS['1d_assets_dir']}/coverage_maps.pkl", 'rb') as f:
    COVERAGE_MAPS = pickle.load(f)

POINT_COLS = ['ci_point', 'pred']
COLS = ['ra', 'dec', 'quality_flags'] + [f'{p}_{pc}' for p in PARAMS for pc in POINT_COLS] + OOD_COLS
SUBSETS = ('all', 'flag0')
SERIES = [f'{p}_{pc}' for p in PARAMS for pc in POINT_COLS]
EDGES = {}
for p in PARAMS:
    e = COVERAGE_MAPS[p][KINDS[0]]['0.68']['edges']
    assert all(np.array_equal(e, COVERAGE_MAPS[p][k][lv]['edges']) for k in KINDS for lv in ('0.68', '0.95'))
    EDGES[p] = e
NB = len(EDGES[PARAMS[0]]) + 1  # n_bins + 2 tail bins
OUT = os.environ.get('OUT', f"{PATHS['1d_assets_dir']}/partition_hex_hist_{HEX_DX:g}.npz")


def hist(hid, idx_by_series, sel):
    h = hid[sel]
    uid, inv = np.unique(h, return_inverse=True)
    n = np.bincount(inv, minlength=len(uid))
    out = {}
    for k, idx in idx_by_series.items():
        i = idx[sel]
        ok = i >= 0
        out[k] = np.bincount(inv[ok] * NB + i[ok], minlength=len(uid) * NB).reshape(len(uid), NB)
    return uid, n, out


def process(path):
    df = pq.read_table(path, columns=COLS).to_pandas()
    hid = hex_id(*icrs_to_l_sinb(df['ra'].to_numpy(), df['dec'].to_numpy()), HEX_DX)
    idx = {f'{p}_{pc}': assign_bins(df[f'{p}_{pc}'].to_numpy().astype(float), EDGES[p])
           for p in PARAMS for pc in POINT_COLS}
    qf = release_quality_flags(df['quality_flags'].to_numpy(), df[OOD_COLS].to_numpy())  # bit 6 from released params
    return {'all': hist(hid, idx, np.ones(len(df), bool)), 'flag0': hist(hid, idx, qf == 0)}


if __name__ == '__main__':
    files = sorted(glob.glob(f'{PRED_DIR}/*.parquet'))
    if os.environ.get('MAX_FILES'):
        files = files[:int(os.environ['MAX_FILES'])]
    print(f'{len(files)} files; hexagon spacing {HEX_DX} deg; {NB} bins', flush=True)
    acc = {s: {'n': np.zeros(N_FLAT, np.int64), **{k: np.zeros((N_FLAT, NB), np.uint32) for k in SERIES}}
           for s in SUBSETS}
    t0 = time.time()
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool:
        for c, res in enumerate(pool.imap_unordered(process, files), 1):
            for s, (uid, n, hs) in res.items():
                acc[s]['n'][uid] += n  # uid unique within a file
                for k, h in hs.items():
                    acc[s][k][uid] += h.astype(np.uint32)
            if c % 100 == 0:
                print(f'{c}/{len(files)}  {time.time() - t0:.0f}s', flush=True)
    out = {'hex_dx': HEX_DX}
    for s in SUBSETS:
        occ = np.flatnonzero(acc[s]['n'])
        out[f'{s}__hex'] = occ.astype(np.int32)
        out[f'{s}__n'] = acc[s]['n'][occ].astype(np.int32)
        for k in SERIES:
            out[f'{s}__hist_{k}'] = acc[s][k][occ]
        print(f'{s}: {len(occ):,} hexagons, {acc[s]["n"].sum():,} stars, median {np.median(out[f"{s}__n"]):.0f} stars/hex')
    np.savez_compressed(OUT, **out)
    print('saved', OUT)
