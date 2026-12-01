"""
Stream every partition (features + predictions) and aggregate what script/fig_point_estimates.ipynb plots:
  - 2D histogram of our [M/H] prediction vs Andrae et al.'s XGBoost [M/H] (+ exact N, sum of squared error, and a
    fine histogram of |difference| for the median absolute error); the same against the Gaia DR3 GSP-Spec labels
    (calibrated [M/H], joined on source_id) at three quality levels: `best_quality` only (`*_gaia` keys),
    `medium_quality` (medium or better; superset of best, `*_gaia_medium` keys) and every label (`*_gaia_all` keys)
  - equal-area sky grids (Galactic l, sin b) of star counts per [M/H] bin, unfiltered and "vetted RGB"
Output: {data_dir}/full_catalog_aggregates.npz. features/ and predictions/ rows share source_id order (checked per file).
"""
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from metalsxp.paths import get_paths

PATHS = get_paths()
PART = PATHS['partitions_dir']
PRED_DIR = f"{PART}/predictions"
GAIA_LABELS = PATHS['gaia_labels']
OUT = f"{PATHS['data_dir']}/full_catalog_aggregates.npz"

MH_BINS = [(-3, -1.2), (-0.9, -0.6), (-0.3, 0.1)]
H_LO, H_HI, H_N = -5.0, 1.5, 260           # 2D [M/H] histogram range / bins (0.025 dex)
D_MAX, D_N = 8.0, 8000                     # |ours - Andrae| histogram (0.001 dex bins)
N_L, N_S = 720, 360                        # sky grid: 0.5 deg in l, equal-area in sin b

FEAT_COLS = ['source_id', 'l', 'b', 'phot_g_mean_mag', 'parallax', 'parallax_error', 'mh_xgboost']
PRED_COLS = ['source_id', 'm_h_pred', 'log_g_pred']

_g = pq.read_table(GAIA_LABELS, columns=['source_id', 'mh_gspspec_calibrated', 'best_quality', 'medium_quality']).to_pandas()
_g = _g.dropna(subset=['mh_gspspec_calibrated']).sort_values('source_id')
GAIA_ID, GAIA_MH = _g['source_id'].to_numpy(), _g['mh_gspspec_calibrated'].to_numpy(float)
# Quality levels (cumulative): key suffix -> mask over the label table. '' keeps the original best-quality key names.
GAIA_LEVELS = {
    '': _g['best_quality'].to_numpy(bool),            # best_quality only
    '_medium': _g['medium_quality'].to_numpy(bool),   # medium or better
    '_all': np.ones(len(_g), bool),                   # every label
}


def new_acc():
    return {
        'hist2d': np.zeros((H_N, H_N)),            # [andrae (x), ours (y)]
        'absdiff_hist': np.zeros(D_N),
        **{f'hist2d_gaia{k}': np.zeros((H_N, H_N)) for k in GAIA_LEVELS},   # [gaia gspspec (x), ours (y)]
        **{f'absdiff_hist_gaia{k}': np.zeros(D_N) for k in GAIA_LEVELS},
        **{f'{n}_gaia{k}': np.zeros(1) for k in GAIA_LEVELS for n in ('n_pair', 'sse', 'n')},
        'n_pair': np.zeros(1), 'sse': np.zeros(1), 'n_stars': np.zeros(1),
        'n_ours': np.zeros(1), 'n_andrae': np.zeros(1),
        **{f'sky_{s}_{i}': np.zeros((N_S, N_L)) for s in ('unfiltered', 'vetted') for i in range(len(MH_BINS))},
    }


def process(name):
    f = pq.read_table(f'{PART}/features/{name}', columns=FEAT_COLS).to_pandas()
    p = pq.read_table(f'{PRED_DIR}/{name}', columns=PRED_COLS).to_pandas()
    assert np.array_equal(f['source_id'].to_numpy(), p['source_id'].to_numpy()), f'source_id mismatch in {name}'
    ours, ref = p['m_h_pred'].to_numpy(float), f['mh_xgboost'].to_numpy(float)
    logg = p['log_g_pred'].to_numpy(float)
    l_deg, b_deg = f['l'].to_numpy(float), f['b'].to_numpy(float)
    gmag, plx = f['phot_g_mean_mag'].to_numpy(float), f['parallax'].to_numpy(float)
    plx_over_err = plx / f['parallax_error'].to_numpy(float)

    a = new_acc()
    a['n_stars'][0] = len(f)
    a['n_ours'][0], a['n_andrae'][0] = np.isfinite(ours).sum(), np.isfinite(ref).sum()

    both = np.isfinite(ours) & np.isfinite(ref)
    a['n_pair'][0] = both.sum()
    d = ours[both] - ref[both]
    a['sse'][0] = np.sum(d ** 2)
    a['absdiff_hist'] += np.histogram(np.abs(d), bins=D_N, range=(0, D_MAX))[0]
    a['hist2d'] += np.histogram2d(ref[both], ours[both], bins=H_N, range=[[H_LO, H_HI]] * 2)[0]

    idx = np.clip(np.searchsorted(GAIA_ID, f['source_id'].to_numpy()), 0, len(GAIA_ID) - 1)
    hit = GAIA_ID[idx] == f['source_id'].to_numpy()
    for k, level in GAIA_LEVELS.items():
        sel = hit & level[idx]
        gaia = np.where(sel, GAIA_MH[idx], np.nan)
        a[f'n_gaia{k}'][0] = sel.sum()
        both_g = np.isfinite(ours) & np.isfinite(gaia)
        a[f'n_pair_gaia{k}'][0] = both_g.sum()
        dg = ours[both_g] - gaia[both_g]
        a[f'sse_gaia{k}'][0] = np.sum(dg ** 2)
        a[f'absdiff_hist_gaia{k}'] += np.histogram(np.abs(dg), bins=D_N, range=(0, D_MAX))[0]
        a[f'hist2d_gaia{k}'] += np.histogram2d(gaia[both_g], ours[both_g], bins=H_N, range=[[H_LO, H_HI]] * 2)[0]

    unfiltered = np.isfinite(ours) & np.isfinite(l_deg) & np.isfinite(b_deg)
    vetted = unfiltered & np.isfinite(logg) & (logg < 3.9) & (gmag < 16) & (plx_over_err > 20) & (plx > 0)
    sb = np.sin(np.radians(b_deg))
    for s, mask in (('unfiltered', unfiltered), ('vetted', vetted)):
        for i, (lo, hi) in enumerate(MH_BINS):
            m = mask & (ours >= lo) & (ours < hi)
            H, _, _ = np.histogram2d(sb[m], np.mod(l_deg[m], 360), bins=[N_S, N_L], range=[[-1, 1], [0, 360]])
            a[f'sky_{s}_{i}'] += H
    return a


if __name__ == '__main__':
    names = sorted(os.path.basename(x) for x in glob.glob(f'{PRED_DIR}/*.parquet'))
    missing = [n for n in names if not os.path.exists(f'{PART}/features/{n}')]
    assert not missing, f'{len(missing)} prediction files lack features: {missing[:3]}'
    print(f'{len(names)} partitions', flush=True)
    total, t0 = new_acc(), time.time()
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool:
        for i, r in enumerate(pool.imap_unordered(process, names), 1):
            for k, v in r.items():
                total[k] += v
            if i % 100 == 0:
                print(f'{i}/{len(names)} {time.time() - t0:.0f}s stars {total["n_stars"][0]:,.0f}', flush=True)
    np.savez_compressed(OUT, n_partitions=len(names), mh_bins=np.array(MH_BINS), h_range=[H_LO, H_HI], d_max=D_MAX, **total)
    print(f'saved {OUT}; {total["n_stars"][0]:,.0f} stars, {total["n_pair"][0]:,.0f} with both [M/H] values')
