"""
Stream every catalog partition (predictions + features) once and aggregate what the
"catalog at a glance" figures need (script/plot_catalog_glance.py):

  Fig. 1 (clean subset: quality_flags bits 0-2 unset)
    kiel_n                     2D counts on predicted (T_eff, log g)
    kiel_mh_hist               per-Kiel-cell histogram of predicted [M/H]          -> median [M/H]
    kiel_w68_hist              per-Kiel-cell histogram of the 68% CI width of [M/H] -> median width
    g_w68_ci / g_w68_pi        2D histograms (G, 68% width of [M/H]) for the confidence and normal prediction intervals
  Fig. 2 (all stars)
    sky_n, sky_flag_{name}     equal-area sky grids (Galactic l, sin b) of all stars / stars with a flag set
    flag_count_{bit}           catalog-wide count of each quality-flag bit
  Fig. 4 (all stars, as in full_catalog_aggregates.npz for Fig. 3)
    res_{survey}_{param}       2D histograms (G, ours - theirs) against Andrae et al. (2023) XGBoost and
                               Gaia DR3 GSP-Spec (best_quality; calibrated log g and [M/H], raw T_eff)
    n_{survey}_{param}, sum_{survey}_{param}

The normal prediction intervals are the catalog's bias-corrected ones (SE x sqrt(2 e^gamma), metalsxp.pi), the same
convention as the validation-set prediction_intervals_*.pkl (1D_intervals.py -> metalsxp.pi).
Output: {data_dir}/catalog_glance_aggregates.npz.  Env: PART_DIR, PRED_DIR, N_PROC, MAX_FILES (debug), OUT.
"""
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from metalsxp.flags import OOD_COLS, release_quality_flags
from metalsxp.paths import get_paths

PATHS = get_paths()
PART = os.environ.get('PART_DIR', PATHS['partitions_dir'])
PRED_DIR = os.environ.get('PRED_DIR', f'{PART}/predictions')
FEAT_DIR = f'{PART}/features'
GAIA_LABELS = os.environ.get('GAIA_LABELS', PATHS['gaia_labels'])
OUT = os.environ.get('OUT', f"{PATHS['data_dir']}/catalog_glance_aggregates.npz")

# ---- binning -------------------------------------------------------------------------------------------
TEFF_EDGES = np.linspace(3000, 8000, 101)      # 50 K
LOGG_EDGES = np.linspace(-0.5, 5.5, 121)       # 0.05 dex
MH_EDGES = np.linspace(-4.0, 1.0, 251)         # 0.02 dex (per-Kiel-cell [M/H] histogram)
W_EDGES = np.linspace(0.0, 3.0, 301)           # 0.01 dex (per-Kiel-cell 68% width histogram)
G_EDGES = np.linspace(6.0, 18.0, 121)          # 0.1 mag
WG_EDGES = np.linspace(0.0, 2.0, 401)          # 0.005 dex (width vs G)
N_L, N_S = 720, 360                            # sky grid: 0.5 deg in l, equal-area in sin b

PARAMS = {  # catalog name -> (Andrae column, GSP-Spec column, residual edges)
    'm_h': ('mh_xgboost', 'mh_gspspec_calibrated', np.linspace(-1.5, 1.5, 301)),
    't_eff': ('teff_xgboost', 'teff_gspspec', np.linspace(-1500, 1500, 301)),
    'log_g': ('logg_xgboost', 'logg_gspspec_calibrated', np.linspace(-1.5, 1.5, 301)),
}
SURVEYS = ['andrae', 'gspspec']
FLAG_BITS = {'LOW_SNR_XP': 0, 'FLUX_EXCESS': 1, 'FEW_TRANSITS': 2, 'DISJOINT_CI_TEFF': 3, 'DISJOINT_CI_LOGG': 4,
             'DISJOINT_CI_MH': 5, 'PREDICTED_OOD': 6, 'TRAIN_SOURCE': 7, 'XP_CROWDED': 8, 'XP_NOISE_ONLY': 9,
             'NON_STELLAR': 10, 'NO_CATWISE': 11, 'NO_PARALLAX': 12, 'FAINT_XP': 13, 'NOT_EVALUATED': 14}
SKY_FLAGS = {  # map name -> bitmask (any of the bits set)
    'PREDICTED_OOD': 1 << 6,
    'XP_CROWDED_or_LOW_SNR_XP': (1 << 8) | (1 << 0),
    'NO_CATWISE': 1 << 11,
    'XP_CROWDED': 1 << 8,
    'LOW_SNR_XP': 1 << 0,
    'NOT_EVALUATED': 1 << 14,
}

PRED_COLS = ['source_id', 'quality_flags', 'm_h_ci68_lo', 'm_h_ci68_hi', 'm_h_pi68_lo', 'm_h_pi68_hi'] + \
            [f'{p}_pred' for p in PARAMS] + OOD_COLS
FEAT_COLS = ['source_id', 'l', 'b', 'phot_g_mean_mag'] + [v[0] for v in PARAMS.values()]

_g = pq.read_table(GAIA_LABELS, columns=['source_id', 'best_quality'] + [v[1] for v in PARAMS.values()]).to_pandas()
_g = _g[_g['best_quality'].to_numpy(bool)].sort_values('source_id')
GAIA_ID = _g['source_id'].to_numpy()
GAIA_VAL = {p: _g[v[1]].to_numpy(float) for p, v in PARAMS.items()}
del _g


def new_acc():
    nk = (len(TEFF_EDGES) - 1, len(LOGG_EDGES) - 1)
    ng = len(G_EDGES) - 1
    a = {
        'n_stars': np.zeros(1), 'n_clean': np.zeros(1),
        'kiel_n': np.zeros(nk),
        'kiel_mh_hist': np.zeros(nk + (len(MH_EDGES) - 1,), np.int64),
        'kiel_w68_hist': np.zeros(nk + (len(W_EDGES) - 1,), np.int64),
        'g_w68_ci': np.zeros((ng, len(WG_EDGES) - 1)),
        'g_w68_pi': np.zeros((ng, len(WG_EDGES) - 1)),
        'sky_n': np.zeros((N_S, N_L)),
        **{f'sky_flag_{k}': np.zeros((N_S, N_L)) for k in SKY_FLAGS},
        **{f'flag_count_{b}': np.zeros(1) for b in FLAG_BITS.values()},
    }
    for s in SURVEYS:
        for p, (_, _, edges) in PARAMS.items():
            a[f'res_{s}_{p}'] = np.zeros((ng, len(edges) - 1))
            a[f'n_{s}_{p}'] = np.zeros(1)
            a[f'sum_{s}_{p}'] = np.zeros(1)
    return a


def _digitize(x, edges):
    """Bin index in [0, len(edges)-2], or -1 outside / non-finite."""
    i = np.searchsorted(edges, x, side='right') - 1
    i[(x == edges[-1])] = len(edges) - 2
    i[~np.isfinite(x) | (i < 0) | (i > len(edges) - 2)] = -1
    return i


def sky_cell(l_deg, b_deg):
    il = np.minimum((np.mod(l_deg, 360.0) / 360.0 * N_L).astype(int), N_L - 1)
    isb = np.minimum(((np.sin(np.radians(b_deg)) + 1) / 2 * N_S).astype(int), N_S - 1)
    return isb * N_L + il


def process_one(name, a):
    p = pq.read_table(f'{PRED_DIR}/{name}', columns=PRED_COLS).to_pandas()
    f = pq.read_table(f'{FEAT_DIR}/{name}', columns=FEAT_COLS).to_pandas()
    sid = p['source_id'].to_numpy()
    assert np.array_equal(sid, f['source_id'].to_numpy()), f'source_id mismatch in {name}'
    # PREDICTED_OOD (bit 6) from the released parameters only (metalsxp.flags)
    qf = release_quality_flags(p['quality_flags'].to_numpy(), p[OOD_COLS].to_numpy()).astype(np.int64)
    g = f['phot_g_mean_mag'].to_numpy(float)
    a['n_stars'][0] += len(p)

    # ---- Fig. 2: flags on the sky (all stars) ----
    cell = sky_cell(f['l'].to_numpy(float), f['b'].to_numpy(float))
    a['sky_n'] += np.bincount(cell, minlength=N_S * N_L).reshape(N_S, N_L)
    for k, mask in SKY_FLAGS.items():
        a[f'sky_flag_{k}'] += np.bincount(cell, weights=((qf & mask) != 0).astype(float),
                                          minlength=N_S * N_L).reshape(N_S, N_L)
    for b in FLAG_BITS.values():
        a[f'flag_count_{b}'][0] += np.count_nonzero((qf >> b) & 1)

    # ---- Fig. 1: Kiel + widths (clean subset) ----
    clean = (qf & 7) == 0
    a['n_clean'][0] += clean.sum()
    teff, logg, mh = (p[f'{q}_pred'].to_numpy(float)[clean] for q in ('t_eff', 'log_g', 'm_h'))
    w_ci = (p['m_h_ci68_hi'] - p['m_h_ci68_lo']).to_numpy(float)[clean]
    w_pi = (p['m_h_pi68_hi'] - p['m_h_pi68_lo']).to_numpy(float)[clean]
    gc = g[clean]
    it, ig = _digitize(teff, TEFF_EDGES), _digitize(logg, LOGG_EDGES)
    ok = (it >= 0) & (ig >= 0)
    nk = (len(TEFF_EDGES) - 1) * (len(LOGG_EDGES) - 1)
    kcell = it[ok] * (len(LOGG_EDGES) - 1) + ig[ok]
    a['kiel_n'] += np.bincount(kcell, minlength=nk).reshape(a['kiel_n'].shape)
    for key, vals, edges in (('kiel_mh_hist', mh[ok], MH_EDGES), ('kiel_w68_hist', w_ci[ok], W_EDGES)):
        iv = np.clip(np.searchsorted(edges, vals, side='right') - 1, 0, len(edges) - 2)  # clip tails into end bins
        fin = np.isfinite(vals)
        nb = len(edges) - 1
        a[key] += np.bincount(kcell[fin] * nb + iv[fin], minlength=nk * nb).reshape(a[key].shape)
    igc = _digitize(gc, G_EDGES)
    for key, w in (('g_w68_ci', w_ci), ('g_w68_pi', w_pi)):
        iw = _digitize(w, WG_EDGES)
        m = (igc >= 0) & (iw >= 0)
        a[key] += np.bincount(igc[m] * (len(WG_EDGES) - 1) + iw[m],
                              minlength=a[key].size).reshape(a[key].shape)

    # ---- Fig. 4: residuals vs G (all stars) ----
    ig_all = _digitize(g, G_EDGES)
    gi = np.clip(np.searchsorted(GAIA_ID, sid), 0, len(GAIA_ID) - 1)
    hit = GAIA_ID[gi] == sid
    for q, (acol, _, edges) in PARAMS.items():
        ours = p[f'{q}_pred'].to_numpy(float)
        refs = {'andrae': f[acol].to_numpy(float),
                'gspspec': np.where(hit, GAIA_VAL[q][gi], np.nan)}
        for s, ref in refs.items():
            d = ours - ref
            fin = np.isfinite(d)
            a[f'n_{s}_{q}'][0] += fin.sum()
            a[f'sum_{s}_{q}'][0] += d[fin].sum()
            idd = _digitize(d, edges)
            m = fin & (ig_all >= 0) & (idd >= 0)
            nb = len(edges) - 1
            a[f'res_{s}_{q}'] += np.bincount(ig_all[m] * nb + idd[m], minlength=a[f'res_{s}_{q}'].size
                                             ).reshape(a[f'res_{s}_{q}'].shape)


def process_chunk(names):
    a = new_acc()
    for n in names:
        process_one(n, a)
    return a, len(names)


if __name__ == '__main__':
    names = sorted(os.path.basename(x) for x in glob.glob(f'{PRED_DIR}/*.parquet'))
    if os.environ.get('MAX_FILES'):
        names = names[:int(os.environ['MAX_FILES'])]
    n_proc = int(os.environ.get('N_PROC', 4))
    chunks = [names[i::n_proc * 8] for i in range(min(len(names), n_proc * 8))]
    print(f'{len(names)} partitions in {len(chunks)} chunks on {n_proc} processes', flush=True)
    total, done, t0 = new_acc(), 0, time.time()
    with Pool(n_proc) as pool:
        for res, k in pool.imap_unordered(process_chunk, chunks):
            for key, v in res.items():
                total[key] += v
            done += k
            print(f'{done}/{len(names)}  {time.time() - t0:.0f}s  stars {total["n_stars"][0]:,.0f}', flush=True)
    np.savez_compressed(OUT, teff_edges=TEFF_EDGES, logg_edges=LOGG_EDGES, mh_edges=MH_EDGES, w_edges=W_EDGES,
                        g_edges=G_EDGES, wg_edges=WG_EDGES, n_l=N_L, n_s=N_S, n_partitions=len(names),
                        **{f'res_edges_{q}': v[2] for q, v in PARAMS.items()}, **total)
    print(f'saved {OUT}; stars {total["n_stars"][0]:,.0f}, clean {total["n_clean"][0]:,.0f}, '
          f'{time.time() - t0:.0f}s')
