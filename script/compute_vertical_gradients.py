"""
Vertical [M/H] gradients per Galactocentric-R bin (for tab:gradients), using the same method as the
chemical_cartography_sensitivity figure in fig_applications.ipynb: total-variance WLS with intrinsic scatter and a pairs
(star-resampling) bootstrap (metalsxp.scatter_wls_bootstrap, Appendix D), with each star's own 68% confidence
interval and the point prediction it was built around (m_h_ci_point) defining its measurement moments.

Selection is only what the table fields specify (R bin; alpha sample; Teff > 4200 K for the last column) plus
dist > 0 (as in fig_applications.ipynb). No other quality cuts.  Distance = 1000 / parallax_corr [pc]; (R, z) from astropy's
default Galactocentric frame, as in fig_applications.ipynb. High-alpha := alpha_m_pred >= ALPHA_CUT (ASSUMED, edit below).

Stage 1 streams all partitions, counting stars per (R bin, sample) exactly and keeping a Bernoulli(P_KEEP) thinned
copy of each star; stage 2 fits (<= N_FIT random stars per cell, B bootstrap draws).
Output: {data_dir}/vertical_gradients_scatter.csv (rows for Table 6 via make_paper_tex.py)
"""
import glob
import os
import time
from multiprocessing import Pool

import astropy.units as u
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.coordinates import Galactocentric, SkyCoord

from metalsxp.paths import get_paths
from metalsxp.scatter_wls_bootstrap import COV68, scatter_wls_bootstrap

PATHS = get_paths()
PART = os.environ.get('PART_DIR', PATHS['partitions_dir'])
PRED_DIR = os.environ.get('PRED_DIR', f'{PART}/predictions')
OUT = os.environ.get('OUT', f"{PATHS['data_dir']}/vertical_gradients_scatter.csv")

R_EDGES = [(1, 3), (3, 5), (5, 7), (7, 9), (9, 11), (11, 13), (13, 15)]
ALPHA_CUT = 0.12          # ASSUMED high/low alpha split on alpha_m_pred [dex]; not from Hayden+14
TEFF_CUT = 4200.0
P_KEEP = 0.05
N_FIT, B = int(os.environ.get('N_FIT', 20_000)), int(os.environ.get('B', 1000))
SAMPLES = ['all', 'low_alpha', 'high_alpha', 'high_alpha_teff']

FEAT = ['source_id', 'l', 'b', 'parallax_corr']
PRED = ['source_id', 'm_h_pred', 'm_h_ci_point', 'm_h_ci68_lo', 'm_h_ci68_hi', 'alpha_m_pred', 't_eff_pred']


def process(name):
    f = pq.read_table(f'{PART}/features/{name}', columns=FEAT).to_pandas()
    p = pq.read_table(f'{PRED_DIR}/{name}', columns=PRED).to_pandas()
    assert np.array_equal(f['source_id'].to_numpy(), p['source_id'].to_numpy()), name
    dist = 1000.0 / f['parallax_corr'].to_numpy(float)
    ok = np.isfinite(dist) & (dist > 0) & np.isfinite(p['m_h_pred']) & np.isfinite(p['alpha_m_pred'])
    ok &= np.isfinite(p['m_h_ci68_lo']) & np.isfinite(p['m_h_ci68_hi']) & np.isfinite(p['m_h_ci_point'])
    f, p, dist = f[ok], p[ok], dist[ok]
    if len(f) == 0:
        return None
    g = SkyCoord(l=f['l'].to_numpy() * u.deg, b=f['b'].to_numpy() * u.deg, distance=dist * u.pc,
                 frame='galactic').transform_to(Galactocentric())
    R = np.hypot(g.x.to(u.kpc).value, g.y.to(u.kpc).value)
    z = np.abs(g.z.to(u.kpc).value)
    alpha, teff = p['alpha_m_pred'].to_numpy(), p['t_eff_pred'].to_numpy()
    masks = {'all': np.ones(len(R), bool), 'low_alpha': alpha < ALPHA_CUT, 'high_alpha': alpha >= ALPHA_CUT}
    masks['high_alpha_teff'] = masks['high_alpha'] & (teff > TEFF_CUT)
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    keep = rng.random(len(R)) < P_KEEP
    counts, rows = {}, []
    for i, (lo, hi) in enumerate(R_EDGES):
        inbin = (R > lo) & (R < hi)
        for s in SAMPLES:
            m = inbin & masks[s]
            counts[(i, s)] = int(m.sum())
            k = m & keep
            if k.any():
                rows.append(pd.DataFrame({'bin': i, 'sample': s, 'z': z[k], 'mh': p['m_h_pred'].to_numpy()[k],
                                          'yhat': p['m_h_ci_point'].to_numpy()[k],
                                          'lo': p['m_h_ci68_lo'].to_numpy()[k], 'hi': p['m_h_ci68_hi'].to_numpy()[k]}))
    return counts, (pd.concat(rows) if rows else None)



def fit_cell(task):
    i, lo, hi, s, n_total, d = task
    row = dict(R_lo=lo, R_hi=hi, sample=s, n_total=n_total, n_thinned=len(d))
    if len(d) >= 50:
        d = d.sample(min(N_FIT, len(d)), random_state=0)
        r = scatter_wls_bootstrap(d['z'].to_numpy(), d['yhat'].to_numpy(), d['lo'].to_numpy(), d['hi'].to_numpy(),
                                  coverage=COV68, B=B, random_state=0)
        row.update(n_fit=len(d), intercept=r.beta0, intercept_lo=r.beta0_ci[0], intercept_hi=r.beta0_ci[1],
                   slope=r.beta1, slope_lo=r.beta1_ci[0], slope_hi=r.beta1_ci[1],
                   sigma_int=r.sigma_int, sigma_int_lo=r.sigma_int_ci[0], sigma_int_hi=r.sigma_int_ci[1],
                   frac_clipped=r.frac_clipped)
    return row


if __name__ == '__main__':
    names = sorted(os.path.basename(x) for x in glob.glob(f'{PRED_DIR}/*.parquet'))
    if os.environ.get('MAX_FILES'):
        names = names[:int(os.environ['MAX_FILES'])]
    print(f'{len(names)} partitions', flush=True)
    counts, kept, t0 = {}, [], time.time()
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool:
        for i, r in enumerate(pool.imap_unordered(process, names), 1):
            if r is not None:
                for k, v in r[0].items():
                    counts[k] = counts.get(k, 0) + v
                if r[1] is not None:
                    kept.append(r[1])
            if i % 200 == 0:
                print(f'{i}/{len(names)} {time.time() - t0:.0f}s', flush=True)
    kept = pd.concat(kept, ignore_index=True)

    tasks = []
    for i, (lo, hi) in enumerate(R_EDGES):
        for s in SAMPLES:
            d = kept[(kept['bin'] == i) & (kept['sample'] == s)]
            d = d[(d['hi'] > d['lo']) & (d['yhat'] >= d['lo']) & (d['yhat'] <= d['hi'])]
            tasks.append((i, lo, hi, s, counts.get((i, s), 0), d))
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool:
        rows = pool.map(fit_cell, tasks)
    for row in rows:
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print('saved', OUT)
