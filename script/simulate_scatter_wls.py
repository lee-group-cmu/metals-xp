"""Simulation check for metalsxp.scatter_wls_bootstrap (Appendix D method).

Truth: theta_i = b0 + b1 x_i + N(0, sigma_int^2). Each star's measurement distribution is a skew-normal
SN(xi_i, omega_i, gamma_i) with mean theta_i + eta_i, eta_i a zero-mean draw from that same (centred) law; the
catalog-style summaries are its median (yhat_i) and 68% quantiles (l_i, u_i). We check bias of (b1, sigma_int)
and the coverage of the 95% pairs-bootstrap interval for b1 over N_SIM simulated catalogs.
Output: {data_dir}/scatter_wls_simulation.txt
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from metalsxp.paths import get_paths  # noqa: E402
from metalsxp.scatter_wls_bootstrap import COV68, scatter_wls_bootstrap  # noqa: E402

N_SIM = int(os.environ.get('N_SIM', 200))
N_STAR = int(os.environ.get('N_STAR', 3000))
B = int(os.environ.get('B', 500))
B0, B1, SIG_INT = -0.1, -0.2, 0.2
OUT = os.environ.get('OUT', f"{get_paths(os.path.dirname(os.path.abspath(__file__)))['data_dir']}/scatter_wls_simulation.txt")


def one(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 3, N_STAR)
    theta = B0 + B1 * x + rng.normal(0, SIG_INT, N_STAR)
    gamma = rng.uniform(-3, 3, N_STAR)
    omega = rng.uniform(0.05, 0.4, N_STAR)
    d0 = stats.skewnorm(gamma, 0, omega)
    eta = d0.rvs(random_state=rng) - d0.mean()           # zero-mean, skewed measurement error
    xi = theta + eta - d0.mean()                          # SN with mean theta + eta
    d = stats.skewnorm(gamma, xi, omega)
    a2 = (1 - COV68) / 2
    r = scatter_wls_bootstrap(x, d.median(), d.ppf(a2), d.ppf(1 - a2), B=B, random_state=seed)
    return r.beta1, r.beta1_ci[0], r.beta1_ci[1], r.sigma_int, r.sigma_int_ci[0], r.sigma_int_ci[1]


if __name__ == '__main__':
    t0 = time.time()
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 4))) as pool:
        res = np.array(pool.map(one, range(N_SIM)))
    b1, lo, hi, s, slo, shi = res.T
    lines = [
        f'N_SIM={N_SIM} N_STAR={N_STAR} B={B} truth b1={B1} sigma_int={SIG_INT}  ({time.time() - t0:.0f}s)',
        f'b1: mean {b1.mean():+.4f} (bias {b1.mean() - B1:+.4f}), sd {b1.std():.4f}, '
        f'mean 95% CI half-width {np.mean(hi - lo) / 2:.4f}, coverage {np.mean((lo <= B1) & (B1 <= hi)):.3f}',
        f'sigma_int: mean {s.mean():.4f} (bias {s.mean() - SIG_INT:+.4f}), '
        f'coverage {np.mean((slo <= SIG_INT) & (SIG_INT <= shi)):.3f}',
    ]
    open(OUT, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
