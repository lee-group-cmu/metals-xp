"""Linear regression under heteroskedastic, asymmetric measurement uncertainties and intrinsic scatter.

Replaces the residual-only skew-normal parametric bootstrap (`_archive/skew_wls_bootstrap.py`),
which ignored both star-to-star resampling and intrinsic population scatter and so produced artificially small
uncertainties on the fitted slope.

Model. Star i at x_i has latent value theta_i with intrinsic scatter sigma_int^2 = Var(theta_i | x_i) about the
line beta0 + beta1 x_i; we observe a point estimate yhat_i and a (1 - alpha) measurement interval [l_i, u_i].

1. Per-star asymmetric moments (`measurement_moments`). The measurement uncertainty about yhat_i is modelled as
   SN(xi_i, omega_i, gamma_i) whose median is yhat_i and whose alpha/2, 1 - alpha/2 quantiles are l_i, u_i:
     a_i     = [(u_i + l_i)/2 - yhat_i] / (u_i - l_i)
     g(gamma)= {[q_{1-a/2}(gamma) + q_{a/2}(gamma)]/2 - q_{0.5}(gamma)} / [q_{1-a/2}(gamma) - q_{a/2}(gamma)]
     gamma_i = g^{-1}(clip(a_i, -g_max, g_max))        (q_p: quantiles of the standard SN(0, 1, gamma))
     omega_i = (u_i - l_i) / [q_{1-a/2}(gamma_i) - q_{a/2}(gamma_i)],   xi_i = l_i - omega_i q_{a/2}(gamma_i)
   and with delta_i = gamma_i / sqrt(1 + gamma_i^2) the measurement mean and variance are
     mu_i = xi_i + omega_i delta_i sqrt(2/pi),          s2_i = omega_i^2 (1 - 2 delta_i^2 / pi).
   |g| is bounded by g_max ~ 0.105 at 68% coverage, so stars with more asymmetric intervals are clipped (reported).
   `shape='two_piece'` instead uses a two-piece normal with sigma_- = (yhat - l)/z, sigma_+ = (u - yhat)/z
   (requires l <= yhat <= u), as a sensitivity check.
2. Total-variance WLS (`total_variance_wls`). Iterate WLS of mu_i on x_i with weights
   w_i = 1 / (sigma_int^2 + s2_i) and solve sum_i w_i^2 [(mu_i - b0 - b1 x_i)^2 - (sigma_int^2 + s2_i)] = 0 for
   sigma_int^2 >= 0, to convergence (cf. Kelly 2007).
3. Pairs bootstrap (`scatter_wls_bootstrap`). Resample stars (x_i, mu_i, s2_i) with replacement B times, refit
   step 2 and report percentile intervals for (beta0, beta1, sigma_int).
"""
from functools import lru_cache
from typing import NamedTuple, Optional, Union

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.stats import norm

__all__ = ['measurement_moments', 'total_variance_wls', 'scatter_wls_bootstrap', 'ScatterWLSResult']

COV68 = 2 * norm.cdf(1) - 1


@lru_cache(maxsize=8)
def _g_curve(coverage: float, gamma_max: float = 200.0, n_half: int = 4000):
    """g(gamma) on a grid (monotone increasing in gamma), plus the standard quantiles needed downstream."""
    a2 = (1 - coverage) / 2
    gam = np.concatenate([-np.geomspace(1e-4, gamma_max, n_half)[::-1], [0.0], np.geomspace(1e-4, gamma_max, n_half)])
    q_lo = stats.skewnorm.ppf(a2, gam)
    q_hi = stats.skewnorm.ppf(1 - a2, gam)
    q_md = stats.skewnorm.ppf(0.5, gam)
    g = (0.5 * (q_hi + q_lo) - q_md) / (q_hi - q_lo)
    order = np.argsort(g, kind='stable')
    return gam[order], g[order], q_lo[order], q_hi[order]


def measurement_moments(yhat, l, u, coverage: float = COV68, shape: str = 'skewnormal'):
    """Per-star measurement mean mu_i and variance s2_i implied by (yhat_i, [l_i, u_i]) at `coverage`.

    Returns (mu, s2, gamma, clipped) for shape='skewnormal'; gamma is NaN and clipped all False for 'two_piece'.
    """
    yhat, l, u = (np.asarray(v, float) for v in (yhat, l, u))
    if not np.all(u > l):
        raise ValueError('u must be strictly greater than l')
    if shape == 'two_piece':
        if np.any((yhat < l) | (yhat > u)):
            raise ValueError("two_piece needs l <= yhat <= u")
        z = norm.ppf(1 - (1 - coverage) / 2)
        s_m, s_p = (yhat - l) / z, (u - yhat) / z
        mu = yhat + np.sqrt(2 / np.pi) * (s_p - s_m)
        s2 = (1 - 2 / np.pi) * (s_p - s_m) ** 2 + s_m * s_p
        return mu, s2, np.full_like(mu, np.nan), np.zeros(len(mu), bool)
    gam_grid, g_grid, qlo_grid, qhi_grid = _g_curve(float(coverage))
    a = (0.5 * (u + l) - yhat) / (u - l)
    clipped = (a < g_grid[0]) | (a > g_grid[-1])
    a_c = np.clip(a, g_grid[0], g_grid[-1])
    gamma = np.interp(a_c, g_grid, gam_grid)
    q_lo = np.interp(a_c, g_grid, qlo_grid)
    q_hi = np.interp(a_c, g_grid, qhi_grid)
    omega = (u - l) / (q_hi - q_lo)
    xi = l - omega * q_lo
    delta = gamma / np.sqrt(1 + gamma ** 2)
    mu = xi + omega * delta * np.sqrt(2 / np.pi)
    s2 = omega ** 2 * (1 - 2 * delta ** 2 / np.pi)
    return mu, s2, gamma, clipped


def _wls(x, y, w):
    ws = w.sum()
    xb, yb = (w * x).sum() / ws, (w * y).sum() / ws
    xc = x - xb
    b1 = (w * xc * (y - yb)).sum() / (w * xc ** 2).sum()
    return yb - b1 * xb, b1


def _scatter_eq(s, r2, s2):
    v = s + s2
    return np.sum((r2 - v) / v ** 2)


def total_variance_wls(x, mu, s2, sigma_int2_init: Optional[float] = None, tol: float = 1e-8, max_iter: int = 200):
    """Jointly estimate (beta0, beta1, sigma_int^2) by iterated WLS + the weighted moment equation.

    Returns (beta0, beta1, sigma_int2, n_iter)."""
    x, mu, s2 = (np.asarray(v, float) for v in (x, mu, s2))
    s_int = float(np.var(mu)) * 0.5 if sigma_int2_init is None else float(sigma_int2_init)
    b0 = b1 = np.nan
    for it in range(1, max_iter + 1):
        b0_new, b1_new = _wls(x, mu, 1.0 / (s_int + s2))
        r2 = (mu - b0_new - b1_new * x) ** 2
        if _scatter_eq(0.0, r2, s2) <= 0:
            s_new = 0.0
        else:
            hi = max(r2.mean(), 1e-12)
            while _scatter_eq(hi, r2, s2) > 0:
                hi *= 2
            s_new = brentq(_scatter_eq, 0.0, hi, args=(r2, s2), xtol=1e-14)
        done = abs(s_new - s_int) < tol and abs(b1_new - b1) < tol and abs(b0_new - b0) < tol
        b0, b1, s_int = b0_new, b1_new, s_new
        if done:
            break
    return b0, b1, s_int, it


class ScatterWLSResult(NamedTuple):
    beta0: float
    beta1: float
    sigma_int: float
    beta0_ci: np.ndarray
    beta1_ci: np.ndarray
    sigma_int_ci: np.ndarray
    beta0_boot: np.ndarray
    beta1_boot: np.ndarray
    sigma_int_boot: np.ndarray
    mu: np.ndarray
    s2_meas: np.ndarray
    frac_clipped: float
    n: int


def scatter_wls_bootstrap(x, yhat, l, u, coverage: float = COV68, B: int = 1000, ci: float = 95.0,
                          shape: str = 'skewnormal',
                          random_state: Optional[Union[int, np.random.Generator]] = None) -> ScatterWLSResult:
    """Steps 1-3 above: per-star moments, total-variance WLS, pairs bootstrap over stars."""
    x = np.asarray(x, float)
    mu, s2, _, clipped = measurement_moments(yhat, l, u, coverage, shape=shape)
    b0, b1, sint2, _ = total_variance_wls(x, mu, s2)
    rng = np.random.default_rng(random_state)
    n = len(x)
    boot = np.empty((B, 3))
    for b in range(B):
        idx = rng.integers(0, n, n)
        bb0, bb1, bs2, _ = total_variance_wls(x[idx], mu[idx], s2[idx], sigma_int2_init=sint2)
        boot[b] = bb0, bb1, np.sqrt(bs2)
    lo, hi = (100 - ci) / 2, 100 - (100 - ci) / 2
    pct = lambda v: np.percentile(v, [lo, hi])
    return ScatterWLSResult(beta0=b0, beta1=b1, sigma_int=float(np.sqrt(sint2)),
                            beta0_ci=pct(boot[:, 0]), beta1_ci=pct(boot[:, 1]), sigma_int_ci=pct(boot[:, 2]),
                            beta0_boot=boot[:, 0], beta1_boot=boot[:, 1], sigma_int_boot=boot[:, 2],
                            mu=mu, s2_meas=s2, frac_clipped=float(clipped.mean()), n=n)
