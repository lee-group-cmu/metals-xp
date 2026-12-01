import numpy as np
from scipy.stats import binom


def coverage_count_test(lower, upper, level):
    """Coverage-count consistency test (table.tex) of H0: theta_1 = ... = theta_N from N
    independent confidence intervals [lower_i, upper_i], each with nominal coverage `level`
    = 1 - alpha. Valid for any N > 1, with no distributional assumptions on the intervals.

    c(theta) = sum_i 1{theta in I_i}; c_max = max_theta c(theta); p = P[Bin(N, level) <= c_max];
    reject H0 if p < alpha.

    Intervals are closed. An interval with a NaN endpoint (empty confidence set) covers no
    theta but still counts toward N. Returns (c_max, p_value, theta_at_cmax) -- compare
    p_value to alpha = 1 - level to decide.
    """
    lower, upper = np.asarray(lower, float).reshape(-1), np.asarray(upper, float).reshape(-1)
    n = len(lower)
    ok = ~(np.isnan(lower) | np.isnan(upper))
    lo, hi = lower[ok], upper[ok]
    if lo.size == 0:
        return 0, float(binom.cdf(0, n, level)), np.nan

    # Sweep the endpoints: +1 at each lower end, -1 just after each upper end. At equal
    # theta the starts sort before the ends (closed intervals), so touching intervals overlap.
    theta = np.concatenate([lo, hi])
    delta = np.concatenate([np.ones(lo.size, int), -np.ones(hi.size, int)])
    order = np.lexsort((-delta, theta))
    counts = np.cumsum(delta[order])
    k = int(np.argmax(counts))
    c_max = int(counts[k])
    return c_max, float(binom.cdf(c_max, n, level)), float(theta[order][k])
