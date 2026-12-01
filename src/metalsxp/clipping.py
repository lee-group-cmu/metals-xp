import numpy as np

from lf2i.utils.calibration_diagnostics_inputs import preprocess_predict_quantile_regression


def _raw_critical_value(qr, theta):
    """Critical value of a fitted ScaledQuantileRegressor at `theta`, without its flat clamp."""
    clamp, qr.clamp_extrapolation = qr.clamp_extrapolation, False
    out = qr.predict(preprocess_predict_quantile_regression(
        np.asarray(theta, np.float32).reshape(-1, 1), qr, param_dim=1))
    qr.clamp_extrapolation = clamp
    return np.asarray(out).reshape(-1)


def set_interior_max_clip(qr, grid, dense_lo, dense_hi, theta_train):
    """Set `qr.clamp_lo` / `qr.clamp_hi`, the thetas beyond which the critical-value curve is flat.

    Each side is clipped at its dense edge (1st / 99th percentile of the training theta), unless the
    raw critical value there is below its mean over the training thetas inside [dense_lo, dense_hi].
    Then the clip point moves outward until the raw critical value reaches the largest value attained
    inside [dense_lo, dense_hi] (or, if it never does, the largest value reached before the end of
    `grid`), so the tails never exceed what the interior realizes. `grid` is the sorted theta grid.
    """
    grid, theta_train = np.asarray(grid).reshape(-1), np.asarray(theta_train).reshape(-1)
    crit = _raw_critical_value(qr, grid)
    interior_mean = _raw_critical_value(qr, theta_train[(theta_train >= dense_lo) & (theta_train <= dense_hi)]).mean()
    interior_max = crit[(grid >= dense_lo) & (grid <= dense_hi)].max()

    def clip_point(edge, outward):  # `outward`: grid indices moving away from `edge`
        if np.interp(edge, grid, crit) >= interior_mean or len(outward) == 0:
            return float(edge)
        reached = outward[crit[outward] >= interior_max]
        return float(grid[reached[0]] if len(reached) else grid[outward[np.argmax(crit[outward])]])

    qr.clamp_lo = clip_point(dense_lo, np.where(grid < dense_lo)[0][::-1])
    qr.clamp_hi = clip_point(dense_hi, np.where(grid > dense_hi)[0])
