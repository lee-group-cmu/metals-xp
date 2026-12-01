"""Bias-corrected standard error for the normal-based prediction intervals (paper App. B).

The conditional-variance model is fit on log(e^2 + eps). For Gaussian errors,
E[log e^2] = log(sigma^2) - gamma - ln 2, so exp(prediction) underestimates the
variance by a factor 2 e^gamma (~3.56) and the standard error by its square root.
Every normal-PI quantity (PI bounds, the catalog's `_var`, and the classify_region
gap scale) uses sigma * SE_SCALE. Waldo / conformal / confidence results are invariant
to a constant rescale of sigma, so only those quantities change.
"""
import numpy as np

SE_SCALE = float(np.sqrt(2.0 * np.exp(np.euler_gamma)))  # ~1.887


def corrected_gaussian_prediction_sets(*args, se_scale=SE_SCALE, **kwargs):
    """lf2i's `gaussian_prediction_sets` with the standard error multiplied by `se_scale`.

    Same arguments / return shape (n, 2); each interval is rescaled about its centre,
    i.e. exactly mu +/- z * se_scale * sigma.
    """
    from lf2i.utils.other_methods import gaussian_prediction_sets  # lazy: process_partitions may stub lf2i

    bounds = gaussian_prediction_sets(*args, **kwargs)
    mid = 0.5 * (bounds[:, 0:1] + bounds[:, 1:2])
    half = 0.5 * (bounds[:, 1:2] - bounds[:, 0:1])
    return np.hstack((mid - se_scale * half, mid + se_scale * half))
