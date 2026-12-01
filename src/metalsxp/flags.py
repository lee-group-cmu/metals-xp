"""Catalog quality flags restricted to the released parameters.

The catalog release (and the paper) covers only t_eff, log_g and m_h. Bit 6 (PREDICTED_OOD) is therefore set when
any of THESE parameters' point estimates lies outside the dense training range; the full pipeline output also had the
other four parameters (fe_h, alpha_m, log_dist, age) contributing to it.
"""
import numpy as np

RELEASE_PARAMS = ('t_eff', 'log_g', 'm_h')
PREDICTED_OOD_BIT = 6
OOD_COLS = [f'{p}_out_of_train_range' for p in RELEASE_PARAMS]
PREDICTED_OOD_RULE = ('at least one of the t_eff, log_g, m_h CI-center point estimates outside the dense training range '
                      '([p1, p99] of the train+calib labels; interval relies on the flat extrapolated critical value)')


def release_quality_flags(quality_flags, out_of_train_range):
    """`quality_flags` with bit 6 recomputed from the released parameters.

    out_of_train_range: (n, 3) boolean array (or DataFrame) of the OOD_COLS columns, in RELEASE_PARAMS order.
    """
    q = np.asarray(quality_flags).astype(np.uint32)
    ood = np.asarray(out_of_train_range, dtype=bool).any(axis=1)
    bit = np.uint32(1 << PREDICTED_OOD_BIT)
    return (q & ~bit) | np.where(ood, bit, np.uint32(0))
