"""The eval / train / calibration split shared by script/1D_intervals.py, the catalog pipeline and the notebooks."""
import numpy as np

N_EVAL = 10_000


def uniform_split(n, n_eval=N_EVAL, train_frac=0.5, random_state=0):
    """Uniformly random eval/train/calibration split over `n` positions (already
    NaN-filtered for the target parameter): peel off `n_eval` positions for eval,
    then split the remainder train_frac / (1 - train_frac) into train / calibration.

    Returns positional indices (eval_pos, train_pos, calib_pos) into 0..n-1.
    """
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(n)
    n_eval = min(n_eval, n)
    eval_pos, rest_pos = perm[:n_eval], perm[n_eval:]
    n_train = int(round(train_frac * len(rest_pos)))
    return eval_pos, rest_pos[:n_train], rest_pos[n_train:]


def eval_positions(n, n_eval=N_EVAL, random_state=0):
    """Only the eval positions of `uniform_split` (independent of train_frac)."""
    return uniform_split(n, n_eval=n_eval, random_state=random_state)[0]


def valid_index(params, pdx):
    """Row indices of `params` with a finite value in column `pdx` (the rows uniform_split is applied to)."""
    return np.flatnonzero(~np.isnan(np.asarray(params)[:, pdx]))
