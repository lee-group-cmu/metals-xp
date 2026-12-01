"""Reduce an LF2I Neyman-inversion region (accepted grid values) to an interval (paper App. B).

`grid_1d` is sorted but NOT uniformly spaced (see grids.build_two_tier_grid), so accepted
values are mapped back to grid indices with searchsorted rather than arithmetic or exact
float equality (lf2i can return float64 copies of a float32 grid).
"""
import numpy as np


def _grid_indices(accepted_values, grid_1d):
    n = len(grid_1d)
    pos = np.clip(np.searchsorted(grid_1d, accepted_values), 0, n - 1)
    # searchsorted gives an insertion point; snap to it or its left neighbour, whichever is closer
    left = np.clip(pos - 1, 0, n - 1)
    use_left = np.abs(grid_1d[left] - accepted_values) <= np.abs(grid_1d[pos] - accepted_values)
    return np.unique(np.where(use_left, left, pos))


def interval_from_region(accepted_values, grid_1d):
    """(lower, upper, is_connected): the hull of the accepted grid points; is_connected is
    False when grid points interior to [lower, upper] were excluded (any hole)."""
    accepted_values = np.asarray(accepted_values).reshape(-1)
    if accepted_values.size == 0:
        return np.nan, np.nan, False  # empty region
    idx = _grid_indices(accepted_values, grid_1d)
    lo_i, hi_i = idx[0], idx[-1]
    return grid_1d[lo_i], grid_1d[hi_i], bool((hi_i - lo_i + 1) == idx.size)


def classify_region(accepted_values, grid_1d, train_lo, train_hi, min_gap_width):
    """(lower, upper, is_connected): same hull as interval_from_region, but is_connected only
    turns False for a gap that (a) overlaps the dense/training range [train_lo, train_hi] and
    (b) is at least `min_gap_width` wide (half the star's bias-corrected 68% normal-PI width),
    so grid/model-resolution artefacts and gaps in the sparse appendage don't count."""
    accepted_values = np.asarray(accepted_values).reshape(-1)
    if accepted_values.size == 0:
        return np.nan, np.nan, False
    idx = _grid_indices(accepted_values, grid_1d)
    lo_i, hi_i = idx[0], idx[-1]
    is_connected = True
    if (hi_i - lo_i + 1) != idx.size:
        for g in np.where(np.diff(idx) > 1)[0]:
            gap_lo, gap_hi = grid_1d[idx[g]], grid_1d[idx[g + 1]]
            if (gap_hi >= train_lo) and (gap_lo <= train_hi) and (gap_hi - gap_lo) >= min_gap_width:
                is_connected = False
                break
    return grid_1d[lo_i], grid_1d[hi_i], is_connected
