import numpy as np

# Default sparse-appendage resolution shared by script/1D_intervals.py, script/process_partitions.py and the
# notebooks, which all reconstruct the identical evaluation grid from a
# calibrate_{param}.pkl's stored train_grid_bounds/full_grid_bounds -- single source
# of truth, not duplicated-by-convention across files.
APPENDAGE_POINTS_PER_SIDE = 500


def build_two_tier_grid(dense_lo, dense_hi, full_lo, full_hi, n_dense, n_appendage_per_side=APPENDAGE_POINTS_PER_SIDE):
    """Dense grid over [dense_lo, dense_hi] (n_dense points) plus a sparser appendage
    on each side reaching out to [full_lo, full_hi] (n_appendage_per_side points per
    side), so a star whose own estimate lands outside the dense/training region still
    has a searchable (if coarser) grid to find acceptance on, rather than an
    unconditionally empty region. An appendage side is omitted where the full range
    doesn't actually extend past the dense bound there. Returns a sorted 1D array
    (non-uniform spacing -- callers must never assume a fixed step; use actual grid
    values for any length/width computation)."""
    pieces = [np.linspace(dense_lo, dense_hi, n_dense)]
    if full_lo < dense_lo:
        pieces.insert(0, np.linspace(full_lo, dense_lo, n_appendage_per_side, endpoint=False))
    if full_hi > dense_hi:
        pieces.append(np.linspace(dense_hi, full_hi, n_appendage_per_side + 1)[1:])
    return np.concatenate(pieces)
