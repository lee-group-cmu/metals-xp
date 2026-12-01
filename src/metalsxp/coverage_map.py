import numpy as np

N_BINS = 10
MIN_BIN_COUNT = 199

# Round, hand-chosen edges (ten equal-width bins each) for the local-coverage figures / coverage
# maps. Each lower edge is above the 200th-smallest and each upper edge below the 201st-largest
# validation true value, so both tail bins keep >= 200 stars.
ROUND_BIN_EDGES = {
    "m_h": np.round(np.linspace(-1.0, 0.0, 11), 10),
    "log_g": np.round(np.linspace(1.5, 4.5, 11), 10),
    "t_eff": np.round(np.linspace(4000.0, 6000.0, 11), 10),
}


def bin_edges(theta, n_bins=N_BINS, min_bin_count=MIN_BIN_COUNT, percentile_range=(10, 90), hi_at_max=False, param=None):
    """Equal-width bin edges spanning [lo, hi], where (lo, hi) are the `min_bin_count`-th
    smallest / largest values of `theta` (or its `percentile_range` percentiles if
    `min_bin_count` is None). These are the edges of the 1D local-coverage figures. If `hi_at_max`,
    the upper edge is instead max(theta), so there is no high-tail bin and the equal-width bins
    run from the lower edge to the maximum. If `param` has an entry in ROUND_BIN_EDGES those round
    edges are returned instead."""
    if param in ROUND_BIN_EDGES:
        return ROUND_BIN_EDGES[param].copy()
    theta = np.asarray(theta, float).reshape(-1)
    theta = theta[~np.isnan(theta)]
    if min_bin_count is not None:
        # lo: the (min_bin_count+1)-th smallest value -> `min_bin_count + 1` stars at or below it;
        # hi: the (min_bin_count+2)-th largest value -> `min_bin_count + 1` stars strictly above it.
        # Both tail bins therefore hold min_bin_count + 1 stars (200 for min_bin_count=199).
        lo = np.partition(theta, min_bin_count)[min_bin_count]
        hi = np.partition(theta, -(min_bin_count + 2))[-(min_bin_count + 2)]
    else:
        lo, hi = np.percentile(theta, percentile_range)
    if hi_at_max:
        hi = theta.max()
    return np.linspace(lo, hi, n_bins + 1)


def assign_bins(theta, edges):
    """Bin index in 0..n_bins+1 for each value of `theta`, where `edges` has n_bins+1 entries.
    Bin 0 is the low tail (theta <= edges[0]), bins 1..n_bins are the equal-width bins
    (edges[b-1], edges[b]], and bin n_bins+1 is the high tail (theta > edges[-1]). Out-of-range
    values therefore land in the two tail (edge) bins. NaN -> -1."""
    theta = np.asarray(theta, float)
    return np.where(np.isnan(theta), -1, np.digitize(theta, edges, right=True))


def build_coverage_map(theta_true, covered, n_bins=N_BINS, min_bin_count=MIN_BIN_COUNT, param=None):
    """Map theta -> coverage proportion in the tomographic bin containing theta, from
    validation data: `theta_true` (true values) and `covered` (0/1 coverage indicators).
    Stars beyond the edges (about `min_bin_count` per side) form a low-tail and a high-tail bin,
    so the map has n_bins + 2 entries."""
    theta_true = np.asarray(theta_true, float).reshape(-1)
    covered = np.asarray(covered, float).reshape(-1)
    edges = bin_edges(theta_true, n_bins, min_bin_count, param=param)
    n_bins = len(edges) - 1
    idx = assign_bins(theta_true, edges)
    counts = np.bincount(idx[idx >= 0], minlength=n_bins + 2)
    coverage = np.bincount(idx[idx >= 0], weights=covered[idx >= 0], minlength=n_bins + 2) / np.maximum(counts, 1)
    se = np.sqrt(coverage * (1 - coverage) / np.maximum(counts, 1))
    return {"edges": edges, "coverage": coverage, "counts": counts, "se": se}


def apply_coverage_map(coverage_map, theta):
    """Estimated coverage at each `theta` (e.g. point predictions); out-of-range values use
    the tail (edge) bins, NaN -> NaN."""
    idx = assign_bins(theta, coverage_map["edges"])
    return np.where(idx >= 0, coverage_map["coverage"][np.maximum(idx, 0)], np.nan)
