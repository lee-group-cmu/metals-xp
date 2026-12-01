"""
Calibration uses LF2I's feed-forward-NN quantile regressor ('nn') rather than the
earlier CatBoost ('cat-gb') one, whose piecewise-constant critical-value curve (in
theta) produced single/double-grid-point "disconnected" artifacts. The CatBoost
version of this script and its outputs are archived under script/archive/catboost/
and shared/src_files/archive/catboost_2026-10-06/. All outputs live in the
1d_assets_dir from config.ini.

Confidence, prediction and split-conformal intervals for the Andrae et al. stellar
parameters, using XGBoost prediction with SqrtWaldo scoring / testing.

About 10,000 objects are peeled off the train set, uniformly drawn, for evaluation;
the remainder is split 50/50 into training and calibration. Waldo fits both the
conditional mean and the conditional variance on the full training split, with no
ensembling and no sample splitting, so the variance is regressed on in-sample
squared residuals.

Calibration uses LF2I's critical-values (quantile regression) mode, with an
independent NN quantile regressor fitted per confidence level. Since that
mode cannot produce intervals directly, the full Neyman-inverted region is reduced
to (min, max) per observation, and a per-observation flag records whether that
reduction bridged a gap in a non-contiguous region.
"""

# Imports
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

from lf2i.inference import LF2I
from lf2i.test_statistics import SqrtWaldo
from lf2i.utils.calibration_diagnostics_inputs import preprocess_predict_quantile_regression
from lf2i.utils.tomographic_binning import tomographic_binning
from lf2i.utils.other_methods import split_conformal_prediction_sets
from lf2i.plot.power_diagnostics import set_size_boxplot

from metalsxp.paths import get_paths
from metalsxp.clipping import set_interior_max_clip
from metalsxp.grids import build_two_tier_grid, APPENDAGE_POINTS_PER_SIDE
from metalsxp.intervals import classify_region
# Normal-based prediction intervals use the log-variance bias-corrected standard error (x sqrt(2 e^gamma)).
from metalsxp.pi import corrected_gaussian_prediction_sets
from metalsxp.splits import uniform_split

# Directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PATHS = get_paths(SCRIPT_DIR)
DATA_DIR = PATHS["data_dir"]
# Everything this run produces or caches (predict_*.pkl, NN calibrate_*.pkl, intervals,
# coverage, sizes, figures) lives here.
ASSETS_DIR = PATHS["1d_assets_dir"]
PREDICT_DIR = ASSETS_DIR
# Diagnostic figures (violin_, lambda_hist_, quantile_calibration_, coverage_and_size_, example_intervals_); the paper figures
# live in figures/paper_ready (see UPDATES.md).
FIGURES_DIR = os.path.join(ASSETS_DIR, "figures", "archive", "diagnostics")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Constants
CONFIDENCE_LEVELS = [2 * norm.cdf(1) - 1, 2 * norm.cdf(2) - 1]  # 1-sigma (~0.6827), 2-sigma (~0.9545)
GRID_SIZE = 5_000
GRID_PERCENTILE_LO = 1.0
GRID_PERCENTILE_HI = 99.0

def level_tag(level):
    """Filename suffix for a given confidence level, so cache/figure files at
    different levels (produced in the same run) don't collide."""
    return f"_{level:.2f}"

METHOD_NAMES = ["prediction", "conformal", "confidence"]
with open(os.path.join(DATA_DIR, "andrae_param_names.pkl"), "rb") as f:
    PARAM_NAMES = pickle.load(f)

# Sample splitting
with open(os.path.join(DATA_DIR, "andrae_train_set.pkl"), "rb") as f:
    test_params_r, test_samples_r = pickle.load(f)
test_params_r = torch.as_tensor(test_params_r, dtype=torch.float)
test_samples_r = torch.as_tensor(test_samples_r, dtype=torch.float)


# Train prediction models
"""
Concerning the details of the XGBoost models themselves, the following Python
code shows how the training was configured:

from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import HistGradientBoostingRegressor

xgboost=HistGradientBoostingRegressor(
    loss = ’least_squares’,
    min_samples_leaf = 20,
    max_depth = 50,
    max_leaf_nodes = 500,
    max_iter = 10000,
    max_bins = 255,
    l2_regularization = 1.0e-9
)

Specifically for training the [M/H] model, we weighted the training examples
with e^{−[M/H]/5} in order to put more emphasis on low-metallicity examples:

Weights=numpy.exp(-MH/5)
modelMH=xgboost.fit(Features, MH, sample_weight=Weights)

The XGBoost models for Teff and log g were configured in exactly the same way
but did not use any weighting during training.
"""
def make_hgbr():
    return HistGradientBoostingRegressor(
        loss="squared_error",
        min_samples_leaf=20,
        max_depth=50,
        max_leaf_nodes=500,
        max_iter=10000,
        max_bins=255,
        l2_regularization=1.0e-9,
    )

def make_waldo():
    return SqrtWaldo(
        estimation_method="prediction",
        estimator=make_hgbr(),
        cond_variance_estimator=make_hgbr(),
        poi_dim=1,
        n_jobs=1,
        cond_variance_epsilon=1e-6,
    )

def waldo_point_predict(waldo, samples):
    """Point (conditional-mean) prediction from a Waldo object."""
    return waldo.estimator.predict(samples)

def waldo_mean_var_estimators(waldo):
    """(conditional_mean_estimator, conditional_variance_estimator) for a Waldo
    instance, usable with gaussian_prediction_sets/split_conformal_prediction_sets.
    Both of those exponentiate the variance estimator's raw predict() output,
    matching Waldo's convention of training it on log-variance."""
    return waldo.estimator, waldo.cond_variance_estimator

def load_or_fit_waldo(pkl_path, param_name, train_params, train_samples):
    try:
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        pass
    waldo = make_waldo()

    # Weighting scheme from Andrae et al. 2023, appendix: down-weights
    # high-metallicity examples to emphasize the low-[M/H] regime.
    sample_weight = (
        np.exp(-np.asarray(train_params).reshape(-1) / 5) if param_name == "m_h" else None
    )
    waldo.estimate(
        parameters=train_params, samples=train_samples, sample_weight=sample_weight,
    )

    with open(pkl_path, "wb") as f:
        pickle.dump(waldo, f)
    return waldo

METHOD_LABELS = {"prediction": "Prediction", "conformal": "Conformal", "confidence": "Confidence"}

def representative_indices(params_1d, n_examples=10):
    """Evenly-spaced indices over the sorted order of `params_1d` (1D)."""
    params_1d = np.asarray(params_1d).reshape(-1)
    order = np.argsort(params_1d)
    pick = np.linspace(0, len(order) - 1, n_examples).round().astype(int)
    return order[pick]

def _add_bin_population_histogram(ax, groups, labels, param_name):
    """Bar plot of the number of observations landing in each tomographic bin,
    aligned to the same bins/labels as the boxplot above it."""
    ax.bar(range(len(groups)), [len(g) for g in groups], color="steelblue")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel(param_name)
    ax.set_ylabel("# obs. per bin")

def _coverage_interval_plot(ax, groups, labels, confidence_level):
    """Per-bin empirical coverage proportion (phat), plotted as a 1-sigma
    (phat +/- sqrt(phat*(1-phat)/n)) error bar against the nominal confidence
    level -- replaces the raw-indicator boxplot."""
    n = np.array([len(g) for g in groups])
    phat = np.array([g.mean() for g in groups])
    se = np.sqrt(phat * (1 - phat) / n)

    x = np.arange(len(groups))
    ax.errorbar(x, phat, yerr=se, fmt="o", color="steelblue", capsize=4,
                label="Empirical coverage ± 1σ")
    ax.axhline(confidence_level, color="red", linestyle="--",
               label=f"Nominal = {confidence_level:.1%}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)

def _fine_binned_empirical_quantile(param_values, stat_values, level, n_bins):
    """Empirical `level`-quantile of `stat_values` within `n_bins` equal-width
    bins of `param_values`. Returns (bin_center, empirical_quantile) arrays,
    one entry per non-empty bin."""
    edges = np.linspace(param_values.min(), param_values.max(), n_bins + 1)
    bin_ids = np.clip(np.digitize(param_values, edges[1:-1], right=False), 0, len(edges) - 2)

    centers, quantiles = [], []
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if not mask.any():
            continue
        centers.append(np.median(param_values[mask]))
        quantiles.append(np.quantile(stat_values[mask], level))
    return np.array(centers), np.array(quantiles)

_SIGMA_LINESTYLES = ["-", "--", "-.", ":"]

def quantile_calibration_diagnostic(
    calibration_model, param_values, test_stat_values, param_name,
    sigma_levels=(1, 2), n_fine_bins=31, n_grid_points=300,
):
    """Fine-resolution comparison of each fitted quantile regressor's predicted
    conditional quantile of the test statistic against its empirical
    counterpart (from fine, equal-width bins of `param_values`), for every
    level in `sigma_levels` (interpreted as two-sided Gaussian sigma, i.e.
    level = 2*Phi(k) - 1) stacked on one axis -- color distinguishes
    predicted vs. empirical, linestyle distinguishes sigma level. A bin
    population histogram sits above, sharing the same x-axis.

    `calibration_model` is LF2I's per-level dict, keyed by f"{level:.2f}"."""
    param_values = np.asarray(param_values).reshape(-1)
    test_stat_values = np.asarray(test_stat_values).reshape(-1)

    edges = np.linspace(param_values.min(), param_values.max(), n_fine_bins + 1)
    bin_counts, _ = np.histogram(param_values, bins=edges)

    grid = np.linspace(param_values.min(), param_values.max(), n_grid_points).reshape(-1, 1)

    fig, (ax_hist, ax_main) = plt.subplots(
        2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [1, 3]}, sharex=True,
    )

    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    ax_hist.bar(bin_centers, bin_counts, width=np.diff(edges), color="steelblue", align="center")
    ax_hist.set_ylabel("# obs. per bin")
    ax_hist.set_title(f"{param_name}: empirical vs. predicted quantile calibration")

    for k, linestyle in zip(sigma_levels, _SIGMA_LINESTYLES):
        level = 2 * norm.cdf(k) - 1
        quantile_regressor = calibration_model.get(f"{level:.2f}")
        if quantile_regressor is None:
            continue

        centers, empirical_quantile = _fine_binned_empirical_quantile(
            param_values, test_stat_values, level, n_fine_bins,
        )
        predicted_quantile = np.asarray(quantile_regressor.predict(
            preprocess_predict_quantile_regression(grid, quantile_regressor, param_dim=1)
        )).reshape(-1)

        ax_main.plot(
            grid.reshape(-1), predicted_quantile, color="crimson", linestyle=linestyle, lw=2,
            label=f"predicted ({k}σ, {level:.1%})",
        )
        ax_main.plot(
            centers, empirical_quantile, color="steelblue", linestyle=linestyle, marker="o",
            label=f"empirical ({k}σ, {level:.1%})",
        )

    ax_main.set_xlabel(param_name)
    ax_main.set_ylabel("test statistic quantile")
    ax_main.set_ylim(bottom=0)
    ax_main.legend()

    fig.tight_layout()
    return fig

predict_train_only = {}
predict_train_and_calibration = {}
calibrate_objects = {}
confidence_intervals = {}
connected = {}
eval_grids = {}
prediction_intervals = {}
conformal_intervals = {}
coverage = {"confidence": {}, "prediction": {}, "conformal": {}}
sizes = {"confidence": {}, "prediction": {}, "conformal": {}}

for pdx, param_name in enumerate(PARAM_NAMES):
    # ── Phase A: level-independent (data split, Waldo, test statistic) ──

    # Uniform eval/train/calibration split for this parameter: drop rows
    # where the target parameter is NaN, peel off ~10,000 uniformly-drawn
    # rows for eval, split the remainder 70/30 into train/calibration.
    valid_idx = torch.nonzero(~torch.isnan(test_params_r[:, pdx])).reshape(-1)
    eval_pos, train_pos, calib_pos = uniform_split(len(valid_idx))
    eval_idx = valid_idx[eval_pos]
    train_idx = valid_idx[train_pos]
    calib_idx = valid_idx[calib_pos]

    avail_params = test_params_r[torch.cat([train_idx, calib_idx]), pdx:pdx+1]
    b_params, b_prime_params = test_params_r[train_idx, pdx:pdx+1], test_params_r[calib_idx, pdx:pdx+1]
    b_samples, b_prime_samples = test_samples_r[train_idx], test_samples_r[calib_idx]
    b_double_prime_params, b_double_prime_samples = test_params_r[eval_idx, pdx:pdx+1], test_samples_r[eval_idx]

    # Train prediction models
    ## Train only: estimator for mean | data and variance | data from train split only
    predict_train_only[param_name] = load_or_fit_waldo(
        os.path.join(PREDICT_DIR, f"predict_{param_name}_train_only.pkl"),
        param_name, b_params, b_samples,
    )

    ## Train + calibration: same estimators, but both train and calibration data used.
    train_and_calib_pkl_path = os.path.join(PREDICT_DIR, f"predict_{param_name}_train_and_calibration.pkl")
    predict_train_and_calibration[param_name] = load_or_fit_waldo(
        train_and_calib_pkl_path,
        param_name, torch.cat([b_params, b_prime_params]), torch.cat([b_samples, b_prime_samples]),
    )

    # Learn confidence distribution
    calibrate_pkl_path = os.path.join(ASSETS_DIR, f"calibrate_{param_name}.pkl")

    param_grid_1d = avail_params.reshape(-1)
    grid_lo, grid_hi = np.percentile(
        param_grid_1d.numpy(), [GRID_PERCENTILE_LO, GRID_PERCENTILE_HI],
    )
    full_lo, full_hi = float(param_grid_1d.min()), float(param_grid_1d.max())
    grid_1d_np = build_two_tier_grid(
        grid_lo, grid_hi, full_lo, full_hi, GRID_SIZE, APPENDAGE_POINTS_PER_SIDE,
    )
    eval_grid = torch.as_tensor(grid_1d_np, dtype=torch.float32).reshape(-1, 1)
    eval_grids[param_name] = eval_grid

    # out of range flag reported
    point_pred = waldo_point_predict(predict_train_only[param_name], b_double_prime_samples)
    out_of_train_range = (point_pred < grid_lo) | (point_pred > grid_hi)
    out_of_train_range_pkl_path = os.path.join(ASSETS_DIR, f"out_of_train_range_{param_name}.pkl")
    if not os.path.exists(out_of_train_range_pkl_path):
        with open(out_of_train_range_pkl_path, "wb") as f:
            pickle.dump(out_of_train_range, f)
        n_oor = int(np.sum(out_of_train_range))
        print(f"[{param_name}] {n_oor:,}/{len(out_of_train_range):,} "
              f"({n_oor / len(out_of_train_range):.2%}) predictions outside train range")

    # Reference scale for classify_region's min_gap_width
    waldo_pc_for_sigma = predict_train_and_calibration[param_name]
    pc_mean_for_sigma, pc_var_for_sigma = waldo_mean_var_estimators(waldo_pc_for_sigma)
    # Bias-corrected sigma68 (same scale as the reported normal PI), so the gap threshold is half the corrected 68% PI width.
    sigma68_bounds = corrected_gaussian_prediction_sets(
        conditional_mean_estimator=pc_mean_for_sigma,
        conditional_variance_estimator=pc_var_for_sigma,
        samples=b_double_prime_samples,
        confidence_level=CONFIDENCE_LEVELS[0],  # ~0.6827, "68%"
        param_dim=1,
    )
    sigma68_width = sigma68_bounds[:, 1] - sigma68_bounds[:, 0]
    min_gap_width = 0.5 * sigma68_width

    # Evaluate Waldo on the calibration data
    waldo = predict_train_only[param_name]
    calib_params, calib_samples = b_prime_params, b_prime_samples
    test_stat_values = np.asarray(waldo.evaluate(
        parameters=calib_params, samples=calib_samples, mode="critical_values",
    ))
    calib_params_np = calib_params.numpy()

    ## Diagnostic: distribution of SqrtWaldo's test statistic (lambda) on the
    ## calibration set
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(test_stat_values, bins=50, color="steelblue")
    ax.set_xlabel("SqrtWaldo test statistic (lambda)")
    ax.set_ylabel("count")
    ax.set_title(
        f"{param_name}: lambda distribution on calibration set\n"
        f"mean={test_stat_values.mean():.3g}, std={test_stat_values.std():.3g}"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, f"lambda_hist_{param_name}.png"))
    plt.close(fig)

    # Load-or-create the LF2I object holding this parameter's calibration models
    try:
        with open(calibrate_pkl_path, "rb") as f:
            lf2i = pickle.load(f)
    except FileNotFoundError:
        lf2i = LF2I(test_statistic=waldo)

    lf2i.train_grid_bounds = (grid_lo, grid_hi)
    lf2i.full_grid_bounds = (full_lo, full_hi)

    n_qr_at_start = len(lf2i.calibration_model)
    calibrate_objects[param_name] = lf2i

    # ── Phase B: level-specific (intervals, coverage/size, figures) ──

    for level in CONFIDENCE_LEVELS:
        tag = level_tag(level)

        # Level-specific: construct confidence intervals at `level`. The quantile
        # regressor for this level is fitted here, on first use, and cached on the
        # LF2I object.
        intervals_pkl_path = os.path.join(ASSETS_DIR, f"confidence_intervals_{param_name}{tag}.pkl")
        connected_pkl_path = os.path.join(ASSETS_DIR, f"connected_{param_name}{tag}.pkl")
        try:
            with open(intervals_pkl_path, "rb") as f:
                confidence_intervals[param_name] = pickle.load(f)
            with open(connected_pkl_path, "rb") as f:
                connected[param_name] = pickle.load(f)
        except FileNotFoundError:
            # region_form='intervals' is available only under p-values calibration
            # (its OAT sweep needs predict_proba, which a quantile regressor does
            # not provide), so take the full Neyman-inverted region and reduce it.
            def infer():
                return lf2i.inference(
                    x=b_double_prime_samples,
                    evaluation_grid=eval_grid,
                    confidence_level=float(level),
                    calibration_method="critical-values",
                    calibration_model="nn",
                    calibration_model_kwargs={
                        "standardize_inputs": True,
                        "hidden_layer_shapes": [64, 64, 64],
                        "epochs": 150,
                        "batch_size": 64,
                        "clamp_lo": float(grid_lo),
                        "clamp_hi": float(grid_hi),
                    },
                    T=(b_params, b_samples),
                    T_prime=(calib_params, calib_samples),
                    region_form="full",
                )

            infer()  # fits the NN QR on first use
            set_interior_max_clip(
                lf2i.calibration_model[f"{level:.2f}"], grid_1d_np, grid_lo, grid_hi, avail_params.numpy(),
            )
            regions = infer()

            grid_1d = eval_grid.numpy().reshape(-1)
            reduced = [
                classify_region(np.asarray(r).reshape(-1), grid_1d, grid_lo, grid_hi, min_gap_width[i])
                for i, r in enumerate(regions)
            ]
            confidence_intervals[param_name] = np.array([[lo, hi] for lo, hi, _ in reduced])
            connected[param_name] = np.array([flag for _, _, flag in reduced])

            n_connected, n_total = int(connected[param_name].sum()), len(connected[param_name])
            print(
                f"[{param_name}] connected: {n_connected:,}/{n_total:,} "
                f"({n_connected / n_total:.1%}) at {level:.2f}"
            )

            with open(intervals_pkl_path, "wb") as f:
                pickle.dump(confidence_intervals[param_name], f)
            with open(connected_pkl_path, "wb") as f:
                pickle.dump(connected[param_name], f)

        # Construct intervals
        coverage_pkl_path = os.path.join(ASSETS_DIR, f"coverage_{param_name}{tag}.pkl")
        sizes_pkl_path = os.path.join(ASSETS_DIR, f"sizes_{param_name}{tag}.pkl")
        prediction_intervals_pkl_path = os.path.join(ASSETS_DIR, f"prediction_intervals_{param_name}{tag}.pkl")
        conformal_intervals_pkl_path = os.path.join(ASSETS_DIR, f"conformal_intervals_{param_name}{tag}.pkl")

        try:
            with open(coverage_pkl_path, "rb") as f:
                coverage_p = pickle.load(f)
            with open(sizes_pkl_path, "rb") as f:
                sizes_p = pickle.load(f)
            with open(prediction_intervals_pkl_path, "rb") as f:
                prediction_intervals[param_name] = pickle.load(f)
            with open(conformal_intervals_pkl_path, "rb") as f:
                conformal_intervals[param_name] = pickle.load(f)
            for method in METHOD_NAMES:
                coverage[method][param_name] = coverage_p[method]
                sizes[method][param_name] = sizes_p[method]
        except FileNotFoundError:
            true_param = b_double_prime_params.numpy().reshape(-1)

            waldo_pc = predict_train_and_calibration[param_name]
            pc_mean_estimator, pc_var_estimator = waldo_mean_var_estimators(waldo_pc)
            pred_bounds = corrected_gaussian_prediction_sets(
                conditional_mean_estimator=pc_mean_estimator,
                conditional_variance_estimator=pc_var_estimator,
                samples=b_double_prime_samples,
                confidence_level=level,
                param_dim=1,
            )
            prediction_intervals[param_name] = pred_bounds

            ### Coverage
            coverage["prediction"][param_name] = (
                (true_param >= pred_bounds[:, 0]) & (true_param <= pred_bounds[:, 1])
            )

            ### Size
            sizes["prediction"][param_name] = pred_bounds[:, 1] - pred_bounds[:, 0]

            ## Confidence intervals
            conf_bounds = np.asarray(confidence_intervals[param_name]).reshape(-1, 2)

            # Empty regions stay NaN (no fallback): coverage is False, size NaN,
            # connected False for these stars.
            n_empty = int(np.isnan(conf_bounds).any(axis=1).sum())
            if n_empty > 0:
                print(f"[{param_name}] {n_empty:,}/{len(conf_bounds):,} empty regions at "
                      f"{level:.2f} (left as NaN)")

            ### Coverage
            coverage["confidence"][param_name] = (
                (true_param >= conf_bounds[:, 0]) & (true_param <= conf_bounds[:, 1])
            )

            ### Size
            sizes["confidence"][param_name] = conf_bounds[:, 1] - conf_bounds[:, 0]

            ## Split conformal prediction intervals
            waldo_to = predict_train_only[param_name]
            to_mean_estimator, to_var_estimator = waldo_mean_var_estimators(waldo_to)
            conf_bounds = split_conformal_prediction_sets(
                conditional_mean_estimator=to_mean_estimator,
                conditional_variance_estimator=to_var_estimator,
                samples=b_double_prime_samples,
                param_grid=eval_grids[param_name],
                confidence_level=level,
                param_dim=1,
                T_prime=(b_prime_params, b_prime_samples),
            )
            conformal_intervals[param_name] = conf_bounds

            ### Coverage
            coverage["conformal"][param_name] = (
                (true_param >= conf_bounds[:, 0]) & (true_param <= conf_bounds[:, 1])
            )

            ### Size
            sizes["conformal"][param_name] = conf_bounds[:, 1] - conf_bounds[:, 0]

            with open(coverage_pkl_path, "wb") as f:
                pickle.dump({m: coverage[m][param_name] for m in METHOD_NAMES}, f)
            with open(sizes_pkl_path, "wb") as f:
                pickle.dump({m: sizes[m][param_name] for m in METHOD_NAMES}, f)
            with open(prediction_intervals_pkl_path, "wb") as f:
                pickle.dump(prediction_intervals[param_name], f)
            with open(conformal_intervals_pkl_path, "wb") as f:
                pickle.dump(conformal_intervals[param_name], f)

        # Plots
        ## i. Paired violin plots of size and coverage
        fig, (ax_size, ax_cov) = plt.subplots(1, 2, figsize=(10, 4))

        ax_size.violinplot(
            [
                sizes["confidence"][param_name][~np.isnan(sizes["confidence"][param_name])],
                sizes["prediction"][param_name][~np.isnan(sizes["prediction"][param_name])],
                sizes["conformal"][param_name][~np.isnan(sizes["conformal"][param_name])]
            ],
            showmeans=True,
            showmedians=True
        )
        ax_size.set_xticks([1, 2, 3])
        ax_size.set_xticklabels(["Confidence", "Prediction", "Conformal"])
        ax_size.set_ylabel("Interval size")
        ax_size.set_title(f"{param_name}: interval size")

        ax_cov.violinplot(
            [
                coverage["confidence"][param_name].astype(float),
                coverage["prediction"][param_name].astype(float),
                coverage["conformal"][param_name].astype(float),
            ],
            showmeans=True,
            showmedians=True
        )
        ax_cov.axhline(level, color="grey", linestyle="--", label=f"target = {level}")
        ax_cov.set_xticks([1, 2, 3])
        ax_cov.set_xticklabels(["Confidence", "Prediction", "Conformal"])
        ax_cov.set_ylabel("Coverage indicator")
        ax_cov.set_title(f"{param_name}: coverage")
        ax_cov.legend()

        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, f"violin_{param_name}{tag}.png"))
        plt.close(fig)

        ## ii. Example intervals from all methods
        true_param = b_double_prime_params.numpy().reshape(-1)
        idx = representative_indices(true_param, n_examples=10)

        conf_bounds = np.asarray(confidence_intervals[param_name]).reshape(-1, 2)
        pred_bounds = prediction_intervals[param_name]
        conformal_bounds = conformal_intervals[param_name]

        # Point predictions, from the same conditional-mean estimator each method's
        # intervals are built on top of. Confidence and conformal intervals need not
        # be centered on this point; prediction intervals are, by construction.
        conf_point = waldo_point_predict(predict_train_only[param_name], b_double_prime_samples)
        pred_point = waldo_point_predict(predict_train_and_calibration[param_name], b_double_prime_samples)
        conformal_point = waldo_point_predict(predict_train_only[param_name], b_double_prime_samples)

        def _asymmetric_xerr(point, bounds):
            # matplotlib errorbar requires non-negative xerr; clip in case the point
            # prediction falls outside its own interval (possible for LF2I/conformal
            # regions, which aren't guaranteed to be centered on the point estimate).
            return [
                np.clip(point - bounds[:, 0], 0, None),
                np.clip(bounds[:, 1] - point, 0, None),
            ]

        fig, ax = plt.subplots(figsize=(6, 8))
        y = np.arange(len(idx))
        ax.errorbar(
            conf_point[idx], y - 0.2,
            xerr=_asymmetric_xerr(conf_point[idx], conf_bounds[idx]),
            fmt="o", color="mediumseagreen", label="Confidence",
        )
        ax.errorbar(
            pred_point[idx], y,
            xerr=_asymmetric_xerr(pred_point[idx], pred_bounds[idx]),
            fmt="o", color="royalblue", label="Prediction",
        )
        ax.errorbar(
            conformal_point[idx], y + 0.2,
            xerr=_asymmetric_xerr(conformal_point[idx], conformal_bounds[idx]),
            fmt="o", color="darkorange", label="Conformal",
        )
        ax.scatter(true_param[idx], y, marker="x", color="black", label="True", zorder=5)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{v:.2f}" for v in true_param[idx]])
        ax.set_xlabel(param_name)
        ax.set_ylabel("True value (example)")
        ax.set_title(f"{param_name}: example intervals")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, f"example_intervals_{param_name}{tag}.png"))
        plt.close(fig)

        ## iii. POI-binned coverage/size summary statistics.
        param_range = param_grid_1d.max() - param_grid_1d.min()

        fig, axes = plt.subplots(3, len(METHOD_NAMES), gridspec_kw={'height_ratios': [3, 3, 1]}, figsize=(15, 10))
        for mdx, method in enumerate(METHOD_NAMES):
            groups, labels = tomographic_binning(
                parameter_grid=b_double_prime_params,
                response_variable=coverage[method][param_name].astype(float),
                n_bins=5
            )
            _coverage_interval_plot(axes[0, mdx], groups, labels, level)
            axes[0, mdx].set_title(METHOD_LABELS[method])

            valid_mask = ~np.isnan(sizes[method][param_name])
            groups, labels = tomographic_binning(
                parameter_grid=b_double_prime_params[valid_mask],
                response_variable=sizes[method][param_name][valid_mask] / param_range,
                n_bins=5
            )
            set_size_boxplot(
                set_sizes=groups,
                labels=None,
                ax=axes[1, mdx],
            )
            axes[1, mdx].set_title(METHOD_LABELS[method])
            axes[1, mdx].set_ylim(0, 1.2)

            _add_bin_population_histogram(axes[2, mdx], groups, labels, param_name)

        # Find the global min and max Y limits across all axes
        ymin = min(ax.get_ylim()[0] for ax in axes[1, :])
        ymax = max(ax.get_ylim()[1] for ax in axes[1, :])

        # Apply the unified limits to every axis
        for ax in axes[1, :]:
            ax.set_ylim(ymin, ymax)

        fig.suptitle(f"{param_name}: coverage and size across bins", fontsize=16)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, f"coverage_and_size_{param_name}{tag}.png"))
        plt.close(fig)

    # ── Phase C: per-parameter wrap-up, after every level ──

    qr_keys = sorted(lf2i.calibration_model)
    if not qr_keys:
        # Every level was served from cache, so inference() never ran and no
        # quantile regressor was fitted this pass.
        print(f"[{param_name}] all intervals loaded from cache; no QR fitted this run.")
        continue

    # Direct check that calibration produced one independently-fitted quantile
    # regressor per level rather than a single multi-quantile model. Only the
    # levels whose intervals were actually computed this pass appear in qr_keys
    # -- a resumed job legitimately has fewer -- so this does not require the
    # full set, just that every key present is level-specific and distinct.
    assert "multiple_levels" not in qr_keys, (
        f"[{param_name}] calibration used one multi-quantile model instead of "
        f"independent per-level QRs: {qr_keys}"
    )
    assert len({id(m) for m in lf2i.calibration_model.values()}) == len(qr_keys), (
        f"[{param_name}] confidence levels are sharing a single fitted QR: {qr_keys}"
    )

    # Re-save
    with open(calibrate_pkl_path, "wb") as f:
        pickle.dump(lf2i, f)

    ## Diagnostic: fine-resolution empirical vs. predicted quantile calibration at
    ## the 1-sigma and 2-sigma levels, on the calibration set the QRs were fit on.
    fig = quantile_calibration_diagnostic(
        lf2i.calibration_model, calib_params_np, test_stat_values, param_name,
    )
    fig.savefig(os.path.join(FIGURES_DIR, f"quantile_calibration_{param_name}.png"))
    plt.close(fig)
