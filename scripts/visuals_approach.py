# %% [markdown]
# # STAMPS Workshop Poster Figures

# %% [markdown]
# ---
# # Section 1 — Global Plot Parameters

# %%
import matplotlib as mpl

# ── Figure sizes (width, height) in inches ────────────────────────────────────
FIG_SIZE_SPECTRUM    = (9.0, 6.0)   # single spectrum panel
FIG_SIZE_DIST_1COL   = (4.5, 4.0)   # single-param distribution
FIG_SIZE_DIST_2COL   = (9.0, 6.0)   # log g vs T_eff 2D KDE
FIG_SIZE_PAIRPLOT    = (7.0, 7.0)   # NxN pairplot (both settings share)
FIG_SIZE_1D_PANEL    = (3.8, 3.5)   # single param 1D CD / interval panel
FIG_SIZE_INTERVALS   = (7.0, 4.0)   # combined interval summary
FIG_SIZE_COV_1D      = (11.0, 3.8)  # 1D coverage row (N params wide)
FIG_SIZE_COV_2D      = (6.5, 5.5)   # 2D coverage pairplot

# ── Fonts ─────────────────────────────────────────────────────────────────────
FONT_FAMILY          = 'sans-serif'
FONT_SIZE_TITLE      = 15
FONT_SIZE_LABEL      = 13
FONT_SIZE_TICK       = 11
FONT_SIZE_LEGEND     = 10
FONT_SIZE_ANNOT      = 9
FONT_SIZE_SUPTITLE   = 16

# ── Colors ────────────────────────────────────────────────────────────────────
COLOR_S1             = '#2166ac'    # no-selection-bias  (LF2I)
COLOR_S2             = '#4dac26'    # selection-bias     (LF2I)
COLOR_HPD            = '#d7191c'    # HPD / posterior
COLOR_TRUTH          = "yellow"    # truth star marker
COLOR_FOCAL          = '#2166ac'    # focal point marker
COLOR_TRAIN_BG       = '#888888'    # training data background
COLOR_BIAS_OVERLAY   = '#e6a817'    # selection-bias data overlay
COLOR_THRESHOLD      = 'black'      # confidence threshold line
COLOR_NOMINAL        = 'black'      # nominal coverage line
COLOR_SPECTRUM       = '#2166ac'    # spectrum trace

# ── Alphas ────────────────────────────────────────────────────────────────────
ALPHA_BG             = 0.18        # training background scatter / fill
ALPHA_REGION         = 0.40        # confidence/HPD region fill
ALPHA_KDE_FILL       = 0.33        # KDE contour fill
ALPHA_SCATTER_PTS    = 0.40        # OAT / HPD scatter points
ALPHA_OVERLAY        = 0.55        # bias overlay KDE

# ── Markers ───────────────────────────────────────────────────────────────────
MARKER_TRUTH         = 'o'
MARKER_FOCAL         = '*'
MARKER_SIZE_LG       = 260         # truth / focal in pairplots
MARKER_SIZE_SM       = 160         # smaller contexts
MARKER_EW            = 0.25         # edge-width of star markers

# ── Lines ─────────────────────────────────────────────────────────────────────
LW_CURVE             = 2.2         # main curve
LW_REF               = 1.4         # reference / threshold line
LW_SPINE             = 0.9
LS_THRESHOLD         = '--'
LS_TRUTH             = '--'
LS_FOCAL             = ':'

# ── Scatter point size in pairplot off-diagonal ───────────────────────────────
SCATTER_S            = 3

# ── KDE settings ──────────────────────────────────────────────────────────────
KDE_LEVELS           = 20
KDE_THRESH           = 0.01
KDE_THRESH_BIAS      = 0.025
KDE_CMAP_TRAIN       = 'Greys'
KDE_CMAP_S1          = 'Blues'
KDE_CMAP_S2          = 'Greens'
KDE_CMAP_BIAS        = 'YlOrBr'

# ── Coverage colormap ─────────────────────────────────────────────────────────
COV_CMAP             = 'RdYlGn'
COV_VMIN             = 0.0
COV_VMAX             = 1.0

# ── Smoothing window for 1D coverage curves (fraction of sorted array) ────────
COV_SMOOTH_FRAC      = 1 / 60

# ── Save settings ─────────────────────────────────────────────────────────────
SAVE_FIGS            = True
FIG_DPI              = 250
FIG_FORMAT           = 'pdf'       # 'pdf' | 'png' | 'svg'
FIG_DIR              = '../results/figures/results_update_may15_v1'

# ── Apply rcParams ────────────────────────────────────────────────────────────
mpl.rcParams.update({
    'font.family':          FONT_FAMILY,
    'font.size':            FONT_SIZE_LABEL,
    'axes.titlesize':       FONT_SIZE_TITLE,
    'axes.labelsize':       FONT_SIZE_LABEL,
    'xtick.labelsize':      FONT_SIZE_TICK,
    'ytick.labelsize':      FONT_SIZE_TICK,
    'legend.fontsize':      FONT_SIZE_LEGEND,
    'figure.dpi':           120,
    'axes.spines.top':      False,
    'axes.spines.right':    False,
    'axes.linewidth':       LW_SPINE,
    'xtick.major.width':    LW_SPINE,
    'ytick.major.width':    LW_SPINE,
    'xtick.minor.visible':  False,
    'ytick.minor.visible':  False,
    'lines.linewidth':      LW_CURVE,
    'savefig.dpi':          FIG_DPI,
    'savefig.bbox':         'tight',
    'savefig.format':       FIG_FORMAT,
    'pdf.fonttype':         42,
    'ps.fonttype':          42,
})

# %% [markdown]
# ---
# # Section 2 — Settings
# Star selection, checkpoint paths, shared inference config.

# %%
# ── Star selection ─────────────────────────────────────────────────────────────
USE_GAIA_TARGET  = True
STAR_IDX         = 9                       # 0-indexed into heldout diagnostic stars
TARGET_GAIA_ID   = 4660210013529490176     # Sun-like star

# ── Shared inference config ────────────────────────────────────────────────────
FEATURES         = ['LOGG', 'TEFF', 'FE_H']
PARAM_NAMES      = [r'log $g$', r'$T_{\rm eff}$', r'[Fe/H]']
PARAM_DIM        = 3
DATA_PATH        = '../data/xp_apogee_cat.h5'
SEED             = 42
TRAIN_FRAC       = 0.50
CALIB_FRAC       = 0.2
DIAG_FRAC        = 0.3
CONFIDENCE_LEVEL = 0.90
INTERVAL_TYPE    = 'oat'          # 'oat' | 'projection'
N_POST_SAMPLES   = 10_000         # posterior samples for HPD region
N_HPD_DIAG       = 5_000          # stars for HPD coverage diagnostics
N_HPD_SAMP       = 1_000          # posterior samples per diagnostic star
TRAIN_BG_SUB     = 5_000          # training background subsample for pairplots

# ── Evaluation grid (alpha-shape) ────────────────────────────────────────────
EVAL_GRID_SIZE   = 100_000
ALPHA_OVERSAMPLE = 75
ALPHA_SHAPE      = 2

# ── Setting 1: No Selection Bias ──────────────────────────────────────────────
S1_LABEL     = 'No Selection Bias'
S1_COLOR     = COLOR_S1
S1_NPE_CKPT  = '../data/runs/no_selection_bias_weighted_v20_3PARAMS/no_selection_bias_weighted_v20_3PARAMS_npe.pkl'
S1_CALIB_CKPT= '../data/runs/no_selection_bias_weighted_v20_3PARAMS/no_selection_bias_weighted_v20_3PARAMS_calib.pkl'
S1_INF_CKPT  = '../data/runs/no_selection_bias_weighted_v20_3PARAMS/no_selection_bias_weighted_v20_3PARAMS_inference.pkl'
S1_DIAG_CKPT = '../data/runs/no_selection_bias_weighted_v20_3PARAMS/no_selection_bias_weighted_v20_3PARAMS_diag.pkl'

# ── Setting 2: Selection Bias ─────────────────────────────────────────────────
S2_LABEL     = 'Selection Bias'
S2_COLOR     = COLOR_S2
S2_NPE_CKPT  = '../data/runs/selection_bias_weighted_v20_3PARAMS/selection_bias_weighted_v20_3PARAMS_npe.pkl'
S2_CALIB_CKPT= '../data/runs/selection_bias_weighted_v20_3PARAMS/selection_bias_weighted_v20_3PARAMS_calib.pkl'
S2_INF_CKPT  = '../data/runs/selection_bias_weighted_v20_3PARAMS/selection_bias_weighted_v20_3PARAMS_inference.pkl'
S2_DIAG_CKPT = '../data/runs/selection_bias_weighted_v20_3PARAMS/selection_bias_weighted_v20_3PARAMS_diag.pkl'

# %% [markdown]
# ---
# # Section 3 — Imports & Helpers

# %%
import os
import pickle
import warnings
import itertools
warnings.filterwarnings('ignore')

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.lines as mlines
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns
import alphashape
from scipy.stats import gaussian_kde
from scipy.ndimage import uniform_filter1d
from astropy import table
from sklearn.model_selection import train_test_split

from gaiaxpy.core.config import load_xpmerge_from_xml, load_xpsampling_from_xml

from lf2i.inference import LF2I
from lf2i.test_statistics.posterior import Posterior
from lf2i.plot.parameter_regions import (
    plot_parameter_intervals,
    plot_confidence_distributions_1D,
)
from lf2i.plot.coverage_diagnostics import coverage_probability_plot, coverage_pairplot
from lf2i.diagnostics.coverage_probability import estimate_coverage_proba

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {DEVICE}')

# %%
def load_ckpt(path):
    print(f'  Loading: {path}')
    with open(path, 'rb') as fh:
        return pickle.load(fh)

def savefig(name, subdir=''):
    if SAVE_FIGS:
        d = os.path.join(FIG_DIR, subdir) if subdir else FIG_DIR
        os.makedirs(d, exist_ok=True)
        plt.savefig(os.path.join(d, name))
        print(f'  Saved → {os.path.join(d, name)}')

def bitmask_boolean(bitmask, target_bit):
    target_bit = np.sum(2 ** np.array(target_bit))
    bitmask = np.atleast_2d(bitmask)
    out = np.zeros(bitmask.shape, dtype=bool)
    out[(bitmask & target_bit) != 0] = True
    return out

def good_mask(raw):
    bp_rp = raw['GAIAEDR3_PHOT_BP_MEAN_MAG'] - raw['GAIAEDR3_PHOT_RP_MEAN_MAG']
    return (
        (raw['TEFF'] / raw['TEFF_ERR'] > 20)
        & (raw['LOGG_ERR'] < 0.4)
        & (raw['M_H_ERR']  < 0.2)
        & ((bp_rp > 0) & (bp_rp < 4))
        & (raw['GAIAEDR3_PHOT_G_MEAN_MAG'] > 6)
        & (raw['GAIAEDR3_PHOT_G_MEAN_MAG'] < 17.5)
        & (raw['STARFLAG'] == 0)
        & (~bitmask_boolean(raw['ASPCAPFLAG'], [2, 3])[0])
    )

def pristine_mask(raw):
    """Stricter quality cuts representing selection-biased training data."""
    bp_rp = raw['GAIAEDR3_PHOT_BP_MEAN_MAG'] - raw['GAIAEDR3_PHOT_RP_MEAN_MAG']
    return (
        (raw['TEFF'] / raw['TEFF_ERR'] > 50)
        & (raw['LOGG_ERR'] < 0.15)
        & (raw['M_H_ERR']  < 0.08)
        & ((bp_rp > 0) & (bp_rp < 4))
        & (raw['GAIAEDR3_PHOT_G_MEAN_MAG'] > 6)
        & (raw['GAIAEDR3_PHOT_G_MEAN_MAG'] < 17.5)
        & (raw['STARFLAG'] == 0)
        & (~bitmask_boolean(raw['ASPCAPFLAG'], [2, 3])[0])
    )

def reconstruct_lf2i(npe_ckpt, cal_ckpt, conf_level, device):
    """Rebuild LF2I from checkpoint dicts."""
    posterior = npe_ckpt['posterior']
    ts = Posterior(poi_dim=PARAM_DIM, estimator=npe_ckpt['inference'], n_jobs=1)
    ts.estimator = posterior
    ts._estimator_trained['posterior'] = True
    model = LF2I(test_statistic=ts)
    calib_est = cal_ckpt['calib_estimator']
    _dev = torch.device(device)
    if calib_est.beta_net_ is not None:
        calib_est.beta_net_.to(_dev)
    calib_est.device = _dev
    key = f'{conf_level:.2f}'
    model.calibration_model[key]  = calib_est
    model.parameters_calib        = torch.tensor(cal_ckpt['theta_calib'], dtype=torch.float32)
    model.samples_calib           = torch.tensor(cal_ckpt['x_calib'],     dtype=torch.float32)
    model.test_statistics_calib   = cal_ckpt['ts_calib']
    model.recalibrate_p_values    = False
    return model, posterior

def compute_regions(model, posterior, x_obs, eval_grid, conf_level):
    """Compute focal point, confidence region, OAT curves, and HPD samples."""
    cr_list, fp = model.inference(
        x=x_obs, evaluation_grid=eval_grid,
        confidence_level=conf_level, calibration_method='p-values',
        calibration_model=model.calibration_model,
        return_point_estimate=True, verbose=False,
    )
    confidence_region = cr_list[0]
    focal_point = fp[0]

    with torch.no_grad():
        _samp = posterior.sample((N_POST_SAMPLES,), x=x_obs[0])
        _lp   = posterior.log_prob(_samp, x=x_obs[0])
    _k = int(conf_level * N_POST_SAMPLES)
    _thresh = torch.topk(_lp, _k).values.min()
    hpd_pts = _samp[_lp >= _thresh].numpy()

    oat_ivs, oat_pvals, oat_grid = model.oat_intervals(
        x=x_obs, point_estimates=fp, confidence_level=conf_level,
        return_confidence_curve=True, evaluation_grid=eval_grid,
    )

    oat_2d = {}
    for r, c in itertools.combinations(range(PARAM_DIM), 2):
        _acc, _, _ = model.oat_intervals(
            x=x_obs, point_estimates=fp, confidence_level=conf_level,
            slice_dims=[r, c], return_confidence_curve=True,
            evaluation_grid=eval_grid,
        )
        oat_2d[(r, c)] = _acc[0]

    return {
        'confidence_region': confidence_region,
        'focal_point':       focal_point,
        'hpd_pts':           hpd_pts,
        'oat_ivs':           oat_ivs,
        'oat_pvals':         oat_pvals,
        'oat_grid':          oat_grid,
        'oat_2d':            oat_2d,
    }

def compute_hpd_coverage(posterior, theta_diag_eval, x_diag_eval):
    """HPD coverage indicators over diagnostic set."""
    _rng  = np.random.default_rng(SEED + 10)
    _n    = len(theta_diag_eval)
    _hidx = _rng.choice(_n, size=min(N_HPD_DIAG, _n), replace=False)
    th    = torch.tensor(theta_diag_eval[_hidx], dtype=torch.float32)
    xh    = torch.tensor(x_diag_eval[_hidx],     dtype=torch.float32)
    indic = np.zeros(len(_hidx))
    for i in range(len(_hidx)):
        with torch.no_grad():
            _s  = posterior.sample((N_HPD_SAMP,), x=xh[i])
            _lp = posterior.log_prob(_s, x=xh[i])
            _lt = posterior.log_prob(th[i:i+1], x=xh[i])
        _t = torch.topk(_lp, int(CONFIDENCE_LEVEL * N_HPD_SAMP)).values.min()
        indic[i] = 1 if float(_lt) >= float(_t) else 0
    print(f'  HPD empirical coverage: {indic.mean():.3f}  (nominal {CONFIDENCE_LEVEL:.2f})')
    return indic, th.numpy()

# %% [markdown]
# ---
# # Section 4 — Data Loading

# %%
raw      = table.Table.read(DATA_PATH, format='hdf5')
good_idx = np.where(good_mask(raw))[0]
pris_idx = np.where(pristine_mask(raw))[0]
print(f'Good pool:     {len(good_idx):,} stars')
print(f'Pristine pool: {len(pris_idx):,} stars')

# Reproduce training split (Setting 1 — no-bias uses good_idx)
all_good  = np.arange(len(good_idx))
rest, _   = train_test_split(all_good, test_size=DIAG_FRAC, random_state=SEED)
print(len(_))
train_split, _ = train_test_split(
    rest, test_size=CALIB_FRAC / (TRAIN_FRAC + CALIB_FRAC), random_state=SEED
)
print(len(_))
raw_train_idx = good_idx[train_split]

y_train_all = np.column_stack(
    [raw[f][raw_train_idx].data.astype(np.float32) for f in FEATURES]
)

# Pristine training distribution (Setting 2)
all_pris  = np.arange(len(pris_idx))
rest_p, _ = train_test_split(all_pris, test_size=DIAG_FRAC, random_state=SEED)
train_p, _ = train_test_split(
    rest_p, test_size=CALIB_FRAC / (TRAIN_FRAC + CALIB_FRAC), random_state=SEED
)
y_train_pristine = np.column_stack(
    [raw[f][pris_idx[train_p]].data.astype(np.float32) for f in FEATURES]
)

# Parameter space bounds (from full good pool)
y_all_good = np.column_stack([raw[f][good_idx].data.astype(np.float32) for f in FEATURES])
_pad     = 0.05 * (y_all_good.max(axis=0) - y_all_good.min(axis=0))
PARAM_LO = y_all_good.min(axis=0) - _pad
PARAM_HI = y_all_good.max(axis=0) + _pad
PARAM_BOUNDS = {
    name: {'low': float(lo), 'high': float(hi)}
    for name, lo, hi in zip(PARAM_NAMES, PARAM_LO, PARAM_HI)
}

print(f'Training pool (no-bias):   {len(y_train_all):,}')
print(f'Training pool (selection): {len(y_train_pristine):,}')
for name, lo, hi in zip(PARAM_NAMES, PARAM_LO, PARAM_HI):
    print(f'  {name}: [{lo:.3f}, {hi:.3f}]')

# %%
# # %% [markdown]
# # ## Figure 4 — Illustrative 1D Confidence Distribution (Poster)

# # %%
# fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), sharey=True)

# for ax_i, (res, label, color) in enumerate([
#     (s1_res, S1_LABEL, COLOR_S1),
#     (s2_res, S2_LABEL, COLOR_S2),
# ]):
#     ax     = axes[ax_i]
#     d      = 0   # log g — most illustrative
#     alpha  = 1 - CONFIDENCE_LEVEL

#     _pv = res['oat_pvals'][0, d]
#     _gv = res['oat_grid'][d]

#     # p-value curve
#     ax.plot(_gv, _pv, color=color, lw=LW_CURVE + 0.5,
#             label=r'$\hat{F}(\lambda(\theta,\mathbf{x})\mid\theta)$')

#     # shade confidence set (p-value >= alpha)
#     _mask = _pv >= alpha
#     ax.fill_between(_gv, _pv, alpha, where=_mask,
#                     color=color, alpha=ALPHA_REGION + 0.15)

#     # alpha threshold line + label
#     ax.axhline(alpha, color=COLOR_THRESHOLD, ls=LS_THRESHOLD, lw=LW_REF)
#     ax.text(PARAM_LO[d] + 0.05 * (PARAM_HI[d] - PARAM_LO[d]),
#             alpha + 0.03, rf'$\alpha = {alpha:.2f}$',
#             ha='left', va='bottom', fontsize=FONT_SIZE_ANNOT + 1,
#             color=COLOR_THRESHOLD)

#     # truth marker
#     ax.axvline(true_theta[d], color='black', ls=LS_TRUTH, lw=LW_REF, zorder=5)
#     ax.text(true_theta[d] + 0.025 * (PARAM_HI[d] - PARAM_LO[d]), 0.88,
#             r'$\theta^*$', fontsize=FONT_SIZE_LABEL + 1, color='black')

#     # double-headed arrow + label for confidence set
#     if _mask.any():
#         _lo_ci = float(_gv[_mask][ 0])
#         _hi_ci = float(_gv[_mask][-1])
#         _mid   = (_lo_ci + _hi_ci) / 2
#         _yarr  = alpha - 0.08
#         ax.annotate('', xy=(_hi_ci, _yarr), xytext=(_lo_ci, _yarr),
#                     arrowprops=dict(arrowstyle='<->', color=color, lw=1.6))
#         ax.text(_mid, _yarr - 0.05,
#                 rf'$C_{{1-\alpha}}(\mathbf{{x}})$',
#                 ha='center', va='top', fontsize=FONT_SIZE_ANNOT + 1, color=color)

#     ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
#     ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
#     ax.set_ylim(-0.20, 1.12)
#     ax.set_title(label, fontsize=FONT_SIZE_TITLE, color=color)

# axes[0].set_ylabel(r'$p$-value', fontsize=FONT_SIZE_LABEL)
# fig.suptitle(
#     r'Confidence Distribution: $\hat{F}(\lambda(\theta,\mathbf{x})\mid\theta)$ sliced at $\alpha$',
#     fontsize=FONT_SIZE_SUPTITLE,
# )
# plt.tight_layout()
# savefig('fig4_1d_cd_illustration.pdf')
# plt.show()


# %% [markdown]
# ---
# # Section 5 — Build Alpha-Shape Evaluation Grid

# %%
# _y_lo  = y_train_all.min(axis=0)
# _y_rng = y_train_all.max(axis=0) - _y_lo
# _y_rng[_y_rng == 0] = 1.0
# _y_norm = (y_train_all - _y_lo) / _y_rng

# print('Building alpha-shape ...')
# alpha_shape = alphashape.alphashape(_y_norm.astype(np.float64), ALPHA_SHAPE)

# rng = np.random.default_rng(SEED)
# _cands = rng.uniform(
#     PARAM_LO, PARAM_HI,
#     size=(EVAL_GRID_SIZE * ALPHA_OVERSAMPLE, PARAM_DIM)
# ).astype(np.float32)
# _cands_norm = ((_cands - _y_lo) / _y_rng).astype(np.float64)
# _in_alpha   = alpha_shape.contains(_cands_norm)

# eval_grid = torch.tensor(_cands[_in_alpha][:EVAL_GRID_SIZE])
# print(f'Eval grid: {len(eval_grid):,} / {_in_alpha.sum():,} kept  (alpha={ALPHA_SHAPE})')

# %%
# print('Building alpha-shape ...')
# alpha_shape_raw = alphashape.alphashape(y_train_all.astype(np.float64), ALPHA_SHAPE)

# rng = np.random.default_rng(SEED)
# _cands = rng.uniform(
#     PARAM_LO, PARAM_HI,
#     size=(EVAL_GRID_SIZE * ALPHA_OVERSAMPLE, PARAM_DIM)
# ).astype(np.float32)
# _in_alpha_raw = alpha_shape_raw.contains(_cands.astype(np.float64))

# eval_grid_raw = torch.tensor(_cands[_in_alpha_raw][:EVAL_GRID_SIZE])
# print(f'Eval grid: {len(eval_grid_raw):,} / {_in_alpha_raw.sum():,} kept  (alpha={ALPHA_SHAPE})')


# %%
# ── Eval grid cache ───────────────────────────────────────────────────────────
EVAL_GRID_CKPT = '../data/runs/eval_grid_raw_v1.pkl'   # path to existing pickle, or None to recompute
SAVE_EVAL_GRID = True
EVAL_GRID_PATH = '../data/runs/eval_grid_raw_v2.pkl'

if EVAL_GRID_CKPT is not None:
    print(f'Loading eval grid from {EVAL_GRID_CKPT} ...')
    with open(EVAL_GRID_CKPT, 'rb') as fh:
        eval_grid_raw = pickle.load(fh)
    print(f'Eval grid: {len(eval_grid_raw):,} points loaded')
else:
    print('Building alpha-shape ...')
    alpha_shape_raw = alphashape.alphashape(y_train_all.astype(np.float64), ALPHA_SHAPE)

    rng = np.random.default_rng(SEED)
    _cands = rng.uniform(
        PARAM_LO, PARAM_HI,
        size=(EVAL_GRID_SIZE * ALPHA_OVERSAMPLE, PARAM_DIM)
    ).astype(np.float32)
    _in_alpha_raw = alpha_shape_raw.contains(_cands.astype(np.float64))

    eval_grid_raw = torch.tensor(_cands[_in_alpha_raw][:EVAL_GRID_SIZE])
    print(f'Eval grid: {len(eval_grid_raw):,} / {_in_alpha_raw.sum():,} kept  (alpha={ALPHA_SHAPE})')

    if SAVE_EVAL_GRID:
        os.makedirs(os.path.dirname(EVAL_GRID_PATH), exist_ok=True)
        with open(EVAL_GRID_PATH, 'wb') as fh:
            pickle.dump(eval_grid_raw, fh)
        print(f'Saved → {EVAL_GRID_PATH}')


# %%
eval_grid = eval_grid_raw

# %% [markdown]
# ---
# # Section 6 — Load Checkpoints & Reconstruct Models

# %%
print('── Setting 1: No Selection Bias ──')
s1_npe  = load_ckpt(S1_NPE_CKPT)
s1_cal  = load_ckpt(S1_CALIB_CKPT)
s1_inf  = load_ckpt(S1_INF_CKPT)
s1_diag = load_ckpt(S1_DIAG_CKPT)

s1_model, s1_posterior = reconstruct_lf2i(s1_npe, s1_cal, CONFIDENCE_LEVEL, DEVICE)

s1_theta_diag_10 = torch.tensor(s1_inf['theta_diag_10'], dtype=torch.float32)
s1_x_diag_10     = torch.tensor(s1_inf['x_diag_10'],     dtype=torch.float32)
s1_conf_regions  = s1_inf['confidence_regions']
s1_hpd_regions   = s1_inf['hpd_regions']
s1_diag_params   = s1_diag['diag_params']
s1_mean_cov      = s1_diag['mean_cov']
s1_upper_cov     = s1_diag['upper_cov']
s1_lower_cov     = s1_diag['lower_cov']
s1_theta_diag_eval = s1_diag['theta_diag_eval']
s1_x_diag_eval     = s1_diag['x_diag_eval']

print(f'  N diagnostic stars: {len(s1_conf_regions)}')

# %%
print('── Setting 2: Selection Bias ──')
s2_npe  = load_ckpt(S2_NPE_CKPT)
s2_cal  = load_ckpt(S2_CALIB_CKPT)
s2_inf  = load_ckpt(S2_INF_CKPT)
s2_diag = load_ckpt(S2_DIAG_CKPT)

s2_model, s2_posterior = reconstruct_lf2i(s2_npe, s2_cal, CONFIDENCE_LEVEL, DEVICE)

s2_theta_diag_10 = torch.tensor(s2_inf['theta_diag_10'], dtype=torch.float32)
s2_x_diag_10     = torch.tensor(s2_inf['x_diag_10'],     dtype=torch.float32)
s2_conf_regions  = s2_inf['confidence_regions']
s2_hpd_regions   = s2_inf['hpd_regions']
s2_diag_params   = s2_diag['diag_params']
s2_mean_cov      = s2_diag['mean_cov']
s2_upper_cov     = s2_diag['upper_cov']
s2_lower_cov     = s2_diag['lower_cov']
s2_theta_diag_eval = s2_diag['theta_diag_eval']
s2_x_diag_eval     = s2_diag['x_diag_eval']

print(f'  N diagnostic stars: {len(s2_conf_regions)}')

# %% [markdown]
# ---
# # Section 7 — Select Star & Compute Regions (Both Settings)

# %%
# Load XP design matrices for spectrum (shared)
xp_sampling_grid, xp_merge  = load_xpmerge_from_xml()
xp_design_matrices          = load_xpsampling_from_xml()

if USE_GAIA_TARGET:
    _ridx      = int(np.where(raw['GAIAEDR3_SOURCE_ID'] == TARGET_GAIA_ID)[0][0])
    _srow      = raw[_ridx]
    x_obs      = torch.tensor(np.array(_srow['coeffs'], dtype=np.float32)).unsqueeze(0)
    true_theta = np.array([float(_srow[f]) for f in FEATURES], dtype=np.float32)
    star_label = f'gaia{TARGET_GAIA_ID}'
    _coeffs    = x_obs[0].numpy()
else:
    si         = STAR_IDX
    x_obs      = s1_x_diag_10[si:si+1]
    true_theta = s1_theta_diag_10[si].numpy()
    star_label = f'star_{si+1:02d}'
    _coeffs    = x_obs[0].numpy()

# Reconstruct spectrum
_bprp = {'bp': _coeffs[:55], 'rp': _coeffs[55:]}
_flux = (_bprp['bp'].dot(xp_design_matrices['bp']) * xp_merge['bp']
       + _bprp['rp'].dot(xp_design_matrices['rp']) * xp_merge['rp'])

print('Selected star:')
for name, val in zip(PARAM_NAMES, true_theta):
    print(f'  {name}: {val:.4f}')

# %%
print('Computing regions — Setting 1 (No Selection Bias) ...')
s1_res = compute_regions(s1_model, s1_posterior, x_obs, eval_grid, CONFIDENCE_LEVEL)
print(f"  Focal: {s1_res['focal_point']}")
print(f"  HPD pts: {len(s1_res['hpd_pts']):,}")
for r, c in itertools.combinations(range(PARAM_DIM), 2):
    print(f"  OAT 2D ({PARAM_NAMES[r]}, {PARAM_NAMES[c]}): {s1_res['oat_2d'][(r,c)].shape[0]} pts")

# %%
print('Computing regions — Setting 2 (Selection Bias) ...')
s2_res = compute_regions(s2_model, s2_posterior, x_obs, eval_grid, CONFIDENCE_LEVEL)
print(f"  Focal: {s2_res['focal_point']}")
print(f"  HPD pts: {len(s2_res['hpd_pts']):,}")
for r, c in itertools.combinations(range(PARAM_DIM), 2):
    print(f"  OAT 2D ({PARAM_NAMES[r]}, {PARAM_NAMES[c]}): {s2_res['oat_2d'][(r,c)].shape[0]} pts")

# %%
# ── HPD coverage computation / cache ─────────────────────────────────────────
HPD_COV_CKPT  = '../data/runs/hpd_coverage_v1.pkl'   # path to existing pickle, or None to recompute
SAVE_HPD_COV  = True   # save after recomputing
HPD_COV_PATH  = '../data/runs/hpd_coverage_v2.pkl'

# %%
if HPD_COV_CKPT is not None:
    print(f'Loading HPD coverage from {HPD_COV_CKPT} ...')
    with open(HPD_COV_CKPT, 'rb') as fh:
        _hpd_cov = pickle.load(fh)
    s1_hpd_indic, s1_hpd_params = _hpd_cov['s1_hpd_indic'], _hpd_cov['s1_hpd_params']
    s2_hpd_indic, s2_hpd_params = _hpd_cov['s2_hpd_indic'], _hpd_cov['s2_hpd_params']
else:
    print('Computing HPD coverage — Setting 1 ...')
    s1_hpd_indic, s1_hpd_params = compute_hpd_coverage(
        s1_posterior, s1_theta_diag_eval, s1_x_diag_eval
    )
    print('Computing HPD coverage — Setting 2 ...')
    s2_hpd_indic, s2_hpd_params = compute_hpd_coverage(
        s2_posterior, s2_theta_diag_eval, s2_x_diag_eval
    )
    if SAVE_HPD_COV:
        _hpd_cov = {
            's1_hpd_indic': s1_hpd_indic, 's1_hpd_params': s1_hpd_params,
            's2_hpd_indic': s2_hpd_indic, 's2_hpd_params': s2_hpd_params,
        }
        with open(HPD_COV_PATH, 'wb') as fh:
            pickle.dump(_hpd_cov, fh)
        print(f'Saved → {HPD_COV_PATH}')

print(f'S1 HPD empirical coverage: {s1_hpd_indic.mean():.3f}')
print(f'S2 HPD empirical coverage: {s2_hpd_indic.mean():.3f}')


# %%
# print('Computing HPD coverage — Setting 1 ...')
# s1_hpd_indic, s1_hpd_params = compute_hpd_coverage(
#     s1_posterior, s1_theta_diag_eval, s1_x_diag_eval
# )

# print('Computing HPD coverage — Setting 2 ...')
# s2_hpd_indic, s2_hpd_params = compute_hpd_coverage(
#     s2_posterior, s2_theta_diag_eval, s2_x_diag_eval
# )

# %%
# Fit coverage estimators for conditional coverage curves
print('Fitting HPD coverage estimators ...')
_, s1_hpd_diag_params, s1_hpd_indic_r, _, _ = estimate_coverage_proba(
    indicators=s1_hpd_indic, parameters=s1_hpd_params,
    estimator='cat-gb', estimator_kwargs={'iterations': 300, 'depth': 4},
    param_dim=PARAM_DIM,
)
s1_hpd_mean_cov = s1_hpd_indic_r.mean()

_, s2_hpd_diag_params, s2_hpd_indic_r, _, _ = estimate_coverage_proba(
    indicators=s2_hpd_indic, parameters=s2_hpd_params,
    estimator='cat-gb', estimator_kwargs={'iterations': 300, 'depth': 4},
    param_dim=PARAM_DIM,
)
s2_hpd_mean_cov = s2_hpd_indic_r.mean()

print(f'S1 HPD global coverage: {s1_hpd_mean_cov:.3f}')
print(f'S2 HPD global coverage: {s2_hpd_mean_cov:.3f}')
print(f'S1 LF2I global coverage: {s1_mean_cov.mean():.3f}')
print(f'S2 LF2I global coverage: {s2_mean_cov.mean():.3f}')

# %%
# %% [markdown]
# ## Figure 4 — Illustrative 1D Confidence Distribution (Poster)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), sharey=True)

for ax_i, (res, label, color) in enumerate([
    (s1_res, S1_LABEL, COLOR_S1),
    (s2_res, S2_LABEL, COLOR_S2),
]):
    ax     = axes[ax_i]
    d      = 0   # log g — most illustrative
    alpha  = 1 - CONFIDENCE_LEVEL

    _pv = res['oat_pvals'][0, d]
    _gv = res['oat_grid'][d]

    # p-value curve
    ax.plot(_gv, _pv, color=color, lw=LW_CURVE + 0.5,
            label=r'$\hat{F}(\lambda(\theta,\mathbf{x})\mid\theta)$')

    # shade confidence set (p-value >= alpha)
    _mask = _pv >= alpha
    ax.fill_between(_gv, _pv, alpha, where=_mask,
                    color=color, alpha=ALPHA_REGION + 0.15)

    # alpha threshold line + label
    ax.axhline(alpha, color=COLOR_THRESHOLD, ls=LS_THRESHOLD, lw=LW_REF)
    ax.text(PARAM_LO[d] + 0.05 * (PARAM_HI[d] - PARAM_LO[d]),
            alpha + 0.03, rf'$\alpha = {alpha:.2f}$',
            ha='left', va='bottom', fontsize=FONT_SIZE_ANNOT + 1,
            color=COLOR_THRESHOLD)

    # truth marker
    ax.axvline(true_theta[d], color='black', ls=LS_TRUTH, lw=LW_REF, zorder=5)
    ax.text(true_theta[d] + 0.025 * (PARAM_HI[d] - PARAM_LO[d]), 0.88,
            r'$\theta^*$', fontsize=FONT_SIZE_LABEL + 1, color='black')

    # double-headed arrow + label for confidence set
    if _mask.any():
        _lo_ci = float(_gv[_mask][ 0])
        _hi_ci = float(_gv[_mask][-1])
        _mid   = (_lo_ci + _hi_ci) / 2
        _yarr  = alpha - 0.08
        ax.annotate('', xy=(_hi_ci, _yarr), xytext=(_lo_ci, _yarr),
                    arrowprops=dict(arrowstyle='<->', color=color, lw=1.6))
        ax.text(_mid, _yarr - 0.05,
                rf'$C_{{1-\alpha}}(\mathbf{{x}})$',
                ha='center', va='top', fontsize=FONT_SIZE_ANNOT + 1, color=color)

    ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
    ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
    ax.set_ylim(-0.20, 1.12)
    ax.set_title(label, fontsize=FONT_SIZE_TITLE, color=color)

axes[0].set_ylabel(r'$p$-value', fontsize=FONT_SIZE_LABEL)
fig.suptitle(
    r'Confidence Distribution: $\hat{F}(\lambda(\theta,\mathbf{x})\mid\theta)$ sliced at $\alpha$',
    fontsize=FONT_SIZE_SUPTITLE,
)
plt.tight_layout()
savefig('fig4_1d_cd_illustration.pdf')
plt.show()


# %%
# ─── Chunk 1: 1D Confidence Distribution Illustration ────────────────────────
# Shows the learned CDF F̃(λ | θ) for a single θ from the no-bias setting.
# Purely illustrative — no setting label, no raw tick values on x-axis.

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs(FIG_DIR, exist_ok=True)

_alpha = 1.0 - CONFIDENCE_LEVEL           # 0.10 for 90% CI

# ── fitted calibration model (no-bias setting) ────────────────────────────────
_calib_key = f'{CONFIDENCE_LEVEL:.2f}'
_calib     = s1_model.calibration_model[_calib_key]   # ParametricCDFEstimator

# ── choose a fixed θ: first heldout star's true parameters ───────────────────
_theta_pt  = s1_diag_params[10]           # (PARAM_DIM,) numpy

# ── λ grid spanning the bulk of calibration test statistics ──────────────────
_ts_arr        = np.asarray(s1_model.test_statistics_calib).ravel()
_ts_lo, _ts_hi = np.percentile(_ts_arr, [0.1, 99.5])
_lam_grid      = np.linspace(_ts_lo, _ts_hi, 600)

# ── evaluate F̃(λ | θ) via predict_proba (handles normalization internally) ───
_theta_rep  = np.tile(_theta_pt, (len(_lam_grid), 1))   # (600, PARAM_DIM)
_X          = np.column_stack([_lam_grid, _theta_rep])   # (600, 1+PARAM_DIM)
_cdf_curve  = _calib.predict_proba(_X)[:, 1]            # (600,)  F̃(λ | θ)

# ── λ_obs: pick a value where F̃ ≈ 0.35 (clearly above α, nice illustration) ──
_obs_idx  = int(np.argmin(np.abs(_cdf_curve - 0.35)))
_lam_obs  = _lam_grid[_obs_idx]
_pval_obs = float(_cdf_curve[_obs_idx])

# ── λ at threshold: where F̃ first exceeds α ──────────────────────────────────
_thr_idx   = int(np.argmin(np.abs(_cdf_curve - _alpha)))
_lam_alpha = _lam_grid[_thr_idx]
_span      = _ts_hi - _ts_lo

# ─── plot ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))

# background shading: below-α band (rejected) and above-α band (accepted)
ax.axhspan(0,      _alpha, alpha=0.10, color='#d73027', zorder=0)
ax.axhspan(_alpha, 1.0,    alpha=0.07, color=COLOR_S1,  zorder=0)

# sigmoid CDF curve
ax.plot(_lam_grid, _cdf_curve, color=COLOR_S1, lw=2.2, zorder=4)

# horizontal threshold line
ax.axhline(_alpha, color='#555555', lw=1.2, ls='--', zorder=3)

# dotted vertical line at the observation
ax.axvline(_lam_obs, color='#333333', lw=1.0, ls=':', zorder=3)

# L-shaped projection: horizontal read-off from the point to the y-axis
ax.plot([_ts_lo, _lam_obs], [_pval_obs, _pval_obs],
        color='#555555', lw=0.8, ls=':', zorder=3)

# the observation point on the curve
ax.plot(_lam_obs, _pval_obs, 'o', ms=7, color=COLOR_S1, zorder=5,
        markeredgecolor='white', markeredgewidth=0.9)

# annotation: p-value read-off
ax.annotate(
    fr'$\hat{{F}}(\lambda_{{\rm obs}}\mid\theta)={_pval_obs:.2f}$',
    xy=(_lam_obs, _pval_obs),
    xytext=(_lam_obs - 0.22 * _span, _pval_obs + 0.14),
    fontsize=9,
    arrowprops=dict(arrowstyle='->', lw=0.9, color='#333333', shrinkA=0, shrinkB=3),
    color='#333333',
    zorder=6,
)

# annotation: α label on threshold line
ax.text(_ts_lo + 0.03 * _span, _alpha + 0.025,
        fr'$\alpha={_alpha:.2f}$', fontsize=9, color='#555555', va='bottom')

# annotation: λ_obs label below x-axis tick area
ax.text(_lam_obs, -0.065,
        r'$\lambda_{\rm obs}$', fontsize=9, color='#333333',
        ha='center', va='top', transform=ax.get_xaxis_transform())

# "θ included" note inside the accepted region
ax.text(0.97, 0.93,
        fr'$\theta \in C_{{0.{int(CONFIDENCE_LEVEL*10)}}}(x)$',
        fontsize=9, color='#1a5276',
        ha='right', va='top', transform=ax.transAxes)

# legend
_conf_patch = mpatches.Patch(color=COLOR_S1,  alpha=0.30,
                              label=fr'{CONFIDENCE_LEVEL:.0%} \\% conf. set')
_excl_patch = mpatches.Patch(color='#d73027', alpha=0.30, label='excluded')
ax.legend(handles=[_conf_patch, _excl_patch], fontsize=8.5,
          loc='upper left', framealpha=0.85)

ax.set_xlabel(r'test statistic $\lambda(\theta,\, x)$', fontsize=11)
ax.set_ylabel(r'p-value $\;\hat{F}(\lambda \mid \theta)$', fontsize=11)
ax.set_xlim(_ts_lo, _ts_hi)
ax.set_ylim(-0.03, 1.10)
ax.set_xticks([])                         # hide raw λ values — illustrative only
ax.yaxis.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax.tick_params(axis='y', labelsize=9)
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
_out = os.path.join(FIG_DIR, 'fig4_1d_cd_illustration.pdf')
if SAVE_FIGS:
    fig.savefig(_out, bbox_inches='tight', dpi=150)
    print(f'Saved → {_out}')
plt.show()


# %%
# ─── Chunk 1: 1D Confidence Distribution Illustration ────────────────────────
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs(FIG_DIR, exist_ok=True)

_alpha     = 1.0 - CONFIDENCE_LEVEL
_calib_key = f'{CONFIDENCE_LEVEL:.2f}'
_calib     = s1_model.calibration_model[_calib_key]

_theta_pt  = s1_diag_params[0]   # (PARAM_DIM,)

# ── Step 1: probe on a very wide grid to locate the sigmoid midpoint ──────────
_ts_arr         = np.asarray(s1_model.test_statistics_calib).ravel()
_ts_lo_w, _ts_hi_w = np.percentile(_ts_arr, [0.01, 99.99])
_lam_probe      = np.linspace(_ts_lo_w, _ts_hi_w, 300)
_X_probe        = np.column_stack([_lam_probe,
                                   np.tile(_theta_pt, (300, 1))])
_cdf_probe      = _calib.predict_proba(_X_probe)[:, 1]

# ── Step 2: find μ (where CDF ≈ 0.5) and scale (0.5 → 0.9 span × 3) ─────────
_mid_idx = int(np.argmin(np.abs(_cdf_probe - 0.50)))
_lam_mid = _lam_probe[_mid_idx]
_hi_idx  = int(np.argmin(np.abs(_cdf_probe - 0.90)))
_scale   = max(abs(_lam_probe[_hi_idx] - _lam_mid) * 3.5,
               0.05 * abs(_ts_hi_w - _ts_lo_w))   # floor: avoid degenerate range

# ── Step 3: fine grid centred on μ — guaranteed to show the full S-curve ──────
_lam_grid = np.linspace(_lam_mid - _scale, _lam_mid + _scale, 600)
_X        = np.column_stack([_lam_grid, np.tile(_theta_pt, (600, 1))])
_cdf_curve = _calib.predict_proba(_X)[:, 1]

# ── observation: CDF ≈ 0.35 (clearly above α, nice illustration) ─────────────
_obs_idx  = int(np.argmin(np.abs(_cdf_curve - 0.35)))
_lam_obs  = _lam_grid[_obs_idx]
_pval_obs = float(_cdf_curve[_obs_idx])

_thr_idx   = int(np.argmin(np.abs(_cdf_curve - _alpha)))
_lam_alpha = _lam_grid[_thr_idx]
_span      = _lam_grid[-1] - _lam_grid[0]

# ─── plot ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 3.5))

ax.axhspan(0,      _alpha, alpha=0.10, color='#d73027', zorder=0)
ax.axhspan(_alpha, 1.0,    alpha=0.07, color=COLOR_S1,  zorder=0)

ax.plot(_lam_grid, _cdf_curve, color=COLOR_S1, lw=2.2, zorder=4)
ax.axhline(_alpha, color='#555555', lw=1.2, ls='--', zorder=3)
ax.axvline(_lam_obs, color='#333333', lw=1.0, ls=':', zorder=3)
ax.plot([_lam_grid[0], _lam_obs], [_pval_obs, _pval_obs],
        color='#555555', lw=0.8, ls=':', zorder=3)
ax.plot(_lam_obs, _pval_obs, 'o', ms=7, color=COLOR_S1, zorder=5,
        markeredgecolor='white', markeredgewidth=0.9)

ax.annotate(
    fr'$\hat{{F}}(\lambda_{{\rm obs}}\mid\theta)={_pval_obs:.2f}$',
    xy=(_lam_obs, _pval_obs),
    xytext=(_lam_obs - 0.22 * _span, _pval_obs + 0.14),
    fontsize=9,
    arrowprops=dict(arrowstyle='->', lw=0.9, color='#333333', shrinkA=0, shrinkB=3),
    color='#333333', zorder=6,
)
ax.text(_lam_grid[0] + 0.03 * _span, _alpha + 0.025,
        fr'$\alpha={_alpha:.2f}$', fontsize=9, color='#555555', va='bottom')
ax.text(_lam_obs, -0.065, r'$\lambda_{\rm obs}$', fontsize=9, color='#333333',
        ha='center', va='top', transform=ax.get_xaxis_transform())
ax.text(0.97, 0.93, fr'$\theta \in C_{{0.{int(CONFIDENCE_LEVEL*10)}}}(x)$',
        fontsize=9, color='#1a5276', ha='right', va='top', transform=ax.transAxes)

_conf_patch = mpatches.Patch(color=COLOR_S1,  alpha=0.30,
                              label=fr'{CONFIDENCE_LEVEL:.0%} conf. set')
_excl_patch = mpatches.Patch(color='#d73027', alpha=0.30, label='excluded')
ax.legend(handles=[_conf_patch, _excl_patch], fontsize=8.5,
          loc='upper left', framealpha=0.85)

ax.set_xlabel(r'test statistic $\lambda(\theta,\, x)$', fontsize=11)
ax.set_ylabel(r'p-value $\;\hat{F}(\lambda \mid \theta)$', fontsize=11)
ax.set_xlim(_lam_grid[0], _lam_grid[-1])
ax.set_ylim(-0.03, 1.10)
ax.set_xticks([])
ax.yaxis.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax.tick_params(axis='y', labelsize=9)
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
_out = os.path.join(FIG_DIR, 'fig4_1d_cd_illustration.pdf')
if SAVE_FIGS:
    fig.savefig(_out, bbox_inches='tight', dpi=150)
    print(f'Saved → {_out}')
plt.show()


# %%
# ─── Chunk 1: 1D Confidence Distribution Illustration (synthetic) ─────────────
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs(FIG_DIR, exist_ok=True)

_alpha   = 1.0 - CONFIDENCE_LEVEL     # 0.10
_theta   = np.linspace(-4, 4, 600)
_true_th = 0.0                         # true parameter (peak of bell)

# synthetic bell-shaped p-value curve
_pvals = np.exp(-0.5 * (_theta - _true_th)**2 / 0.9**2)

# confidence interval: where p-value ≥ α
_in_ci = _pvals >= _alpha
_ci_lo  = _theta[_in_ci][0]
_ci_hi  = _theta[_in_ci][-1]

fig, ax = plt.subplots(figsize=(5, 3.4))

# fill inside CI
ax.fill_between(_theta, 0, _pvals, where=_in_ci,
                color=COLOR_S1, alpha=0.25, zorder=2,
                label=fr'{CONFIDENCE_LEVEL:.0%} conf. interval')

# fill outside CI
ax.fill_between(_theta, 0, _pvals, where=~_in_ci,
                color='#d73027', alpha=0.18, zorder=2, label='excluded')

# p-value curve
ax.plot(_theta, _pvals, color=COLOR_S1, lw=2.2, zorder=4)

# threshold line
ax.axhline(_alpha, color='#555555', lw=1.2, ls='--', zorder=3)

# vertical markers at CI bounds
ax.axvline(_ci_lo, color='#333333', lw=0.9, ls=':', zorder=3)
ax.axvline(_ci_hi, color='#333333', lw=0.9, ls=':', zorder=3)

# true parameter marker
ax.axvline(_true_th, color=COLOR_TRUTH, lw=1.5, zorder=5)
ax.plot(_true_th, 1.0, '*', ms=10, color=COLOR_TRUTH, zorder=6,
        markeredgecolor='#888', markeredgewidth=0.5)

# double-headed arrow for CI width
ax.annotate('', xy=(_ci_hi, _alpha), xytext=(_ci_lo, _alpha),
            arrowprops=dict(arrowstyle='<->', lw=1.2, color='#333333'))
ax.text((_ci_lo + _ci_hi) / 2, _alpha + 0.05,
        fr'{CONFIDENCE_LEVEL:.0%} CI', fontsize=8.5, ha='center', color='#333333')

# α label
ax.text(3.8, _alpha + 0.03, fr'$\alpha={_alpha:.2f}$',
        fontsize=9, ha='right', color='#555555')

ax.set_xlabel(r'parameter $\theta$', fontsize=11)
ax.set_ylabel(r'p-value $\;p(\theta)$', fontsize=11)
ax.set_xlim(-4, 4)
ax.set_ylim(-0.02, 1.15)
ax.set_xticks([])
ax.yaxis.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax.tick_params(axis='y', labelsize=9)
ax.spines[['top', 'right']].set_visible(False)

_conf_patch = mpatches.Patch(color=COLOR_S1,  alpha=0.35,
                              label=fr'{CONFIDENCE_LEVEL:.0%} conf. interval')
_excl_patch = mpatches.Patch(color='#d73027', alpha=0.25, label='excluded')
_true_line  = plt.Line2D([0], [0], color=COLOR_TRUTH, lw=1.5, label=r'true $\theta^*$')
ax.legend(handles=[_conf_patch, _excl_patch, _true_line],
          fontsize=8.5, loc='upper right', framealpha=0.85)

plt.tight_layout()
_out = os.path.join(FIG_DIR, 'fig4_1d_cd_illustration.pdf')
if SAVE_FIGS:
    fig.savefig(_out, bbox_inches='tight', dpi=150)
    print(f'Saved → {_out}')
plt.show()


# %%
# ─── Chunk 1: 1D Confidence Distribution Illustration (synthetic) ─────────────
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs(FIG_DIR, exist_ok=True)

_alpha = 1.0 - CONFIDENCE_LEVEL     # 0.10

# ── synthetic 2-bump p-value curve over θ ─────────────────────────────────────
_theta   = np.linspace(-4, 4, 600)
_true_th = 0.6                        # true parameter (near taller peak)

_pvals = (
    0.92 * np.exp(-0.5 * ((_theta - 0.6) / 0.75)**2) +
    0.55 * np.exp(-0.5 * ((_theta + 1.4) / 0.55)**2)
)
_pvals = np.clip(_pvals, 0, 1)

# confidence set: contiguous region(s) where p-value ≥ α
_in_ci = _pvals >= _alpha

fig, ax = plt.subplots(figsize=(8.5, 6))

# shading
ax.fill_between(_theta, 0, _pvals, where=_in_ci,
                color=COLOR_S1, alpha=0.25, zorder=2)
ax.fill_between(_theta, 0, _pvals, where=~_in_ci,
                color='#d73027', alpha=0.18, zorder=2)

# p-value curve
ax.plot(_theta, _pvals, color=COLOR_S1, lw=2.2, zorder=4)

# threshold line
ax.axhline(_alpha, color='#555555', lw=1.2, ls='--', zorder=3)

# true parameter marker
ax.axvline(_true_th, color='red', lw=1.5, ls='-', zorder=5)
ax.plot(_true_th, float(_pvals[np.argmin(np.abs(_theta - _true_th))]),
        '*', ms=11, color='red', zorder=6,
        markeredgecolor='#777', markeredgewidth=0.5)

# double-headed arrow + label for the main CI segment
_ci_segs = np.where(np.diff(_in_ci.astype(int)))[0]   # crossing indices
if len(_ci_segs) >= 2:
    _arr_lo = _theta[_ci_segs[0] + 1]
    _arr_hi = _theta[_ci_segs[-1]]
    _arr_y  = _alpha + 0.05
    ax.annotate('', xy=(_arr_hi, _arr_y), xytext=(_arr_lo, _arr_y),
                arrowprops=dict(arrowstyle='<->', lw=1.2, color='#333333'))
    ax.text((_arr_lo + _arr_hi) / 2, _arr_y + 0.045,
            fr'$\theta \in C_{{0.{int(CONFIDENCE_LEVEL*10)}}}(x)$',
            fontsize=8.5, ha='center', color='#1a5276')

# α annotation
ax.text(3.75, _alpha + 0.03, fr'$\alpha={_alpha:.2f}$',
        fontsize=9, ha='right', color='#555555')

# p-value annotation at the true θ (pointing at the star)
# _peak_pval = float(_pvals[np.argmin(np.abs(_theta - _true_th))])
# ax.annotate(
#     fr'p-value: $\hat{{F}}(\lambda(\theta^*,x)\mid\theta^*)={_peak_pval:.2f}$',
#     xy=(_true_th, _peak_pval),
#     xytext=(_true_th + 1.1, _peak_pval - 0.18),
#     fontsize=8.5, color='#333333',
#     arrowprops=dict(arrowstyle='->', lw=0.9, color='#333333', shrinkB=4),
# )

ax.set_xlabel(r'parameter $\theta$', fontsize=11)
ax.set_ylabel(r'p-value: $\hat{F}(\lambda(\theta, x) \mid \theta)$', fontsize=11)
ax.set_xlim(-4, 4)
ax.set_ylim(-0.02, 1.15)
ax.set_xticks([])
ax.yaxis.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax.tick_params(axis='y', labelsize=9)
ax.spines[['top', 'right']].set_visible(False)

_conf_patch = mpatches.Patch(color=COLOR_S1,  alpha=0.35,
                              label='Included in Confidence Set')
_excl_patch = mpatches.Patch(color='#d73027', alpha=0.25, label='Excluded from Confidence Set')
_true_line  = plt.Line2D([0], [0], color='red', lw=1.5,
                          marker='*', ms=9, label=r'True $\theta^*$')
ax.legend(handles=[_conf_patch, _excl_patch, _true_line],
          fontsize=8.5, loc='upper left', framealpha=0.85)

plt.tight_layout()
_out = os.path.join(FIG_DIR, 'fig4_1d_cd_illustration.pdf')
if SAVE_FIGS:
    fig.savefig(_out, bbox_inches='tight', dpi=150)
    print(f'Saved → {_out}')
plt.show()


# %%
# %% [markdown]
# ## Figures 6a + 8a — No Selection Bias

# %%
_dx, _dy = 1, 0   # T_eff on x, log g on y (Kiel axes)

_rng_bg = np.random.default_rng(SEED)
_bg_idx = _rng_bg.choice(len(y_train_all),
                          size=min(TRAIN_BG_SUB, len(y_train_all)), replace=False)
_y_bg   = y_train_all[_bg_idx]

def _kiel_setup(ax, title=''):
    ax.set_xlabel(PARAM_NAMES[_dx], fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(PARAM_NAMES[_dy], fontsize=FONT_SIZE_LABEL)
    ax.set_xlim(PARAM_HI[_dx], PARAM_LO[_dx])
    ax.set_ylim(PARAM_HI[_dy], PARAM_LO[_dy])
    if title:
        ax.set_title(title, fontsize=FONT_SIZE_TITLE)

def _bg_kde(ax, y_bg=_y_bg):
    sns.kdeplot(x=y_bg[:, _dx], y=y_bg[:, _dy], ax=ax,
                fill=True, color=COLOR_TRAIN_BG,
                thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)

def _truth(ax):
    ax.scatter(true_theta[_dx], true_theta[_dy],
               marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
               color=COLOR_TRUTH, edgecolors='black',
               linewidths=MARKER_EW + 0.3, zorder=10)

# ── fig6a: Regions ────────────────────────────────────────────────────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.5, 8.5),
                                      sharex=True, sharey=True)

# Top — HPD
_bg_kde(ax_top)
ax_top.scatter(s1_res['hpd_pts'][:, _dx], s1_res['hpd_pts'][:, _dy],
               s=SCATTER_S + 1, alpha=ALPHA_SCATTER_PTS,
               color=COLOR_HPD, rasterized=True)
_truth(ax_top)
_kiel_setup(ax_top, '90\\% Credible Region')
ax_top.legend(handles=[
    Patch(facecolor=COLOR_HPD,      alpha=ALPHA_SCATTER_PTS, label='Credible Region'),
    Line2D([0],[0], marker=MARKER_TRUTH, color='w', markerfacecolor=COLOR_TRUTH,
           markersize=9, markeredgecolor='black', label='Sun-like Star'),
], fontsize=FONT_SIZE_LEGEND, loc='upper left')

# Bottom — CD
_pts = s1_res['oat_2d'][(0, 1)]   # (n_pts, PARAM_DIM); col 0=log g, col 1=Teff
_bg_kde(ax_bot)
ax_bot.scatter(_pts[:, _dx], _pts[:, _dy],
               s=SCATTER_S + 1, alpha=ALPHA_SCATTER_PTS,
               color=COLOR_S1, rasterized=True)
_truth(ax_bot)
_kiel_setup(ax_bot, f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence Region')
ax_bot.legend(handles=[
    Patch(facecolor=COLOR_S1,       alpha=ALPHA_SCATTER_PTS, label='Confidence Region'),
    Line2D([0],[0], marker=MARKER_TRUTH, color='w', markerfacecolor=COLOR_TRUTH,
           markersize=9, markeredgecolor='black', label='Sun-like Star'),
], fontsize=FONT_SIZE_LEGEND, loc='upper left')

fig.suptitle(S1_LABEL, fontsize=FONT_SIZE_SUPTITLE)
plt.tight_layout()
savefig('fig6a_pairplot_no_bias.pdf')
plt.show()

# ── fig8a: Coverage ───────────────────────────────────────────────────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.5, 8.5),
                                      sharex=True, sharey=True)

for ax, params, cov, title in [
    (ax_top, s1_hpd_diag_params, s1_hpd_indic_r, 'Credible Region Coverage'),
    (ax_bot, s1_diag_params,     s1_mean_cov,     'Confidence Region Coverage'),
]:
    sc = ax.scatter(params[:, _dx], params[:, _dy],
                    c=cov, cmap=COV_CMAP, vmin=COV_VMIN, vmax=COV_VMAX,
                    s=SCATTER_S + 6, alpha=0.7, rasterized=True)
    _truth(ax)
    ax.axhline(true_theta[_dy], color=COLOR_TRUTH, ls=':', lw=LW_REF * 0.6, alpha=0.5)
    ax.axvline(true_theta[_dx], color=COLOR_TRUTH, ls=':', lw=LW_REF * 0.6, alpha=0.5)
    _kiel_setup(ax, title)
    plt.colorbar(sc, ax=ax, label=f'Coverage (nominal {CONFIDENCE_LEVEL:.0})', shrink=0.85)

fig.suptitle(S1_LABEL, fontsize=FONT_SIZE_SUPTITLE)
plt.tight_layout()
savefig('fig8a_coverage_no_bias.pdf')
plt.show()


# %%
import alphashape
from shapely.geometry import Polygon, MultiPolygon
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

ALPHA_SHAPE = 0.01   # concavity parameter; 0 = convex hull, larger = tighter fit

def _alphashape_patch(geom, facecolor, edgecolor, face_alpha, lw=1.5):
    """Convert a shapely Polygon/MultiPolygon to a filled + outlined PathPatch."""
    def _ring_codes(n):
        c = np.full(n, MplPath.LINETO, dtype=MplPath.code_type)
        c[0] = MplPath.MOVETO
        return c

    verts, codes = [], []
    polys = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
    for poly in polys:
        if poly.is_empty:
            continue
        ext = np.array(poly.exterior.coords)
        verts.append(ext);  codes.append(_ring_codes(len(ext)))
        for hole in poly.interiors:
            pts = np.array(hole.coords)
            verts.append(pts);  codes.append(_ring_codes(len(pts)))

    if not verts:
        return None, None
    path  = MplPath(np.concatenate(verts), np.concatenate(codes))
    fill  = PathPatch(path, facecolor=facecolor, edgecolor='none',
                      alpha=face_alpha, zorder=3)
    line  = PathPatch(path, facecolor='none', edgecolor=edgecolor,
                      lw=lw, alpha=1.0, zorder=4)
    return fill, line


def _plot_region(ax, pts_2d, color, alpha_val=ALPHA_SHAPE):
    """Compute alphashape and draw filled + outlined region."""
    shape = alphashape.alphashape(pts_2d, alpha=alpha_val)
    if shape is None or shape.is_empty:
        ax.scatter(pts_2d[:, 0], pts_2d[:, 1], s=SCATTER_S, alpha=0.3,
                   color=color, rasterized=True)
        return
    if not isinstance(shape, (Polygon, MultiPolygon)):
        ax.scatter(pts_2d[:, 0], pts_2d[:, 1], s=SCATTER_S, alpha=0.3,
                   color=color, rasterized=True)
        return
    fill, line = _alphashape_patch(shape, facecolor=color, edgecolor=color,
                                   face_alpha=0.7)
    if fill is not None:
        ax.add_patch(fill)
        ax.add_patch(line)


# ── fig6a: Regions ────────────────────────────────────────────────────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.5, 8.5),
                                      sharex=True, sharey=True)

# Top — HPD
_bg_kde(ax_top)
_plot_region(ax_top,
             s1_res['hpd_pts'][:, [_dx, _dy]],
             color=COLOR_HPD)
_truth(ax_top)
_kiel_setup(ax_top, f'{int(CONFIDENCE_LEVEL*100)}\\% Credible Region')
ax_top.legend(handles=[
    Patch(facecolor=COLOR_HPD, edgecolor=COLOR_HPD, alpha=0.7, label='Credible Region'),
    Line2D([0],[0], marker=MARKER_TRUTH, color='w', markerfacecolor=COLOR_TRUTH,
           markersize=9, markeredgecolor='black', label='Sun-like Star'),
], fontsize=FONT_SIZE_LEGEND, loc='upper left')

# Bottom — CD
_pts = s1_res['oat_2d'][(0, 1)]
_bg_kde(ax_bot)
_plot_region(ax_bot,
             _pts[:, [_dx, _dy]],
             color=COLOR_S1)
_truth(ax_bot)
_kiel_setup(ax_bot, f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence Region')
ax_bot.legend(handles=[
    Patch(facecolor=COLOR_S1, edgecolor=COLOR_S1, alpha=0.7, label='Confidence Region'),
    Line2D([0],[0], marker=MARKER_TRUTH, color='w', markerfacecolor=COLOR_TRUTH,
           markersize=9, markeredgecolor='black', label='Sun-like Star'),
], fontsize=FONT_SIZE_LEGEND, loc='upper left')

fig.suptitle(S1_LABEL, fontsize=FONT_SIZE_SUPTITLE)
plt.tight_layout()
savefig('fig6a_pairplot_no_bias.pdf')
plt.show()

# ── fig8a: Coverage (unchanged — scatter makes sense for coverage) ─────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(4.5, 8.5),
                                      sharex=True, sharey=True)

for ax, params, cov, title in [
    (ax_top, s1_hpd_diag_params, s1_hpd_indic_r, 'Credible Region Coverage'),
    (ax_bot, s1_diag_params,     s1_mean_cov,     'Confidence Region Coverage'),
]:
    sc = ax.scatter(params[:, _dx], params[:, _dy],
                    c=cov, cmap=COV_CMAP, vmin=COV_VMIN, vmax=COV_VMAX,
                    s=SCATTER_S + 6, alpha=0.7, rasterized=True)
    _truth(ax)
    ax.axhline(true_theta[_dy], color=COLOR_TRUTH, ls=':', lw=LW_REF * 0.6, alpha=0.5)
    ax.axvline(true_theta[_dx], color=COLOR_TRUTH, ls=':', lw=LW_REF * 0.6, alpha=0.5)
    _kiel_setup(ax, title)
    plt.colorbar(sc, ax=ax, label=f'Coverage (nominal {CONFIDENCE_LEVEL:.0%})', shrink=0.85)

fig.suptitle(S1_LABEL, fontsize=FONT_SIZE_SUPTITLE)
plt.tight_layout()
savefig('fig8a_coverage_no_bias.pdf')
plt.show()


# %%
# %% [markdown]
# ## Figures 6b + 8b — Selection Bias

# %%
_rng_bg2 = np.random.default_rng(SEED + 1)
_bg_idx2 = _rng_bg2.choice(len(y_train_pristine),
                             size=min(TRAIN_BG_SUB, len(y_train_pristine)), replace=False)
_y_bg2   = y_train_pristine[_bg_idx2]

def _bias_kde(ax):
    sns.kdeplot(x=_y_bg2[:, _dx], y=_y_bg2[:, _dy], ax=ax,
                fill=True, color=COLOR_BIAS_OVERLAY,
                thresh=KDE_THRESH_BIAS, levels=12, alpha=ALPHA_OVERLAY * 0.6)

_bias_legend_patch = [
    Line2D([0],[0], marker=MARKER_TRUTH, color='w', markerfacecolor=COLOR_TRUTH,
           markersize=9, markeredgecolor='black', label='Sun-like Star'),
]

# ── fig6b: Regions ────────────────────────────────────────────────────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.5, 8.5),
                                      sharex=True, sharey=True)

# Top — HPD
_bg_kde(ax_top)
# _bias_kde(ax_top)
ax_top.scatter(s2_res['hpd_pts'][:, _dx], s2_res['hpd_pts'][:, _dy],
               s=SCATTER_S + 1, alpha=ALPHA_SCATTER_PTS,
               color=COLOR_HPD, rasterized=True)
_truth(ax_top)
_kiel_setup(ax_top, '90\\% Credible Region')
ax_top.legend(handles=[
    Patch(facecolor=COLOR_HPD, alpha=ALPHA_SCATTER_PTS, label='Credible Region'),
    *_bias_legend_patch,
], fontsize=FONT_SIZE_LEGEND, loc='upper left')

# Bottom — CD
_pts2 = s2_res['oat_2d'][(0, 1)]
_bg_kde(ax_bot)
# _bias_kde(ax_bot)
ax_bot.scatter(_pts2[:, _dx], _pts2[:, _dy],
               s=SCATTER_S + 1, alpha=ALPHA_SCATTER_PTS,
               color=COLOR_S2, rasterized=True)
_truth(ax_bot)
_kiel_setup(ax_bot, f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence Region')
ax_bot.legend(handles=[
    Patch(facecolor=COLOR_S2, alpha=ALPHA_SCATTER_PTS, label='Confidence Region'),
    *_bias_legend_patch,
], fontsize=FONT_SIZE_LEGEND, loc='upper left')

fig.suptitle(S2_LABEL, fontsize=FONT_SIZE_SUPTITLE)
plt.tight_layout()
savefig('fig6b_pairplot_bias.pdf')
plt.show()

# ── fig8b: Coverage ───────────────────────────────────────────────────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.5, 8.5),
                                      sharex=True, sharey=True)

for ax, params, cov, title in [
    (ax_top, s2_hpd_diag_params, s2_hpd_indic_r, 'Credible Region Coverage'),
    (ax_bot, s2_diag_params,     s2_mean_cov,     'Confidence Region Coverage'),
]:
    sc = ax.scatter(params[:, _dx], params[:, _dy],
                    c=cov, cmap=COV_CMAP, vmin=COV_VMIN, vmax=COV_VMAX,
                    s=SCATTER_S + 6, alpha=0.7, rasterized=True)
    _truth(ax)
    ax.axhline(true_theta[_dy], color=COLOR_TRUTH, ls=':', lw=LW_REF * 0.6, alpha=0.5)
    ax.axvline(true_theta[_dx], color=COLOR_TRUTH, ls=':', lw=LW_REF * 0.6, alpha=0.5)
    _kiel_setup(ax, title)
    plt.colorbar(sc, ax=ax, label=f'Coverage (nominal {CONFIDENCE_LEVEL:0.1})', shrink=0.85)

fig.suptitle(S2_LABEL, fontsize=FONT_SIZE_SUPTITLE)
plt.tight_layout()
savefig('fig8b_coverage_bias.pdf')
plt.show()


# %%
# %% [markdown]
# ## Figures 6b + 8b — Selection Bias

# %%
_rng_bg2 = np.random.default_rng(SEED + 1)
_bg_idx2 = _rng_bg2.choice(len(y_train_pristine),
                             size=min(TRAIN_BG_SUB, len(y_train_pristine)), replace=False)
_y_bg2   = y_train_pristine[_bg_idx2]

def _bias_kde(ax):
    sns.kdeplot(x=_y_bg2[:, _dx], y=_y_bg2[:, _dy], ax=ax,
                fill=True, color=COLOR_BIAS_OVERLAY,
                thresh=KDE_THRESH_BIAS, levels=12, alpha=ALPHA_OVERLAY * 0.6)

_bias_legend_patch = [
    Line2D([0],[0], marker=MARKER_TRUTH, color='w', markerfacecolor=COLOR_TRUTH,
           markersize=9, markeredgecolor='black', label='Sun-like Star'),
]

# ── fig6b: Regions ────────────────────────────────────────────────────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.5, 8.5),
                                      sharex=True, sharey=True)

# Top — HPD
_bg_kde(ax_top)
# _bias_kde(ax_top)
_plot_region(ax_top,
             s2_res['hpd_pts'][:, [_dx, _dy]],
             color=COLOR_HPD)
_truth(ax_top)
_kiel_setup(ax_top, f'{int(CONFIDENCE_LEVEL*100)}\\% Credible Region')
ax_top.legend(handles=[
    Patch(facecolor=COLOR_HPD, edgecolor=COLOR_HPD, alpha=0.7, label='Credible Region'),
    *_bias_legend_patch,
], fontsize=FONT_SIZE_LEGEND, loc='upper left')

# Bottom — CD
_pts2 = s2_res['oat_2d'][(0, 1)]
_bg_kde(ax_bot)
# _bias_kde(ax_bot)
_plot_region(ax_bot,
             _pts2[:, [_dx, _dy]],
             color=COLOR_S2)
_truth(ax_bot)
_kiel_setup(ax_bot, f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence Region')
ax_bot.legend(handles=[
    Patch(facecolor=COLOR_S2, edgecolor=COLOR_S2, alpha=0.7, label='Confidence Region'),
    *_bias_legend_patch,
], fontsize=FONT_SIZE_LEGEND, loc='upper left')

fig.suptitle(S2_LABEL, fontsize=FONT_SIZE_SUPTITLE)
plt.tight_layout()
savefig('fig6b_pairplot_bias.pdf')
plt.show()

# ── fig8b: Coverage ───────────────────────────────────────────────────────────
fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(4.5, 8.5),
                                      sharex=True, sharey=True)

for ax, params, cov, title in [
    (ax_top, s2_hpd_diag_params, s2_hpd_indic_r, 'Credible Region Coverage'),
    (ax_bot, s2_diag_params,     s2_mean_cov,     'Confidence Region Coverage'),
]:
    sc = ax.scatter(params[:, _dx], params[:, _dy],
                    c=cov, cmap=COV_CMAP, vmin=COV_VMIN, vmax=COV_VMAX,
                    s=SCATTER_S + 6, alpha=0.7, rasterized=True)
    _truth(ax)
    ax.axhline(true_theta[_dy], color=COLOR_TRUTH, ls=':', lw=LW_REF * 0.6, alpha=0.5)
    ax.axvline(true_theta[_dx], color=COLOR_TRUTH, ls=':', lw=LW_REF * 0.6, alpha=0.5)
    _kiel_setup(ax, title)
    plt.colorbar(sc, ax=ax, label=f'Coverage (nominal {CONFIDENCE_LEVEL:.0%})', shrink=0.85)

fig.suptitle(S2_LABEL, fontsize=FONT_SIZE_SUPTITLE)
plt.tight_layout()
savefig('fig8b_coverage_bias.pdf')
plt.show()


# %%
# %% [markdown]
# ## Figures 6+8 — Regions & Coverage

# %%
_dx, _dy = 1, 0   # T_eff on x, log g on y

_rng_bg = np.random.default_rng(SEED)
_bg_idx = _rng_bg.choice(len(y_train_all),
                          size=min(TRAIN_BG_SUB, len(y_train_all)), replace=False)
_y_bg   = y_train_all[_bg_idx]

def _kiel_setup(ax, title='', xlabel=True, ylabel=True):
    if xlabel:
        ax.set_xlabel(PARAM_NAMES[_dx], fontsize=FONT_SIZE_LABEL)
    if ylabel:
        ax.set_ylabel(PARAM_NAMES[_dy], fontsize=FONT_SIZE_LABEL)
    ax.set_xlim(PARAM_HI[_dx], PARAM_LO[_dx])
    ax.set_ylim(PARAM_HI[_dy], PARAM_LO[_dy])
    if title:
        ax.set_title(title, fontsize=FONT_SIZE_TITLE)

def _bg_kde(ax):
    sns.kdeplot(x=_y_bg[:, _dx], y=_y_bg[:, _dy], ax=ax,
                fill=True, color=COLOR_TRAIN_BG,
                thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)

def _truth(ax):
    ax.scatter(true_theta[_dx], true_theta[_dy],
               marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
               color=COLOR_TRUTH, edgecolors='black',
               linewidths=MARKER_EW + 0.3, zorder=10)

_star_handle = Line2D([0],[0], marker=MARKER_TRUTH, color='w',
                      markerfacecolor=COLOR_TRUTH, markersize=9,
                      markeredgecolor='black', label='Sun-like Star')


def _make_combined(hpd_pts, cd_pts,
                   diag_params_hpd, cov_hpd,
                   diag_params_cd,  cov_cd,
                   color_cd, suptitle, fname):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.5),
                              sharex=True, sharey=True)
    (ax_hr, ax_cr), (ax_hc, ax_cc) = axes

    # ── top-left: HPD region ──────────────────────────────────────────────────
    _bg_kde(ax_hr)
    ax_hr.scatter(hpd_pts[:, _dx], hpd_pts[:, _dy],
                  s=SCATTER_S + 1, alpha=ALPHA_SCATTER_PTS,
                  color=COLOR_HPD, rasterized=True)
    _truth(ax_hr)
    _kiel_setup(ax_hr, f'{int(CONFIDENCE_LEVEL*100)}% Credible Region',
                xlabel=False, ylabel=True)
    ax_hr.legend(handles=[Patch(facecolor=COLOR_HPD, alpha=ALPHA_SCATTER_PTS,
                                label='Credible Region'), _star_handle],
                 fontsize=FONT_SIZE_LEGEND, loc='upper left')

    # ── top-right: CD region ──────────────────────────────────────────────────
    _bg_kde(ax_cr)
    _pts = cd_pts
    ax_cr.scatter(_pts[:, _dx], _pts[:, _dy],
                  s=SCATTER_S + 1, alpha=ALPHA_SCATTER_PTS,
                  color=color_cd, rasterized=True)
    _truth(ax_cr)
    _kiel_setup(ax_cr, f'{int(CONFIDENCE_LEVEL*100)}% Confidence Region',
                xlabel=False, ylabel=False)
    ax_cr.legend(handles=[Patch(facecolor=color_cd, alpha=ALPHA_SCATTER_PTS,
                                label='Confidence Region'), _star_handle],
                 fontsize=FONT_SIZE_LEGEND, loc='upper left')

    # ── bottom-left: HPD coverage ─────────────────────────────────────────────
    ax_hc.scatter(diag_params_hpd[:, _dx], diag_params_hpd[:, _dy],
                  c=cov_hpd, cmap=COV_CMAP, vmin=COV_VMIN, vmax=COV_VMAX,
                  s=SCATTER_S + 6, alpha=0.7, rasterized=True)
    _truth(ax_hc)
    ax_hc.axhline(true_theta[_dy], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.6, alpha=0.5)
    ax_hc.axvline(true_theta[_dx], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.6, alpha=0.5)
    _kiel_setup(ax_hc, 'Credible Region Coverage', xlabel=True, ylabel=True)

    # ── bottom-right: CD coverage ─────────────────────────────────────────────
    sc = ax_cc.scatter(diag_params_cd[:, _dx], diag_params_cd[:, _dy],
                       c=cov_cd, cmap=COV_CMAP, vmin=COV_VMIN, vmax=COV_VMAX,
                       s=SCATTER_S + 6, alpha=0.7, rasterized=True)
    _truth(ax_cc)
    ax_cc.axhline(true_theta[_dy], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.6, alpha=0.5)
    ax_cc.axvline(true_theta[_dx], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.6, alpha=0.5)
    _kiel_setup(ax_cc, 'Confidence Region Coverage', xlabel=True, ylabel=False)

    # shared colorbar for both coverage panels
    fig.colorbar(sc, ax=[ax_hc, ax_cc],
                 label=f'Coverage (nominal {CONFIDENCE_LEVEL:.0%})',
                 shrink=0.7, pad=0.02)

    fig.suptitle(suptitle, fontsize=FONT_SIZE_SUPTITLE)
    plt.tight_layout()
    savefig(fname)
    plt.show()


# ── No selection bias ─────────────────────────────────────────────────────────
_make_combined(
    hpd_pts        = s1_res['hpd_pts'],
    cd_pts         = s1_res['oat_2d'][(0, 1)],
    diag_params_hpd= s1_hpd_diag_params,
    cov_hpd        = s1_hpd_indic_r,
    diag_params_cd = s1_diag_params,
    cov_cd         = s1_mean_cov,
    color_cd       = COLOR_S1,
    suptitle       = S1_LABEL,
    fname          = 'fig_s1_combined.pdf',
)

# ── Selection bias ────────────────────────────────────────────────────────────
_make_combined(
    hpd_pts        = s2_res['hpd_pts'],
    cd_pts         = s2_res['oat_2d'][(0, 1)],
    diag_params_hpd= s2_hpd_diag_params,
    cov_hpd        = s2_hpd_indic_r,
    diag_params_cd = s2_diag_params,
    cov_cd         = s2_mean_cov,
    color_cd       = COLOR_S2,
    suptitle       = S2_LABEL,
    fname          = 'fig_s2_combined.pdf',
)


# %%
# ── shared helpers (run once before any version) ──────────────────────────────
N_BINS     = 5
N_BINS_AVG = 25

_row_specs = [
    ('Confidence Region', [
        (s1_diag_params,     s1_mean_cov,    COLOR_S1, S1_LABEL, 'o'),
        (s2_diag_params,     s2_mean_cov,    COLOR_S2, S2_LABEL, 's'),
    ]),
    ('Credible Region', [
        (s1_hpd_diag_params, s1_hpd_indic_r, COLOR_S1, S1_LABEL, 'o'),
        (s2_hpd_diag_params, s2_hpd_indic_r, COLOR_S2, S2_LABEL, 's'),
    ]),
]

def _bin_stats(params_d, cov, n_bins, lo, hi):
    edges = np.linspace(lo, hi, n_bins + 1)
    cx, mn, lo_b, hi_b = [], [], [], []
    for i in range(n_bins):
        mask = (params_d >= edges[i]) & (params_d < edges[i+1])
        if mask.sum() < 2: continue
        v = cov[mask]
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        cx.append(0.5*(edges[i]+edges[i+1]))
        mn.append(m)
        lo_b.append(max(0., m - 2*se))
        hi_b.append(min(1., m + 2*se))
    return np.array(cx), np.array(mn), np.array(lo_b), np.array(hi_b)

def _bin_groups(params_d, cov, n_bins, lo, hi):
    edges = np.linspace(lo, hi, n_bins + 1)
    return [(0.5*(edges[i]+edges[i+1]), cov[(params_d >= edges[i]) & (params_d < edges[i+1])])
            for i in range(n_bins)
            if ((params_d >= edges[i]) & (params_d < edges[i+1])).any()]

def _ax_common(ax, d, row_i, row_label):
    ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
               ls=LS_THRESHOLD, lw=LW_REF, label='Nominal')
    ax.axvline(true_theta[d], color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF*0.8)
    ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
    ax.set_ylim(-0.05, 1.08)
    if row_i == 1:
        ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
    if d == 0:
        ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
        ax.text(-0.28, 0.5, row_label, transform=ax.transAxes,
                fontsize=FONT_SIZE_ANNOT+1, rotation=90,
                va='center', ha='right', fontweight='bold')
    if row_i == 0:
        ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)


# ─── Version 1: Raw scatter points ────────────────────────────────────────────
fig, axes = plt.subplots(2, PARAM_DIM, figsize=FIG_SIZE_COV_1D,
                          sharey=True, sharex='col')

for row_i, (row_label, datasets) in enumerate(_row_specs):
    for d in range(PARAM_DIM):
        ax = axes[row_i, d]
        for params, cov, color, lbl, marker in datasets:
            ax.scatter(params[:, d], cov,
                       color=color, s=SCATTER_S+4, alpha=0.75,
                       marker=marker, label=lbl, zorder=4)
        _ax_common(ax, d, row_i, row_label)
        if row_i == 0 and d == PARAM_DIM - 1:
            ax.legend(fontsize=FONT_SIZE_LEGEND)

fig.suptitle(f'{int(CONFIDENCE_LEVEL*100)}% Coverage: Raw Points',
             fontsize=FONT_SIZE_SUPTITLE, y=1.01)
plt.tight_layout()
savefig('fig7a_coverage_scatter.pdf')
plt.show()


# ─── Version 2: Binned mean ± 2 SE bands ──────────────────────────────────────
fig, axes = plt.subplots(2, PARAM_DIM, figsize=FIG_SIZE_COV_1D,
                          sharey=True, sharex='col')

for row_i, (row_label, datasets) in enumerate(_row_specs):
    for d in range(PARAM_DIM):
        ax = axes[row_i, d]
        for params, cov, color, lbl, _ in datasets:
            cx, mn, lo_b, hi_b = _bin_stats(params[:, d], cov,
                                             N_BINS_AVG, PARAM_LO[d], PARAM_HI[d])
            ax.plot(cx, mn, color=color, lw=LW_CURVE, marker='o', ms=4, label=lbl)
            ax.fill_between(cx, lo_b, hi_b, color=color, alpha=0.20)
        _ax_common(ax, d, row_i, row_label)
        if row_i == 0 and d == PARAM_DIM - 1:
            ax.legend(fontsize=FONT_SIZE_LEGEND)

fig.suptitle(f'{int(CONFIDENCE_LEVEL*100)}% Coverage: Mean ± 2 SE',
             fontsize=FONT_SIZE_SUPTITLE, y=1.01)
plt.tight_layout()
savefig('fig7b_coverage_bands.pdf')
plt.show()


# ─── Version 3: Stratified boxplots — HPD vs CD side by side per bin ──────────
fig, axes = plt.subplots(2, PARAM_DIM, figsize=FIG_SIZE_COV_1D,
                          sharey=True, sharex='col')

_bp_kw = dict(patch_artist=True, manage_ticks=False, widths=None)  # widths set per-plot

for row_i, (params_cd, cov_cd, params_hpd, cov_hpd, label, color) in enumerate([
    (s1_diag_params, s1_mean_cov, s1_hpd_diag_params, s1_hpd_indic_r, S1_LABEL, COLOR_S1),
    (s2_diag_params, s2_mean_cov, s2_hpd_diag_params, s2_hpd_indic_r, S2_LABEL, COLOR_S2),
]):
    for d in range(PARAM_DIM):
        ax = axes[row_i, d]
        bin_w  = (PARAM_HI[d] - PARAM_LO[d]) / N_BINS
        off    = bin_w * 0.18
        box_w  = bin_w * 0.30

        grp_cd  = _bin_groups(params_cd[:,  d], cov_cd,  N_BINS, PARAM_LO[d], PARAM_HI[d])
        grp_hpd = _bin_groups(params_hpd[:, d], cov_hpd, N_BINS, PARAM_LO[d], PARAM_HI[d])

        def _bp(ax, groups, pos_offset, fc):
            centers = [c for c, _ in groups]
            data    = [v for _, v in groups]
            pos     = [c + pos_offset for c in centers]
            bp = ax.boxplot(data, positions=pos, widths=box_w,
                            patch_artist=True, manage_ticks=False,
                            boxprops=dict(facecolor=fc, alpha=0.65),
                            medianprops=dict(color='white', lw=1.8),
                            whiskerprops=dict(color=fc, lw=1.0),
                            capprops=dict(color=fc, lw=1.0),
                            flierprops=dict(marker='.', ms=3, color=fc, alpha=0.5))
            return bp

        _bp(ax, grp_cd,  -off, color)
        _bp(ax, grp_hpd, +off, COLOR_HPD)

        ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                   ls=LS_THRESHOLD, lw=LW_REF, label='Nominal')
        ax.axvline(true_theta[d], color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF*0.8)
        ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
        ax.set_ylim(-0.05, 1.15)

        if row_i == 1:
            ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
        if d == 0:
            ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
            ax.text(-0.28, 0.5, label, transform=ax.transAxes,
                    fontsize=FONT_SIZE_ANNOT+1, rotation=90,
                    va='center', ha='right', color=color, fontweight='bold')
        if row_i == 0:
            ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)
        if row_i == 0 and d == PARAM_DIM - 1:
            ax.legend(handles=[
                Patch(facecolor=color,    alpha=0.65, label='CD'),
                Patch(facecolor=COLOR_HPD, alpha=0.65, label='HPD'),
                Line2D([0],[0], color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF,
                       label='Nominal'),
            ], fontsize=FONT_SIZE_LEGEND)

fig.suptitle(f'{int(CONFIDENCE_LEVEL*100)}% Coverage: Stratified Boxplots (CD vs HPD)',
             fontsize=FONT_SIZE_SUPTITLE, y=1.01)
plt.tight_layout()
savefig('fig7c_coverage_boxplots.pdf')
plt.show()


# %%
# ── two settings, one figure each ─────────────────────────────────────────────
_settings = [
    (s1_diag_params, s1_mean_cov, s1_hpd_diag_params, s1_hpd_indic_r,
     COLOR_S1, S1_LABEL, 'no_bias'),
    (s2_diag_params, s2_mean_cov, s2_hpd_diag_params, s2_hpd_indic_r,
     COLOR_S2, S2_LABEL, 'bias'),
]


# ─── Version 1: Raw scatter ────────────────────────────────────────────────────
for params_cd, cov_cd, params_hpd, cov_hpd, color, label, tag in _settings:
    fig, axes = plt.subplots(2, PARAM_DIM, figsize=FIG_SIZE_COV_1D,
                              sharey=True, sharex='col')

    for row_i, (params, cov, fc, row_label) in enumerate([
        (params_cd,  cov_cd,  color,     'Confidence Region'),
        (params_hpd, cov_hpd, COLOR_HPD, 'Credible Region'),
    ]):
        for d in range(PARAM_DIM):
            ax = axes[row_i, d]
            ax.scatter(params[:, d], cov,
                       color=fc, s=SCATTER_S+4, alpha=0.75, zorder=4)
            ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                       ls=LS_THRESHOLD, lw=LW_REF)
            ax.axvline(true_theta[d], color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF*0.8)
            ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
            ax.set_ylim(-0.05, 1.08)
            if row_i == 1:
                ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
            if row_i == 0:
                ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)
            if d == 0:
                ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
                ax.text(-0.28, 0.5, row_label, transform=ax.transAxes,
                        fontsize=FONT_SIZE_ANNOT+1, rotation=90,
                        va='center', ha='right', color=fc, fontweight='bold')

    fig.suptitle(f'{int(CONFIDENCE_LEVEL*100)}\\% Coverage: {label}',
                 fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(f'fig7a_coverage_scatter_{tag}.pdf')
    plt.show()


# ─── Version 2: Binned mean ± 2 SE ────────────────────────────────────────────
for params_cd, cov_cd, params_hpd, cov_hpd, color, label, tag in _settings:
    fig, axes = plt.subplots(2, PARAM_DIM, figsize=FIG_SIZE_COV_1D,
                              sharey=True, sharex='col')

    for row_i, (params, cov, fc, row_label) in enumerate([
        (params_cd,  cov_cd,  color,     'Confidence Region'),
        (params_hpd, cov_hpd, COLOR_HPD, 'Credible Region'),
    ]):
        for d in range(PARAM_DIM):
            ax = axes[row_i, d]
            cx, mn, lo_b, hi_b = _bin_stats(params[:, d], cov,
                                             N_BINS_AVG, PARAM_LO[d], PARAM_HI[d])
            ax.plot(cx, mn, color=fc, lw=LW_CURVE, marker='o', ms=4)
            ax.fill_between(cx, lo_b, hi_b, color=fc, alpha=0.20)
            ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                       ls=LS_THRESHOLD, lw=LW_REF)
            ax.axvline(true_theta[d], color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF*0.8)
            ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
            ax.set_ylim(-0.05, 1.08)
            if row_i == 1:
                ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
            if row_i == 0:
                ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)
            if d == 0:
                ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
                ax.text(-0.28, 0.5, row_label, transform=ax.transAxes,
                        fontsize=FONT_SIZE_ANNOT+1, rotation=90,
                        va='center', ha='right', color=fc, fontweight='bold')

    fig.suptitle(f'{int(CONFIDENCE_LEVEL*100)}\\% Coverage: Mean ± 2 SE — {label}',
                 fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(f'fig7b_coverage_bands_{tag}.pdf')
    plt.show()


# ─── Version 3: Stratified boxplots ───────────────────────────────────────────
for params_cd, cov_cd, params_hpd, cov_hpd, color, label, tag in _settings:
    fig, axes = plt.subplots(2, PARAM_DIM, figsize=FIG_SIZE_COV_1D,
                              sharey=True, sharex='col')

    for row_i, (params, cov, fc, row_label) in enumerate([
        (params_cd,  cov_cd,  color,     'Confidence Region'),
        (params_hpd, cov_hpd, COLOR_HPD, 'Credible Region'),
    ]):
        for d in range(PARAM_DIM):
            ax = axes[row_i, d]
            bin_w  = (PARAM_HI[d] - PARAM_LO[d]) / N_BINS
            groups = _bin_groups(params[:, d], cov, N_BINS, PARAM_LO[d], PARAM_HI[d])
            centers = [c for c, _ in groups]
            data    = [v for _, v in groups]

            ax.boxplot(data, positions=centers, widths=bin_w*0.55,
                       patch_artist=True, manage_ticks=False,
                       boxprops=dict(facecolor=fc, alpha=0.65),
                       medianprops=dict(color='white', lw=1.8),
                       whiskerprops=dict(color=fc, lw=1.0),
                       capprops=dict(color=fc, lw=1.0),
                       flierprops=dict(marker='.', ms=3, color=fc, alpha=0.5))

            ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                       ls=LS_THRESHOLD, lw=LW_REF)
            ax.axvline(true_theta[d], color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF*0.8)
            ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
            ax.set_ylim(-0.05, 1.15)
            if row_i == 1:
                ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
            if row_i == 0:
                ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)
            if d == 0:
                ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
                ax.text(-0.28, 0.5, row_label, transform=ax.transAxes,
                        fontsize=FONT_SIZE_ANNOT+1, rotation=90,
                        va='center', ha='right', color=fc, fontweight='bold')

    fig.suptitle(f'{int(CONFIDENCE_LEVEL*100)}\\% Coverage: Stratified Boxplots — {label}',
                 fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(f'fig7c_coverage_boxplots_{tag}.pdf')
    plt.show()


# %%
# ── axis-flip convention: log g (0) and T_eff (1) inverted, Fe/H (2) normal ───
_FLIP = [True, True, False] + [False] * max(0, PARAM_DIM - 3)

def _xlim(d): return (PARAM_HI[d], PARAM_LO[d]) if _FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
def _ylim(d): return (PARAM_HI[d], PARAM_LO[d]) if _FLIP[d] else (PARAM_LO[d], PARAM_HI[d])


def _make_coverage_pairplot(params_cd, cov_cd, params_hpd, cov_hpd,
                             color_cd, suptitle, fname):
    n   = PARAM_DIM
    fig, axes = plt.subplots(n, n, figsize=(3.2*n, 3.0*n))

    sc_ref = None

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]

            # ── Diagonal: side-by-side boxplots (CD left, HPD right) ──────────
            if i == j:
                bin_w = abs(PARAM_HI[i] - PARAM_LO[i]) / N_BINS
                off   = bin_w * 0.18
                box_w = bin_w * 0.30

                for grps, shift, fc in [
                    (_bin_groups(params_cd[:,  i], cov_cd,  N_BINS, PARAM_LO[i], PARAM_HI[i]), -off, color_cd),
                    (_bin_groups(params_hpd[:, i], cov_hpd, N_BINS, PARAM_LO[i], PARAM_HI[i]), +off, COLOR_HPD),
                ]:
                    ax.boxplot(
                        [v for _, v in grps],
                        positions=[c + shift for c, _ in grps],
                        widths=box_w, patch_artist=True, manage_ticks=False,
                        boxprops=dict(facecolor=fc, alpha=0.65),
                        medianprops=dict(color='white', lw=1.5),
                        whiskerprops=dict(color=fc, lw=0.9),
                        capprops=dict(color=fc, lw=0.9),
                        flierprops=dict(marker='.', ms=2, color=fc, alpha=0.4),
                    )

                ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                           ls=LS_THRESHOLD, lw=LW_REF)
                ax.axvline(true_theta[i], color=COLOR_TRUTH,
                           ls=LS_TRUTH, lw=LW_REF * 0.7)
                ax.set_xlim(*_xlim(i))
                ax.set_ylim(0, 1.18)
                if j == 0:
                    ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
                else:
                    ax.set_yticklabels([])

            # ── Upper triangle: CD coverage ───────────────────────────────────
            elif i < j:
                sc = ax.scatter(params_cd[:, j], params_cd[:, i],
                                c=cov_cd, cmap=COV_CMAP,
                                vmin=COV_VMIN, vmax=COV_VMAX,
                                s=SCATTER_S + 6, alpha=0.7, rasterized=True)
                sc_ref = sc_ref or sc
                ax.scatter(true_theta[j], true_theta[i],
                           marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                           color=COLOR_TRUTH, edgecolors='black',
                           linewidths=MARKER_EW + 0.3, zorder=10)
                ax.axhline(true_theta[i], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.5, alpha=0.5)
                ax.axvline(true_theta[j], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.5, alpha=0.5)
                ax.set_xlim(*_xlim(j))
                ax.set_ylim(*_ylim(i))
                if j == 0:
                    ax.set_ylabel(PARAM_NAMES[i], fontsize=FONT_SIZE_LABEL)
                else:
                    ax.set_yticklabels([])

            # ── Lower triangle: HPD coverage ──────────────────────────────────
            else:
                sc = ax.scatter(params_hpd[:, j], params_hpd[:, i],
                                c=cov_hpd, cmap=COV_CMAP,
                                vmin=COV_VMIN, vmax=COV_VMAX,
                                s=SCATTER_S + 6, alpha=0.7, rasterized=True)
                sc_ref = sc_ref or sc
                ax.scatter(true_theta[j], true_theta[i],
                           marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                           color=COLOR_TRUTH, edgecolors='black',
                           linewidths=MARKER_EW + 0.3, zorder=10)
                ax.axhline(true_theta[i], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.5, alpha=0.5)
                ax.axvline(true_theta[j], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.5, alpha=0.5)
                ax.set_xlim(*_xlim(j))
                ax.set_ylim(*_ylim(i))
                if j == 0:
                    ax.set_ylabel(PARAM_NAMES[i], fontsize=FONT_SIZE_LABEL)
                else:
                    ax.set_yticklabels([])

            # ── shared x-axis label on bottom row ─────────────────────────────
            if i == n - 1:
                ax.set_xlabel(PARAM_NAMES[j], fontsize=FONT_SIZE_LABEL)
            else:
                ax.set_xticklabels([])

    # ── triangle labels ───────────────────────────────────────────────────────
    axes[0, n-1].text(0.95, 0.95, 'CD', transform=axes[0, n-1].transAxes,
                      fontsize=FONT_SIZE_ANNOT + 1, ha='right', va='top',
                      color=color_cd, fontweight='bold')
    axes[n-1, 0].text(0.05, 0.05, 'HPD', transform=axes[n-1, 0].transAxes,
                      fontsize=FONT_SIZE_ANNOT + 1, ha='left', va='bottom',
                      color=COLOR_HPD, fontweight='bold')

    # ── legend for diagonal boxplots ──────────────────────────────────────────
    axes[0, 0].legend(handles=[
        Patch(facecolor=color_cd,  alpha=0.65, label='CD'),
        Patch(facecolor=COLOR_HPD, alpha=0.65, label='HPD'),
        Line2D([0],[0], color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF, label='Nominal'),
    ], fontsize=FONT_SIZE_LEGEND - 1, loc='upper right')

    # ── colorbar ──────────────────────────────────────────────────────────────
    if sc_ref is not None:
        fig.colorbar(sc_ref, ax=axes[:, -1],
                     label=f'Coverage (nominal {CONFIDENCE_LEVEL:.0%})',
                     shrink=0.6, pad=0.03)

    fig.suptitle(suptitle, fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(fname)
    plt.show()

_make_coverage_pairplot(
    params_cd  = s1_diag_params,
    cov_cd     = s1_mean_cov,
    params_hpd = s1_hpd_diag_params,
    cov_hpd    = s1_hpd_indic_r,
    color_cd   = COLOR_S1,
    suptitle   = f'{int(CONFIDENCE_LEVEL*100)}\\% Coverage Pairplot — {S1_LABEL}',
    fname      = 'fig8_coverage_pairplot_no_bias.pdf',
)

_make_coverage_pairplot(
    params_cd  = s2_diag_params,
    cov_cd     = s2_mean_cov,
    params_hpd = s2_hpd_diag_params,
    cov_hpd    = s2_hpd_indic_r,
    color_cd   = COLOR_S2,
    suptitle   = f'{int(CONFIDENCE_LEVEL*100)}\\% Coverage Pairplot — {S2_LABEL}',
    fname      = 'fig8_coverage_pairplot_bias.pdf',
)

# %%
# ── add to settings cell ──────────────────────────────────────────────────────
from matplotlib.colors import LinearSegmentedColormap

COV_VMIN = 0.0
COV_VMAX = 1.0

# breakpoints: 0 → black, 15% → black, 55% → red, 87% → yellow, 87%+ → green
_cov_nodes = [
    (0.00,          (0.00, 0.00, 0.00)),   # black
    (0.15,          (0.00, 0.00, 0.00)),   # black  (flat)
    (0.55,          (0.82, 0.06, 0.06)),   # red
    (0.85,          (1.00, 0.93, 0.00)),   # yellow
    (0.85 + 1e-4,   (0.15, 0.68, 0.15)),  # jump to green
    (1.00,          (0.15, 0.68, 0.15)),   # green  (flat)
]
COV_CMAP = LinearSegmentedColormap.from_list('cov_custom', _cov_nodes, N=512)


# %%
# ── updated _make_coverage_pairplot ───────────────────────────────────────────
def _make_coverage_pairplot(params_cd, cov_cd, params_hpd, cov_hpd,
                             color_cd, suptitle, fname):
    n   = PARAM_DIM
    fig, axes = plt.subplots(n, n, figsize=(3.2*n, 3.0*n))

    sc_ref = None

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]

            if i == j:
                bin_w = abs(PARAM_HI[i] - PARAM_LO[i]) / N_BINS
                off   = bin_w * 0.18
                box_w = bin_w * 0.30

                for grps, shift, fc in [
                    (_bin_groups(params_cd[:,  i], cov_cd,  N_BINS, PARAM_LO[i], PARAM_HI[i]), -off, color_cd),
                    (_bin_groups(params_hpd[:, i], cov_hpd, N_BINS, PARAM_LO[i], PARAM_HI[i]), +off, COLOR_HPD),
                ]:
                    ax.boxplot(
                        [v for _, v in grps],
                        positions=[c + shift for c, _ in grps],
                        widths=box_w, patch_artist=True, manage_ticks=False,
                        boxprops=dict(facecolor=fc, alpha=0.65),
                        medianprops=dict(color='white', lw=1.5),
                        whiskerprops=dict(color=fc, lw=0.9),
                        capprops=dict(color=fc, lw=0.9),
                        flierprops=dict(marker='.', ms=2, color=fc, alpha=0.4),
                    )

                ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                           ls=LS_THRESHOLD, lw=LW_REF)
                ax.axvline(true_theta[i], color=COLOR_TRUTH,
                           ls=LS_TRUTH, lw=LW_REF * 0.7)
                ax.set_xlim(*_xlim(i))
                ax.set_ylim(0, 1.18)
                if j == 0:
                    ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
                else:
                    ax.set_yticklabels([])

            else:
                _params = params_cd  if i < j else params_hpd
                _cov    = cov_cd     if i < j else cov_hpd
                sc = ax.scatter(_params[:, j], _params[:, i],
                                c=_cov, cmap=COV_CMAP,
                                vmin=COV_VMIN, vmax=COV_VMAX,
                                s=SCATTER_S + 6, alpha=0.85, rasterized=True)
                sc_ref = sc_ref or sc
                ax.scatter(true_theta[j], true_theta[i],
                           marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                           color=COLOR_TRUTH, edgecolors='black',
                           linewidths=MARKER_EW + 0.3, zorder=10)
                ax.axhline(true_theta[i], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.5, alpha=0.5)
                ax.axvline(true_theta[j], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.5, alpha=0.5)
                ax.set_xlim(*_xlim(j))
                ax.set_ylim(*_ylim(i))
                if j == 0:
                    ax.set_ylabel(PARAM_NAMES[i], fontsize=FONT_SIZE_LABEL)
                else:
                    ax.set_yticklabels([])

            if i == n - 1:
                ax.set_xlabel(PARAM_NAMES[j], fontsize=FONT_SIZE_LABEL)
            else:
                ax.set_xticklabels([])

    axes[0, n-1].text(0.95, 0.95, 'CD', transform=axes[0, n-1].transAxes,
                      fontsize=FONT_SIZE_ANNOT + 1, ha='right', va='top',
                      color=color_cd, fontweight='bold')
    axes[n-1, 0].text(0.05, 0.05, 'HPD', transform=axes[n-1, 0].transAxes,
                      fontsize=FONT_SIZE_ANNOT + 1, ha='left', va='bottom',
                      color=COLOR_HPD, fontweight='bold')
    axes[0, 0].legend(handles=[
        Patch(facecolor=color_cd,  alpha=0.65, label='Conf. Region'),
        Patch(facecolor=COLOR_HPD, alpha=0.65, label='Cred. Region'),
        Line2D([0],[0], color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF, label='Nominal'),
    ], fontsize=FONT_SIZE_LEGEND - 1, loc='upper right')

    # ── colorbar: outside the grid, no axis resizing ──────────────────────────
    plt.tight_layout(rect=[0, 0, 0.85, 0.97])
    cbar_ax = fig.add_axes([0.88, 0.18, 0.025, 0.62])
    if sc_ref is not None:
        cbar = fig.colorbar(sc_ref, cax=cbar_ax)
        cbar.set_ticks([0.0, 0.15, 0.55, 0.85, 1.0])
        cbar.set_ticklabels(['0%', '15%', '55%', '85%', '100%'],
                            fontsize=FONT_SIZE_LEGEND)
        cbar.set_label(f'Coverage (nominal {CONFIDENCE_LEVEL:.0%})',
                       fontsize=FONT_SIZE_LABEL)

    fig.suptitle(suptitle, fontsize=FONT_SIZE_SUPTITLE, y=1.00)
    savefig(fname)
    plt.show()


# %%
_make_coverage_pairplot(
    params_cd  = s1_diag_params,
    cov_cd     = s1_mean_cov,
    params_hpd = s1_hpd_diag_params,
    cov_hpd    = s1_hpd_indic_r,
    color_cd   = COLOR_S1,
    suptitle   = f'{int(CONFIDENCE_LEVEL*100)}\\% Coverage Pairplot — {S1_LABEL}',
    fname      = 'fig8_coverage_pairplot_no_bias.pdf',
)

_make_coverage_pairplot(
    params_cd  = s2_diag_params,
    cov_cd     = s2_mean_cov,
    params_hpd = s2_hpd_diag_params,
    cov_hpd    = s2_hpd_indic_r,
    color_cd   = COLOR_S2,
    suptitle   = f'{int(CONFIDENCE_LEVEL*100)}\\% Coverage Pairplot — {S2_LABEL}',
    fname      = 'fig8_coverage_pairplot_bias.pdf',
)

# %%
# import torch
# import matplotlib.colors as mcolors

# GRID_RES = 40    # resolution per dim for 2D heatmaps
# N_DIAG   = 200   # points for 1D diagonal profiles
# LAM_N    = 500   # λ grid resolution for CDF curves


# # ── shared helpers ─────────────────────────────────────────────────────────────

# def _eval_sigmoid_params(calib, theta_np):
#     if theta_np.ndim == 1:
#         theta_np = theta_np[np.newaxis, :]
#     tn = calib._normalize_theta(theta_np.astype(np.float32))
#     device = next(calib.beta_net_.parameters()).device  # auto-detect CUDA vs CPU
#     with torch.no_grad():
#         beta = calib.beta_net_(torch.FloatTensor(tn).to(device))
#     mu_n = beta[:, 0].cpu().numpy()
#     lk   = beta[:, 1].cpu().numpy()
#     norm = getattr(calib, 'normalize', 'none')
#     if norm == 'mean-std':
#         mu = mu_n * calib.lambda_std_ + calib.lambda_mean_
#     elif norm in ('min-max', 'percentiles'):
#         mu = mu_n * (calib.lambda_hi_ - calib.lambda_lo_ + 1e-8) + calib.lambda_lo_
#     else:
#         mu = mu_n
#     return mu, np.exp(lk)


# def _sigmoid_cdf_curve(calib, theta_pt, lam_grid):
#     """F̃(λ | θ) over lam_grid for a single fixed θ."""
#     theta_pt = np.asarray(theta_pt).ravel()
#     X = np.column_stack([lam_grid, np.tile(theta_pt, (len(lam_grid), 1))])
#     return calib.predict_proba(X)[:, 1]


# def _centered_lam_grid(calib, theta_pt, ts_arr, n=LAM_N):
#     """Find the sigmoid midpoint for theta_pt and return a centred λ grid."""
#     lo, hi  = np.percentile(ts_arr, [0.01, 99.99])
#     probe   = np.linspace(lo, hi, 400)
#     cdf_p   = _sigmoid_cdf_curve(calib, theta_pt, probe)
#     mid_idx = int(np.argmin(np.abs(cdf_p - 0.50)))
#     hi9_idx = int(np.argmin(np.abs(cdf_p - 0.90)))
#     scale   = max(abs(probe[hi9_idx] - probe[mid_idx]) * 4.5,
#                   0.04 * (hi - lo))
#     return np.linspace(probe[mid_idx] - scale, probe[mid_idx] + scale, n)


# # ─── Plot 1: Sigmoid parameter pairplot ───────────────────────────────────────

# def _make_sigmoid_pairplot(calib, ref_params_np, suptitle, fname):
#     """
#     PARAM_DIM × PARAM_DIM pairplot of learned sigmoid parameters.
#       Upper triangle : μ(θ) heatmap
#       Lower triangle : κ(θ) heatmap
#       Diagonal       : 1D profiles of both vs each parameter
#     Other dims fixed at median of ref_params_np.
#     """
#     n   = PARAM_DIM
#     med = np.median(ref_params_np, axis=0)

#     # global colour ranges from a subsample of ref_params
#     rng  = np.random.default_rng(0)
#     sub  = ref_params_np[rng.choice(len(ref_params_np),
#                                     size=min(3000, len(ref_params_np)), replace=False)]
#     mu_g, kap_g  = _eval_sigmoid_params(calib, sub)
#     mu_lo,  mu_hi  = np.percentile(mu_g,  [1, 99])
#     kap_lo, kap_hi = np.percentile(kap_g, [1, 99])

#     fig, axes = plt.subplots(n, n, figsize=(3.5*n, 3.2*n))

#     for i in range(n):
#         for j in range(n):
#             ax = axes[i, j]

#             # ── diagonal: 1D profiles ─────────────────────────────────────────
#             if i == j:
#                 sweep = np.tile(med, (N_DIAG, 1))
#                 sweep[:, i] = np.linspace(PARAM_LO[i], PARAM_HI[i], N_DIAG)
#                 mu1, kap1 = _eval_sigmoid_params(calib, sweep)

#                 ax2 = ax.twinx()
#                 ax.plot(sweep[:, i],  mu1,  color='steelblue', lw=1.8)
#                 ax2.plot(sweep[:, i], kap1, color='coral',     lw=1.8, ls='--')
#                 ax.axvline(true_theta[i], color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF*0.8)
#                 ax.set_xlim(*_xlim(i))
#                 ax.tick_params(axis='y', labelcolor='steelblue', labelsize=7)
#                 ax2.tick_params(axis='y', labelcolor='coral',     labelsize=7)
#                 if j == 0:
#                     ax.set_ylabel('mu(theta)', color='steelblue', fontsize=FONT_SIZE_LABEL-1)
#                 if j == n - 1:
#                     ax2.set_ylabel('kappa(theta)', color='coral', fontsize=FONT_SIZE_LABEL-1)
#                 else:
#                     ax2.set_yticklabels([])

#             # ── upper triangle: μ(θ) heatmap ──────────────────────────────────
#             elif i < j:
#                 gi = np.linspace(PARAM_LO[i], PARAM_HI[i], GRID_RES)
#                 gj = np.linspace(PARAM_LO[j], PARAM_HI[j], GRID_RES)
#                 GI, GJ = np.meshgrid(gi, gj, indexing='ij')
#                 th = np.tile(med, (GRID_RES**2, 1))
#                 th[:, i], th[:, j] = GI.ravel(), GJ.ravel()
#                 vals, _ = _eval_sigmoid_params(calib, th)
#                 ax.pcolormesh(gj, gi, vals.reshape(GRID_RES, GRID_RES),
#                               cmap='viridis', vmin=mu_lo, vmax=mu_hi,
#                               shading='auto', rasterized=True)
#                 ax.scatter(true_theta[j], true_theta[i],
#                            marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
#                            color=COLOR_TRUTH, edgecolors='black',
#                            linewidths=MARKER_EW, zorder=10)
#                 ax.set_xlim(*_xlim(j));  ax.set_ylim(*_ylim(i))

#             # ── lower triangle: κ(θ) heatmap ──────────────────────────────────
#             else:
#                 gi = np.linspace(PARAM_LO[i], PARAM_HI[i], GRID_RES)
#                 gj = np.linspace(PARAM_LO[j], PARAM_HI[j], GRID_RES)
#                 GI, GJ = np.meshgrid(gi, gj, indexing='ij')
#                 th = np.tile(med, (GRID_RES**2, 1))
#                 th[:, i], th[:, j] = GI.ravel(), GJ.ravel()
#                 _, vals = _eval_sigmoid_params(calib, th)
#                 ax.pcolormesh(gj, gi, vals.reshape(GRID_RES, GRID_RES),
#                               cmap='plasma', vmin=kap_lo, vmax=kap_hi,
#                               shading='auto', rasterized=True)
#                 ax.scatter(true_theta[j], true_theta[i],
#                            marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
#                            color=COLOR_TRUTH, edgecolors='black',
#                            linewidths=MARKER_EW, zorder=10)
#                 ax.set_xlim(*_xlim(j));  ax.set_ylim(*_ylim(i))

#             # ── shared axis labels ─────────────────────────────────────────────
#             if i == n - 1:
#                 ax.set_xlabel(PARAM_NAMES[j], fontsize=FONT_SIZE_LABEL)
#             else:
#                 ax.set_xticklabels([])
#             if i != j:
#                 if j == 0:
#                     ax.set_ylabel(PARAM_NAMES[i], fontsize=FONT_SIZE_LABEL)
#                 else:
#                     ax.set_yticklabels([])

#     axes[0, n-1].text(0.96, 0.96, 'mu(theta)', transform=axes[0, n-1].transAxes,
#                       ha='right', va='top', fontsize=FONT_SIZE_ANNOT+1,
#                       color='steelblue', fontweight='bold')
#     axes[n-1, 0].text(0.04, 0.04, 'kappa(theta)', transform=axes[n-1, 0].transAxes,
#                       ha='left', va='bottom', fontsize=FONT_SIZE_ANNOT+1,
#                       color='coral', fontweight='bold')

#     plt.tight_layout(rect=[0, 0, 0.90, 0.97])
#     for pos, cmap, lo, hi, lbl in [
#         ([0.91, 0.55, 0.022, 0.36], 'viridis', mu_lo,  mu_hi,  'μ(θ)'),
#         ([0.91, 0.09, 0.022, 0.36], 'plasma',  kap_lo, kap_hi, 'κ(θ)'),
#     ]:
#         cax = fig.add_axes(pos)
#         fig.colorbar(plt.cm.ScalarMappable(
#             cmap=cmap, norm=mcolors.Normalize(lo, hi)),
#             cax=cax).set_label(lbl, fontsize=FONT_SIZE_LABEL-1)

#     fig.suptitle(suptitle, fontsize=FONT_SIZE_SUPTITLE, y=1.00)
#     savefig(fname)
#     plt.show()


# _eg = eval_grid.numpy() if hasattr(eval_grid, 'numpy') else np.asarray(eval_grid)

# _make_sigmoid_pairplot(
#     calib        = s1_model.calibration_model[f'{CONFIDENCE_LEVEL:.2f}'],
#     ref_params_np= np.asarray(s1_model.parameters_calib),
#     suptitle     = f'Sigmoid Parameters mu(theta) / kappa(theta) — {S1_LABEL}',
#     fname        = 'fig_sigmoid_params_no_bias.pdf',
# )
# _make_sigmoid_pairplot(
#     calib        = s2_model.calibration_model[f'{CONFIDENCE_LEVEL:.2f}'],
#     ref_params_np= np.asarray(s2_model.parameters_calib),
#     suptitle     = f'Sigmoid Parameters mu(theta) / kappa(theta) — {S2_LABEL}',
#     fname        = 'fig_sigmoid_params_bias.pdf',
# )


# # ─── Plot 2: Fitted sigmoid CDFs at truth vs focal point ──────────────────────

# def _make_sigmoid_cdf_plot(calib, ts_arr, true_theta, focal_pt, color, suptitle, fname):
#     _alpha   = 1.0 - CONFIDENCE_LEVEL
#     focal_pt = np.asarray(focal_pt).ravel()

#     # build λ grids centred on each θ, then take union
#     g_true  = _centered_lam_grid(calib, true_theta, ts_arr)
#     g_focal = _centered_lam_grid(calib, focal_pt,   ts_arr)
#     lam = np.linspace(min(g_true[0], g_focal[0]),
#                       max(g_true[-1], g_focal[-1]), LAM_N)

#     cdf_true  = _sigmoid_cdf_curve(calib, true_theta, lam)
#     cdf_focal = _sigmoid_cdf_curve(calib, focal_pt,   lam)

#     # annotate p-values at the observed λ (midpoint of each curve as proxy)
#     obs_idx_t = int(np.argmin(np.abs(cdf_true  - 0.5)))
#     obs_idx_f = int(np.argmin(np.abs(cdf_focal - 0.5)))

#     fig, ax = plt.subplots(figsize=(5.5, 3.8))

#     ax.plot(lam, cdf_true,  color=color, lw=2.2, ls='-',
#             label=r'$\theta^*$ (truth)')
#     ax.plot(lam, cdf_focal, color=color, lw=2.2, ls='--',
#             label=r'$\hat{\theta}$ (focal point)')
#     ax.axhline(_alpha, color='#555555', lw=1.2, ls=':',
#                label=fr'$\alpha = {_alpha:.2f}$')

#     # μ markers (midpoints)
#     for idx, ls in [(obs_idx_t, '-'), (obs_idx_f, '--')]:
#         ax.plot([lam[idx]]*2, [0, 0.5], color=color, lw=0.8,
#                 ls=ls, alpha=0.45)
#         ax.plot(lam[idx], 0.5, 'o', ms=5, color=color,
#                 markeredgecolor='white', markeredgewidth=0.6, zorder=5)

#     ax.set_xlabel(r'test statistic $\lambda(\theta,\, x)$', fontsize=FONT_SIZE_LABEL)
#     ax.set_ylabel(r'$\hat{F}(\lambda \mid \theta)$',        fontsize=FONT_SIZE_LABEL)
#     ax.set_xlim(lam[0], lam[-1])
#     ax.set_ylim(-0.02, 1.10)
#     ax.set_xticks([])
#     ax.yaxis.set_ticks([0.0, _alpha, 0.25, 0.5, 0.75, 1.0])
#     ax.tick_params(labelsize=9)
#     ax.legend(fontsize=FONT_SIZE_LEGEND, loc='upper left', framealpha=0.85)
#     ax.spines[['top', 'right']].set_visible(False)
#     ax.set_title(suptitle, fontsize=FONT_SIZE_TITLE)

#     plt.tight_layout()
#     savefig(fname)
#     plt.show()


# _ts_s1 = np.asarray(s1_model.test_statistics_calib).ravel()
# _ts_s2 = np.asarray(s2_model.test_statistics_calib).ravel()
# _fp    = np.asarray(s1_res['focal_point']).ravel()   # focal_point is already (PARAM_DIM,)

# _make_sigmoid_cdf_plot(
#     calib      = s1_model.calibration_model[f'{CONFIDENCE_LEVEL:.2f}'],
#     ts_arr     = _ts_s1,
#     true_theta = np.asarray(true_theta).ravel(),
#     focal_pt   = _fp,
#     color      = COLOR_S1,
#     suptitle   = f'Fitted Sigmoid CDF — {S1_LABEL}',
#     fname      = 'fig_sigmoid_cdf_no_bias.pdf',
# )
# _make_sigmoid_cdf_plot(
#     calib      = s2_model.calibration_model[f'{CONFIDENCE_LEVEL:.2f}'],
#     ts_arr     = _ts_s2,
#     true_theta = np.asarray(true_theta).ravel(),
#     focal_pt   = _fp,
#     color      = COLOR_S2,
#     suptitle   = f'Fitted Sigmoid CDF — {S2_LABEL}',
#     fname      = 'fig_sigmoid_cdf_bias.pdf',
# )


# %% [markdown]
# ---
# # SECTION: Selected Star Properties
# ## Figure 1 — XP Spectrum

# %%
fig, ax = plt.subplots(figsize=FIG_SIZE_SPECTRUM)

ax.plot(xp_sampling_grid, _flux / 1e-16, color=COLOR_SPECTRUM, lw=LW_CURVE)

ax.set_xlabel('Wavelength (nm)', fontsize=FONT_SIZE_LABEL)
ax.set_ylabel(r'Flux ($10^{-16}$ W nm$^{-1}$ m$^{-2}$)', fontsize=FONT_SIZE_LABEL)

_star_label = 'Sun-like Star\n' + '\n'.join(
    f'{n} = {v:.2f}' for n, v in zip(PARAM_NAMES, true_theta)
)
ax.legend(
    handles=[mlines.Line2D(
        [], [], linestyle='None',
        marker=MARKER_TRUTH,
        markersize=np.sqrt(MARKER_SIZE_SM),
        markerfacecolor=COLOR_TRUTH,
        markeredgecolor='black',
        markeredgewidth=MARKER_EW,
        label=_star_label,
    )],
    fontsize=FONT_SIZE_LEGEND, loc='upper right', frameon=True, fancybox=True,
)
ax.set_title('Gaia XP Spectrum of Sun-like Star', fontsize=FONT_SIZE_TITLE)

ax.margins(x=0.01)
plt.tight_layout()
savefig('fig1_spectrum.pdf')
plt.show()


# %%
fig, ax = plt.subplots(figsize=FIG_SIZE_DIST_2COL)

sc = ax.scatter(
    y_train_all[:, 1], y_train_all[:, 0],   # TEFF, LOGG
    c=y_train_all[:, 2],                      # FE_H
    cmap='coolwarm', s=1.5, alpha=0.4,
    rasterized=True,
)
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label(PARAM_NAMES[2], fontsize=FONT_SIZE_LABEL)
cbar.ax.tick_params(labelsize=FONT_SIZE_TICK)

ax.scatter(
    true_theta[1], true_theta[0],
    marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
    color=COLOR_TRUTH, edgecolors='black', linewidths=MARKER_EW + 0.3,
    zorder=10, label='Sun-like Star',
)

ax.set_xlabel(PARAM_NAMES[1], fontsize=FONT_SIZE_LABEL)
ax.set_ylabel(PARAM_NAMES[0], fontsize=FONT_SIZE_LABEL)
ax.set_xlim(PARAM_HI[1], PARAM_LO[1])   # TEFF inverted
ax.set_ylim(PARAM_HI[0], PARAM_LO[0])   # log g inverted
ax.set_title('Kiel Diagram of Cross-Matched Data', fontsize=FONT_SIZE_TITLE)
ax.legend(fontsize=FONT_SIZE_LEGEND)

plt.tight_layout()
savefig('fig_kiel_feh.pdf')
plt.show()

# %% [markdown]
# ---
# # SECTION: Data Distributions
# ## Figure 2 — No Selection Bias Training Distribution (log g vs T_eff)

# %%
# ── KDE subsampling for distribution plots ────────────────────────────────────
KDE_SUB_N    = 25_000   # max points passed to sns.kdeplot; None to use all
KDE_SUB_SEED = SEED

def _kde_sub(arr, n=KDE_SUB_N, seed=KDE_SUB_SEED):
    if n is None or len(arr) <= n:
        return arr
    rng = np.random.default_rng(seed)
    return arr[rng.choice(len(arr), n, replace=False)]

_y_train_kde    = _kde_sub(y_train_all)
_y_pristine_kde = _kde_sub(y_train_pristine)

# %%
# Indices for log g (0) and T_eff (1)
_d_x, _d_y = 1, 0   # T_eff on x-axis, log g on y-axis

fig, ax = plt.subplots(figsize=FIG_SIZE_DIST_2COL)

sns.kdeplot(
    x=_y_train_kde[:, _d_x], y=_y_train_kde[:, _d_y], ax=ax,
    fill=True, color=COLOR_TRAIN_BG, thresh=KDE_THRESH,
    levels=KDE_LEVELS, alpha=ALPHA_KDE_FILL,
)

# sns.kdeplot(
#     x=_y_train_kde[:, _d_x], y=_y_train_kde[:, _d_y], ax=ax,
#     fill=True, cmap=KDE_CMAP_TRAIN, thresh=KDE_THRESH,
#     levels=KDE_LEVELS, alpha=ALPHA_KDE_FILL + 0.5,
# )
# sns.kdeplot(
#     x=y_train_all[:, _d_x], y=y_train_all[:, _d_y], ax=ax,
#     fill=False, color=COLOR_S1, thresh=KDE_THRESH,
#     levels=KDE_LEVELS, linewidths=LW_REF * 0.8,
# )

# Mark the selected star
ax.scatter(
    true_theta[_d_x], true_theta[_d_y],
    marker=MARKER_TRUTH, s=MARKER_SIZE_SM * 1.2,
    color=COLOR_TRUTH, edgecolors='black', linewidths=MARKER_EW + 0.3,
    zorder=10, label='Sun-like Star',
)

ax.set_xlabel(PARAM_NAMES[_d_x], fontsize=FONT_SIZE_LABEL)
ax.set_ylabel(PARAM_NAMES[_d_y], fontsize=FONT_SIZE_LABEL)
ax.set_xlim(PARAM_HI[_d_x], PARAM_LO[_d_x])
ax.set_ylim(PARAM_HI[_d_y], PARAM_LO[_d_y])  # log g inverted
ax.set_title(f'{S1_LABEL} — No Training and Target Distribution Shift', fontsize=FONT_SIZE_TITLE)
#ax.legend(fontsize=FONT_SIZE_LEGEND, loc = "upper left", frameon=True, fancybox=True)
ax.legend(handles=[
    Patch(facecolor=COLOR_TRAIN_BG,   alpha=ALPHA_KDE_FILL + 0.1, label="Good Quality Stars (Training +Target + Calibration)"),
    Line2D([0], [0], marker=MARKER_TRUTH, color='w',
           markerfacecolor=COLOR_TRUTH, markersize=10,
           markeredgecolor='black', label='Sun-like Star'),
], fontsize=FONT_SIZE_LEGEND, loc = "upper left", frameon=True, fancybox=True)

plt.tight_layout()
savefig('fig2_dist_no_bias.pdf')
plt.show()

# %% [markdown]
# ## Figure 3 — Selection Bias Data Distribution (overlay)

# %%
fig, ax = plt.subplots(figsize=FIG_SIZE_DIST_2COL)

# Good labels (background)
sns.kdeplot(
    x=_y_train_kde[:, _d_x], y=_y_train_kde[:, _d_y], ax=ax,
    fill=True, color=COLOR_TRAIN_BG, thresh=KDE_THRESH,
    levels=KDE_LEVELS, alpha=ALPHA_KDE_FILL,
)
# sns.kdeplot(
#     x=_y_train_kde[:, _d_x], y=_y_train_kde[:, _d_y], ax=ax,
#     fill=False, color=COLOR_TRAIN_BG, thresh=KDE_THRESH,
#     levels=KDE_LEVELS, linewidths=LW_REF * 0.8, linestyles='--',
# )

# Pristine / selection-biased labels (overlay)
sns.kdeplot(
    x=_y_pristine_kde[:, _d_x], y=_y_pristine_kde[:, _d_y], ax=ax,
    fill=True, color=COLOR_BIAS_OVERLAY, thresh=KDE_THRESH_BIAS,
    levels=KDE_LEVELS, alpha=ALPHA_OVERLAY,
)
# sns.kdeplot(
#     x=_y_pristine_kde[:, _d_x], y=_y_pristine_kde[:, _d_y], ax=ax,
#     fill=False, color=COLOR_BIAS_OVERLAY, thresh=KDE_THRESH,
#     levels=KDE_LEVELS, linewidths=LW_REF * 0.8,
# )

ax.scatter(
    true_theta[_d_x], true_theta[_d_y],
    marker=MARKER_TRUTH, s=MARKER_SIZE_SM * 1.2,
    color=COLOR_TRUTH, edgecolors='black', linewidths=MARKER_EW + 0.3,
    zorder=10,
)

ax.set_xlabel(PARAM_NAMES[_d_x], fontsize=FONT_SIZE_LABEL)
ax.set_ylabel(PARAM_NAMES[_d_y], fontsize=FONT_SIZE_LABEL)
ax.set_xlim(PARAM_HI[_d_x], PARAM_LO[_d_x])
ax.set_ylim(PARAM_HI[_d_y], PARAM_LO[_d_y])
ax.set_title('Selection Bias: Training and Target Distribution Shift', fontsize=FONT_SIZE_TITLE)

ax.legend(handles=[
    Patch(facecolor=COLOR_TRAIN_BG,   alpha=ALPHA_KDE_FILL + 0.1, label="Good Quality Stars (Target + Calibration)"),
    Patch(facecolor=COLOR_BIAS_OVERLAY, alpha=ALPHA_OVERLAY,       label="Pristine Quality Stars (Training)"),
    Line2D([0], [0], marker=MARKER_TRUTH, color='w',
           markerfacecolor=COLOR_TRUTH, markersize=10,
           markeredgecolor='black', label='Sun-like Star'),
], fontsize=FONT_SIZE_LEGEND, loc = "upper left", frameon=True, fancybox=True)

plt.tight_layout()
savefig('fig3_dist_bias_overlay.pdf')
plt.show()

# %%


# %% [markdown]
# ---
# # SECTION: 1-D Confidence Distributions & Marginal Posteriors
# ## Figure 4 — 1D Confidence Distributions (both settings, all parameters)

# %%
COLOR_TRUTH          = "yellow"

# %%
fig, axes = plt.subplots(
    2, PARAM_DIM,
    figsize=(FIG_SIZE_1D_PANEL[0] * PARAM_DIM, FIG_SIZE_1D_PANEL[1] * 2),
    sharey='row',
)

for row_i, (res, posterior, label, color) in enumerate([
    (s1_res, s1_posterior, S1_LABEL, COLOR_S1),
    (s2_res, s2_posterior, S2_LABEL, COLOR_S2),
]):
    for d in range(PARAM_DIM):
        ax = axes[row_i, d]

        # LF2I confidence distribution
        _pvals = res['oat_pvals'][0, d]
        _grid  = res['oat_grid'][d]
        ax.plot(_grid, _pvals, color=color, lw=LW_CURVE, label='Confidence Distribution')
        ax.fill_between(
            _grid, _pvals, alpha=ALPHA_REGION * 0.6, color=color,
            where=(_pvals >= 1 - CONFIDENCE_LEVEL),
        )
        ax.axhline(1 - CONFIDENCE_LEVEL, color=COLOR_THRESHOLD,
                   ls=LS_THRESHOLD, lw=LW_REF, label=f'={1-CONFIDENCE_LEVEL:.2f}')

        # Marginal posterior KDE
        with torch.no_grad():
            _samp_all = posterior.sample((5_000,), x=x_obs[0]).numpy()
        _xr  = np.linspace(PARAM_LO[d], PARAM_HI[d], 400)
        _kde = gaussian_kde(_samp_all[:, d])(_xr)
        _kde_n = _kde / _kde.max()
        ax.plot(_xr, _kde_n, color=COLOR_HPD, lw=LW_CURVE, ls='--', label='Posterior')

        ax.axvline(true_theta[d],  color=COLOR_TRUTH, ls=LS_TRUTH,  lw=LW_REF)
        ax.axvline(res['focal_point'][d], color=COLOR_FOCAL, ls=LS_FOCAL, lw=LW_REF)

        ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
        ax.set_ylim(-0.02, 1.15)
        ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
        if d == 0:
            ax.set_ylabel('p-value / norm. density', fontsize=FONT_SIZE_LABEL)
            ax.text(-0.25, 0.5, label, transform=ax.transAxes,
                    fontsize=FONT_SIZE_ANNOT + 1, rotation=90,
                    va='center', ha='right', color=color, fontweight='bold')
        if row_i == 0 and d == PARAM_DIM - 1:
            ax.legend(fontsize=FONT_SIZE_LEGEND, loc='upper right')

# Column titles
for d in range(PARAM_DIM):
    axes[0, d].set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)

fig.suptitle(
    f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence Distributions vs Posteriors',
    fontsize=FONT_SIZE_SUPTITLE, y=1.01,
)
plt.tight_layout()
savefig('fig4_1d_cd_both_settings.pdf')
plt.show()

# %% [markdown]
# ---
# # SECTION: 1-D Confidence Intervals & Credible Intervals
# ## Figure 5 — 1D Interval Summary (both settings)

# %%
fig, axes = plt.subplots(
    1, PARAM_DIM,
    figsize=(FIG_SIZE_1D_PANEL[0] * PARAM_DIM, FIG_SIZE_1D_PANEL[1]),
    sharey=True,
)

y_positions = {
    f'{S1_LABEL} CD': 3,
    f'{S2_LABEL} CD': 1,
    f'{S1_LABEL} HPD':  2,
    f'{S2_LABEL} HPD':  0,
}
height = 0.35

for d in range(PARAM_DIM):
    ax = axes[d]

    for (res, hpd_pts, color, lf2i_label, hpd_label) in [
        (s1_res, s1_res['hpd_pts'], COLOR_S1, f'{S1_LABEL} CD', f'{S1_LABEL} HPD'),
        (s2_res, s2_res['hpd_pts'], COLOR_S2, f'{S2_LABEL} CD', f'{S2_LABEL} HPD'),
    ]:
        # LF2I OAT interval
        _iv = res['oat_ivs'][0][d]   # [lo, hi]
        y_l = y_positions[lf2i_label]
        ax.barh(y_l, _iv[1] - _iv[0], left=_iv[0],
                height=height, color=color, alpha=ALPHA_REGION + 0.1)
        ax.scatter(res['focal_point'][d], y_l,
                   marker=MARKER_FOCAL, s=MARKER_SIZE_SM,
                   color=COLOR_FOCAL, edgecolors='black',
                   linewidths=MARKER_EW, zorder=5)

        # HPD interval
        _hlo, _hhi = hpd_pts[:, d].min(), hpd_pts[:, d].max()
        y_h = y_positions[hpd_label]
        ax.barh(y_h, _hhi - _hlo, left=_hlo,
                height=height, color=COLOR_HPD, alpha=ALPHA_REGION)

    # Truth
    ax.axvline(true_theta[d], color=COLOR_TRUTH,
               ls=LS_TRUTH, lw=LW_REF + 0.3, zorder=10, label='Truth')

    ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
    ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
    ax.set_yticks(list(y_positions.values()))
    if d == 0:
        ax.set_yticklabels(list(y_positions.keys()), fontsize=FONT_SIZE_TICK)
    ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)

axes[PARAM_DIM - 1].legend(
    handles=[
        Patch(facecolor=COLOR_S1,   alpha=ALPHA_REGION + 0.1, label=f'{S1_LABEL} CD'),
        Patch(facecolor=COLOR_S2,   alpha=ALPHA_REGION + 0.1, label=f'{S2_LABEL} CD'),
        Patch(facecolor=COLOR_HPD,  alpha=ALPHA_REGION,       label='HPD'),
        Line2D([0],[0], color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF, label='Truth'),
    ],
    fontsize=FONT_SIZE_LEGEND, loc='upper left',
)

fig.suptitle(
    f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence Intervals vs Credible Intervals',
    fontsize=FONT_SIZE_SUPTITLE,
)
plt.tight_layout()
savefig('fig5_1d_intervals_both.pdf')
plt.show()

# %% [markdown]
# ---
# # SECTION: 2-D Confidence Region & Posterior Pairplots
# ## Figure 6 — 2D OAT Confidence Region Pairplot (Setting 1)

# %%
COLOR_TRUTH          = "yellow"

# %%
def make_pairplot_2d(res, posterior, label, color, title, fname):
    """NxN pairplot: diagonal = OAT p-value curve, off-diagonal = OAT 2D slice + HPD scatter."""
    _rng_bg = np.random.default_rng(SEED)
    _bg_idx = _rng_bg.choice(len(y_train_all), size=min(TRAIN_BG_SUB, len(y_train_all)), replace=False)
    y_bg    = y_train_all[_bg_idx]

    fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=FIG_SIZE_PAIRPLOT)

    for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
        ax    = axes[row, col]
        c_lo  = PARAM_BOUNDS[PARAM_NAMES[col]]['low']
        c_hi  = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
        r_lo  = PARAM_BOUNDS[PARAM_NAMES[row]]['low']
        r_hi  = PARAM_BOUNDS[PARAM_NAMES[row]]['high']

        if row == col:
            _xr  = np.linspace(r_lo, r_hi, 400)

            # Training background
            _td  = gaussian_kde(y_bg[:, row])(_xr)
            _td /= _td.max()
            ax.fill_between(_xr, _td, alpha=ALPHA_BG, color=COLOR_TRAIN_BG)
            ax.plot(_xr, _td, color=COLOR_TRAIN_BG, lw=LW_CURVE * 0.7, alpha=0.5)

            # HPD marginal KDE
            _pd  = gaussian_kde(res['hpd_pts'][:, row])(_xr)
            _pd /= _pd.max()
            ax.fill_between(_xr, _pd, alpha=ALPHA_REGION * 0.7, color=COLOR_HPD)
            ax.plot(_xr, _pd, color=COLOR_HPD, lw=LW_CURVE)

            # OAT p-value curve
            _pv = res['oat_pvals'][0, row]
            _gv = res['oat_grid'][row]
            ax.plot(_gv, _pv, color=color, lw=LW_CURVE)
            ax.axhline(1 - CONFIDENCE_LEVEL, color=COLOR_THRESHOLD,
                       ls=LS_THRESHOLD, lw=LW_REF * 0.8)

            ax.axvline(true_theta[row],         color=COLOR_TRUTH, ls=LS_TRUTH,  lw=LW_REF)
            ax.axvline(res['focal_point'][row],  color=COLOR_FOCAL, ls=LS_FOCAL,  lw=LW_REF)
            ax.set_xlim(r_lo, r_hi)
            ax.set_ylim(-0.02, 1.15)
        else:
            # Training background KDE
            sns.kdeplot(
                x=y_bg[:, col], y=y_bg[:, row], ax=ax,
                fill=True, color=COLOR_TRAIN_BG, thresh=KDE_THRESH,
                levels=25, alpha=ALPHA_BG,
            )
            # OAT 2D slice
            _pts = res['oat_2d'][(min(row, col), max(row, col))]
            ax.scatter(_pts[:, col], _pts[:, row],
                       s=SCATTER_S, alpha=ALPHA_SCATTER_PTS, color=color)
            # HPD scatter
            ax.scatter(res['hpd_pts'][:, col], res['hpd_pts'][:, row],
                       s=SCATTER_S, alpha=ALPHA_SCATTER_PTS, color=COLOR_HPD)
            # Truth + focal
            ax.scatter(true_theta[col], true_theta[row],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM-100, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=6)
            ax.scatter(res['focal_point'][col], res['focal_point'][row],
                       marker=MARKER_FOCAL, s=MARKER_SIZE_SM-100, color=COLOR_FOCAL,
                       edgecolors='black', linewidths=MARKER_EW, zorder=6)
            ax.set_xlim(c_lo, c_hi)
            ax.set_ylim(r_lo, r_hi)

        if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col], fontsize=FONT_SIZE_LABEL)
        if col == 0:             ax.set_ylabel(PARAM_NAMES[row], fontsize=FONT_SIZE_LABEL)
        ax.tick_params(labelsize=FONT_SIZE_TICK)

    axes[0, PARAM_DIM - 1].legend(handles=[
        Patch(facecolor=color,       alpha=ALPHA_SCATTER_PTS, label=f'CD ({label})'),
        Patch(facecolor=COLOR_HPD,   alpha=ALPHA_SCATTER_PTS, label='HPD'),
        Patch(facecolor=COLOR_TRAIN_BG, alpha=ALPHA_BG,       label='Training'),
        Line2D([0],[0], marker=MARKER_TRUTH, color='w', markerfacecolor=COLOR_TRUTH,
               markersize=9, markeredgecolor='black', label='Sun-like Star'),
        Line2D([0],[0], marker=MARKER_FOCAL, color='w', markerfacecolor=COLOR_FOCAL,
               markersize=9, markeredgecolor='black', label='Focal point'),
    ], fontsize=FONT_SIZE_LEGEND, loc='upper right')

    fig.suptitle(title, fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(fname)
    plt.show()

make_pairplot_2d(
    s1_res, s1_posterior, S1_LABEL, COLOR_S1,
    f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence Regions vs HPD — {S1_LABEL}',
    'fig6a_pairplot_no_bias.pdf',
)

# %%
INVERT_PARAM = {
    PARAM_NAMES[0]: True,   # log g
    PARAM_NAMES[1]: True,   # T_eff
    PARAM_NAMES[2]: False,  # [Fe/H]
}

def make_pairplot_2d(res, posterior, label, color, title, fname):
    """NxN pairplot: diagonal = OAT p-value curve, off-diagonal = OAT 2D slice + HPD scatter."""
    _rng_bg = np.random.default_rng(SEED)
    _bg_idx = _rng_bg.choice(len(y_train_all), size=min(TRAIN_BG_SUB, len(y_train_all)), replace=False)
    y_bg    = y_train_all[_bg_idx]

    fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=FIG_SIZE_PAIRPLOT)

    for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
        ax   = axes[row, col]
        c_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low']
        c_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
        r_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low']
        r_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']

        c_lim = (c_hi, c_lo) if INVERT_PARAM[PARAM_NAMES[col]] else (c_lo, c_hi)
        r_lim = (r_hi, r_lo) if INVERT_PARAM[PARAM_NAMES[row]] else (r_lo, r_hi)

        if row == col:
            _xr  = np.linspace(r_lo, r_hi, 400)

            # Training background
            _td  = gaussian_kde(y_bg[:, row])(_xr)
            _td /= _td.max()
            ax.fill_between(_xr, _td, alpha=ALPHA_BG, color=COLOR_TRAIN_BG)
            ax.plot(_xr, _td, color=COLOR_TRAIN_BG, lw=LW_CURVE * 0.7, alpha=0.5)

            # HPD marginal KDE
            _pd  = gaussian_kde(res['hpd_pts'][:, row])(_xr)
            _pd /= _pd.max()
            ax.fill_between(_xr, _pd, alpha=ALPHA_REGION * 0.7, color=COLOR_HPD)
            ax.plot(_xr, _pd, color=COLOR_HPD, lw=LW_CURVE)

            # OAT p-value curve
            _pv = res['oat_pvals'][0, row]
            _gv = res['oat_grid'][row]
            ax.plot(_gv, _pv, color=color, lw=LW_CURVE)
            ax.axhline(1 - CONFIDENCE_LEVEL, color=COLOR_THRESHOLD,
                       ls=LS_THRESHOLD, lw=LW_REF * 0.8)

            ax.axvline(true_theta[row],        color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF)
            ax.axvline(res['focal_point'][row], color=COLOR_FOCAL, ls=LS_FOCAL, lw=LW_REF)
            ax.set_xlim(*c_lim)
            ax.set_ylim(-0.02, 1.15)
        else:
            # Training background KDE
            sns.kdeplot(
                x=y_bg[:, col], y=y_bg[:, row], ax=ax,
                fill=True, color=COLOR_TRAIN_BG, thresh=KDE_THRESH,
                levels=KDE_LEVELS, alpha=ALPHA_BG,
            )
            # OAT 2D slice
            _pts = res['oat_2d'][(min(row, col), max(row, col))]
            ax.scatter(_pts[:, col], _pts[:, row],
                       s=SCATTER_S, alpha=ALPHA_SCATTER_PTS, color=color)
            # HPD scatter
            ax.scatter(res['hpd_pts'][:, col], res['hpd_pts'][:, row],
                       s=SCATTER_S, alpha=ALPHA_SCATTER_PTS, color=COLOR_HPD)
            # Truth + focal
            ax.scatter(true_theta[col], true_theta[row],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM - 100, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=6)
            ax.scatter(res['focal_point'][col], res['focal_point'][row],
                       marker=MARKER_FOCAL, s=MARKER_SIZE_SM - 100, color=COLOR_FOCAL,
                       edgecolors='black', linewidths=MARKER_EW, zorder=6)
            ax.set_xlim(*c_lim)
            ax.set_ylim(*r_lim)

        if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col], fontsize=FONT_SIZE_LABEL)
        if col == 0:             ax.set_ylabel(PARAM_NAMES[row], fontsize=FONT_SIZE_LABEL)
        ax.tick_params(labelsize=FONT_SIZE_TICK)

    axes[0, PARAM_DIM - 1].legend(handles=[
        Patch(facecolor=color,          alpha=ALPHA_SCATTER_PTS, label=f'Confidence Region'),
        Patch(facecolor=COLOR_HPD,      alpha=ALPHA_SCATTER_PTS, label='Credible Region'),
        Patch(facecolor=COLOR_TRAIN_BG, alpha=ALPHA_BG,          label='Training'),
        Line2D([0], [0], marker=MARKER_TRUTH, color='w', markerfacecolor=COLOR_TRUTH,
               markersize=9, markeredgecolor='black', label='Sun-like Star'),
        Line2D([0], [0], marker=MARKER_FOCAL, color='w', markerfacecolor=COLOR_FOCAL,
               markersize=9, markeredgecolor='black', label='Focal point'),
    ], fontsize=FONT_SIZE_LEGEND, loc='upper right')

    fig.suptitle(title, fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(fname)
    plt.show()


make_pairplot_2d(
    s1_res, s1_posterior, S1_LABEL, COLOR_S1,
    f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence Regions vs Credible Regions — {S1_LABEL}',
    'fig6a_pairplot_no_bias.pdf',
)

# %% [markdown]
# ## Figure 6b — 2D Pairplot (Selection Bias)

# %%
make_pairplot_2d(
    s2_res, s2_posterior, S2_LABEL, COLOR_S2,
    f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence Region vs Credible Region — {S2_LABEL}',
    'fig6b_pairplot_bias.pdf',
)

# %% [markdown]
# ---
# # SECTION: 1-D Coverage Plots
# ## Figure 7 — 1D Coverage: LF2I vs HPD (both settings)

# %%
fig, axes = plt.subplots(
    2, PARAM_DIM,
    figsize=FIG_SIZE_COV_1D,
    sharey=True, sharex='col',
)

for row_i, (lf2i_params, lf2i_cov, hpd_params, hpd_cov, label, color) in enumerate([
    (s1_diag_params, s1_mean_cov, s1_hpd_diag_params, s1_hpd_indic_r, S1_LABEL, COLOR_S1),
    (s2_diag_params, s2_mean_cov, s2_hpd_diag_params, s2_hpd_indic_r, S2_LABEL, COLOR_S2),
]):
    for d in range(PARAM_DIM):
        ax = axes[row_i, d]

        # LF2I coverage curve
        _si_l = np.argsort(lf2i_params[:, d])
        _ns_l = max(1, int(COV_SMOOTH_FRAC * len(_si_l)))
        ax.plot(
            lf2i_params[_si_l, d],
            uniform_filter1d(lf2i_cov[_si_l], _ns_l),
            color=color, lw=LW_CURVE, label='CD',
        )
        ax.fill_between(
            lf2i_params[_si_l, d],
            uniform_filter1d(lf2i_cov[_si_l], _ns_l),
            CONFIDENCE_LEVEL, alpha=ALPHA_REGION * 0.5, color=color,
        )

        # HPD coverage curve
        _si_h = np.argsort(hpd_params[:, d])
        _ns_h = max(1, int(COV_SMOOTH_FRAC * len(_si_h)))
        ax.plot(
            hpd_params[_si_h, d],
            uniform_filter1d(hpd_cov[_si_h], _ns_h),
            color=COLOR_HPD, lw=LW_CURVE, ls='--', label='HPD',
        )

        ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                   ls=LS_THRESHOLD, lw=LW_REF, label='Nominal')
        ax.axvline(true_theta[d], color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF * 0.8)

        ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
        ax.set_ylim(0.0, 1.0)

        if row_i == 1: ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
        if d == 0:
            ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
            ax.text(-0.28, 0.5, label, transform=ax.transAxes,
                    fontsize=FONT_SIZE_ANNOT + 1, rotation=90,
                    va='center', ha='right', color=color, fontweight='bold')
        if row_i == 0 and d == PARAM_DIM - 1:
            ax.legend(fontsize=FONT_SIZE_LEGEND)
        if row_i == 0:
            ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)

fig.suptitle(
    f'{int(CONFIDENCE_LEVEL*100)}% Coverage Diagnostics: Confidence Distribution vs Posterior',
    fontsize=FONT_SIZE_SUPTITLE, y=1.01,
)
plt.tight_layout()
savefig('fig7_coverage_1d_both.pdf')
plt.show()

# %%
from scipy.ndimage import percentile_filter

fig, axes = plt.subplots(
    2, PARAM_DIM,
    figsize=FIG_SIZE_COV_1D,
    sharey=True, sharex='col',
)

for row_i, (lf2i_params, lf2i_cov, hpd_params, hpd_cov, label, color) in enumerate([
    (s1_diag_params, s1_mean_cov, s1_hpd_diag_params, s1_hpd_indic_r, S1_LABEL, COLOR_S1),
    (s2_diag_params, s2_mean_cov, s2_hpd_diag_params, s2_hpd_indic_r, S2_LABEL, COLOR_S2),
]):
    for d in range(PARAM_DIM):
        ax = axes[row_i, d]

        # ── LF2I coverage curve + IQR band ───────────────────────────────────
        _si_l = np.argsort(lf2i_params[:, d])
        _ns_l = max(1, int(COV_SMOOTH_FRAC * len(_si_l)))
        _x_l  = lf2i_params[_si_l, d]
        _y_l  = lf2i_cov[_si_l]
        _mean_l = uniform_filter1d(_y_l, _ns_l)
        _q1_l   = percentile_filter(_y_l, 25, _ns_l)
        _q3_l   = percentile_filter(_y_l, 75, _ns_l)

        ax.fill_between(_x_l, _q1_l, _q3_l,
                        alpha=ALPHA_REGION * 0.35, color=color)
        ax.plot(_x_l, _mean_l, color=color, lw=LW_CURVE, label='CD')
        ax.fill_between(_x_l, _mean_l, CONFIDENCE_LEVEL,
                        alpha=ALPHA_REGION * 0.5, color=color)

        # ── HPD coverage curve + IQR band ────────────────────────────────────
        _si_h = np.argsort(hpd_params[:, d])
        _ns_h = max(1, int(COV_SMOOTH_FRAC * len(_si_h)))
        _x_h  = hpd_params[_si_h, d]
        _y_h  = hpd_cov[_si_h]
        _mean_h = uniform_filter1d(_y_h, _ns_h)
        _q1_h   = percentile_filter(_y_h, 25, _ns_h)
        _q3_h   = percentile_filter(_y_h, 75, _ns_h)

        ax.fill_between(_x_h, _q1_h, _q3_h,
                        alpha=ALPHA_REGION * 0.35, color=COLOR_HPD)
        ax.plot(_x_h, _mean_h, color=COLOR_HPD, lw=LW_CURVE, ls='--', label='HPD')

        # ── Reference lines ──────────────────────────────────────────────────
        ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                   ls=LS_THRESHOLD, lw=LW_REF, label='Nominal')
        ax.axvline(true_theta[d], color=COLOR_TRUTH,
                   ls=LS_TRUTH, lw=LW_REF * 0.8)

        ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
        ax.set_ylim(0.0, 1.0)

        if row_i == 1: ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
        if d == 0:
            ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
            ax.text(-0.28, 0.5, label, transform=ax.transAxes,
                    fontsize=FONT_SIZE_ANNOT + 1, rotation=90,
                    va='center', ha='right', color=color, fontweight='bold')
        if row_i == 0 and d == PARAM_DIM - 1:
            ax.legend(fontsize=FONT_SIZE_LEGEND)
        if row_i == 0:
            ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)

fig.suptitle(
    f'{int(CONFIDENCE_LEVEL*100)}% Coverage Diagnostics: Confidence Distribution vs Posterior',
    fontsize=FONT_SIZE_SUPTITLE, y=1.01,
)
plt.tight_layout()
savefig('fig7_coverage_1d_both.pdf')
plt.show()


# %% [markdown]
# ---
# # SECTION: 2-D Coverage Plots
# ## Figure 8 — 2D Coverage Pairplot: LF2I (Setting 1)

# %%
_proba_s1_lf2i = {
    f'{r}{c}': {'mean_proba': s1_mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=s1_diag_params,
    probabilities=_proba_s1_lf2i,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[COV_VMIN * 100, COV_VMAX * 100],
    params_labels=PARAM_NAMES,
    plot_title=f'LF2I {int(CONFIDENCE_LEVEL*100)}% Coverage — {S1_LABEL}',
)
savefig('fig8a_coverage_2d_lf2i_no_bias.pdf')
plt.show()

# %% [markdown]
# ## Figure 8b — 2D Coverage Pairplot: LF2I (Setting 2)

# %%
_proba_s2_lf2i = {
    f'{r}{c}': {'mean_proba': s2_mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=s2_diag_params,
    probabilities=_proba_s2_lf2i,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[COV_VMIN * 100, COV_VMAX * 100],
    params_labels=PARAM_NAMES,
    plot_title=f'LF2I {int(CONFIDENCE_LEVEL*100)}% Coverage — {S2_LABEL}',
)
savefig('fig8b_coverage_2d_lf2i_bias.pdf')
plt.show()

# %% [markdown]
# ## Figure 9 — 2D Coverage Pairplot: HPD (both settings)

# %%
for (hpd_diag_p, hpd_cov, label, fname) in [
    (s1_hpd_diag_params, s1_hpd_indic_r, S1_LABEL, 'fig9a_coverage_2d_hpd_no_bias.pdf'),
    (s2_hpd_diag_params, s2_hpd_indic_r, S2_LABEL, 'fig9b_coverage_2d_hpd_bias.pdf'),
]:
    _proba = {
        f'{r}{c}': {'mean_proba': hpd_cov}
        for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
    }
    coverage_pairplot(
        plot_type='proba_partial_dependence_mean',
        parameters=hpd_diag_p,
        probabilities=_proba,
        confidence_level=CONFIDENCE_LEVEL,
        vmin_vmax=[COV_VMIN * 100, COV_VMAX * 100],
        params_labels=PARAM_NAMES,
        plot_title=f'HPD {int(CONFIDENCE_LEVEL*100)}% Coverage — {label}',
    )
    savefig(fname)
    plt.show()

# %%
fig, axes = plt.subplots(1, PARAM_DIM, figsize=(FIG_SIZE_1D_PANEL[0] * PARAM_DIM, FIG_SIZE_1D_PANEL[1] * 1.2))

eg_np = eval_grid.numpy()

for ax, (r, c) in zip(axes, itertools.combinations(range(PARAM_DIM), 2)):
    ax.scatter(eg_np[:, c], eg_np[:, r],
               s=0.5, alpha=0.15, color=COLOR_S1, rasterized=True)
    ax.set_xlabel(PARAM_NAMES[c], fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(PARAM_NAMES[r], fontsize=FONT_SIZE_LABEL)
    ax.set_title(f'{PARAM_NAMES[c]} vs {PARAM_NAMES[r]}', fontsize=FONT_SIZE_TITLE)
    ax.tick_params(labelsize=FONT_SIZE_TICK)

fig.suptitle(f'Evaluation Grid  ({len(eval_grid):,} points)', fontsize=FONT_SIZE_SUPTITLE)
plt.tight_layout()
savefig('fig_eval_grid.pdf')
plt.show()


# %%
# import os
# import numpy as np
# import matplotlib.pyplot as plt
# import matplotlib.animation as animation
# from scipy.stats import norm

# # ── Simulation parameters ─────────────────────────────────────────────────────
# TRUE_THETA  = 5.0
# SIGMA_POST  = 0.3      # posterior — narrow
# SIGMA_CD    = 0.8      # confidence distribution — wide
# N_SAMPLES   = 500      # transported sample points
# N_FRAMES    = 500       # animation frames
# PAUSE_HOLD  = 50      # frames to hold at start and end
# CONF_LEVEL  = 0.90
# GIF_PATH    = '../results/figures/transport_hpd_to_cd.gif'
# GIF_FPS     = 20
# GIF_DPI     = 120

# # ── Derived quantities ────────────────────────────────────────────────────────
# z       = norm.ppf(1 - (1 - CONF_LEVEL) / 2)   # e.g. 1.645 for 90%
# x_grid  = np.linspace(TRUE_THETA - 4 * SIGMA_CD, TRUE_THETA + 4 * SIGMA_CD, 600)

# COLOR_POST = np.array([0.84, 0.10, 0.11])   # red  — HPD
# COLOR_CD   = np.array([0.13, 0.40, 0.68])   # blue — CD

# # ── Posterior samples ─────────────────────────────────────────────────────────
# rng          = np.random.default_rng(42)
# post_samples = rng.normal(TRUE_THETA, SIGMA_POST, N_SAMPLES)

# # ── Linear (optimal) transport map ────────────────────────────────────────────
# # T(x) = mu_cd + (sigma_cd / sigma_post) * (x - mu_post)
# # Interpolated: T_t(x) = (1-t)*x + t*T(x)
# def transport(x, t):
#     Tx = TRUE_THETA + (SIGMA_CD / SIGMA_POST) * (x - TRUE_THETA)
#     return (1 - t) * x + t * Tx

# def gaussian_pdf(x, mu, sigma):
#     return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

# # ── Build frame schedule (hold at start and end) ──────────────────────────────
# _ramp    = np.linspace(0, 1, N_FRAMES)
# _ts      = np.concatenate([
#     np.zeros(PAUSE_HOLD),
#     _ramp,
#     np.ones(PAUSE_HOLD),
# ])
# total_frames = len(_ts)

# # ── Animation ─────────────────────────────────────────────────────────────────
# fig, ax = plt.subplots(figsize=(9, 4))
# fig.subplots_adjust(left=0.10, right=0.97, top=0.85, bottom=0.15)

# def animate(frame):
#     ax.clear()
#     t = _ts[frame]

#     sigma_t  = (1 - t) * SIGMA_POST + t * SIGMA_CD
#     color_t  = (1 - t) * COLOR_POST + t * COLOR_CD
#     samples_t = transport(post_samples, t)
#     pdf_t    = gaussian_pdf(x_grid, TRUE_THETA, sigma_t)
#     lo_t     = TRUE_THETA - z * sigma_t
#     hi_t     = TRUE_THETA + z * sigma_t

#     # Density fill inside interval
#     mask = (x_grid >= lo_t) & (x_grid <= hi_t)
#     ax.fill_between(x_grid, pdf_t, where=mask, alpha=0.35, color=color_t)
#     ax.plot(x_grid, pdf_t, color=color_t, lw=2.5)

#     # Interval boundary lines
#     ax.axvline(lo_t, color=color_t, ls=':', lw=1.8, alpha=0.9)
#     ax.axvline(hi_t, color=color_t, ls=':', lw=1.8, alpha=0.9)

#     # Sample points along bottom
#     ax.scatter(samples_t, np.full(N_SAMPLES, -0.04),
#                s=3, alpha=0.25, color=color_t, zorder=3)

#     # True theta
#     ax.axvline(TRUE_THETA, color='black', ls='--', lw=1.5)

#     # Labels
#     if t < 0.01:
#         state = 'HPD Posterior'
#     elif t > 0.99:
#         state = 'Confidence Distribution'
#     else:
#         state = f't = {t:.2f}'

#     ax.set_title(
#         f'{int(CONF_LEVEL*100)}\\% Region  |  {state}\n'
#         f'alpha = {sigma_t:.3f}    interval = [{lo_t:.2f}, {hi_t:.2f}]    '
#         f'width = {hi_t - lo_t:.2f}',
#         fontsize=11,
#     )
#     ax.set_xlabel('theta', fontsize=12)
#     ax.set_ylabel('Density', fontsize=12)
#     ax.set_xlim(x_grid[0], x_grid[-1])
#     ax.set_ylim(-0.10, gaussian_pdf(TRUE_THETA, TRUE_THETA, SIGMA_POST) * 1.15)
#     ax.spines['top'].set_visible(False)
#     ax.spines['right'].set_visible(False)
#     ax.tick_params(labelsize=10)

# anim = animation.FuncAnimation(fig, animate, frames=total_frames, interval=1000 // GIF_FPS)

# # ── Save ──────────────────────────────────────────────────────────────────────
# os.makedirs(os.path.dirname(GIF_PATH), exist_ok=True)
# anim.save(GIF_PATH, writer='pillow', fps=GIF_FPS, dpi=GIF_DPI)
# plt.close()
# print(f'Saved → {GIF_PATH}')


# %% [markdown]
# # SECTION: Improved Coverage Diagnostics

# %%
import matplotlib.gridspec as gridspec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, to_rgba

try:
    from lf2i.plot.miscellanea import PolygonPatchFixed
    _HAS_POLYGON_PATCH = True
except ImportError:
    _HAS_POLYGON_PATCH = False

# ── Helper: numpy conversion ───────────────────────────────────────────────────
def _to_np(x):
    if torch.is_tensor(x):
        return x.numpy()
    return np.asarray(x, dtype=float)

# ── FreB data preparation ──────────────────────────────────────────────────────
_SLICE_FRAC = 0.35
_feh_rng = float(y_train_all[:, 2].max() - y_train_all[:, 2].min())
_ref_teff = float(true_theta[1])
_ref_logg = float(true_theta[0])
_ref_feh  = float(true_theta[2])
_feh_lo   = _ref_feh - _SLICE_FRAC * _feh_rng
_feh_hi   = _ref_feh + _SLICE_FRAC * _feh_rng

def _feh_slice_2d(arr):
    a = _to_np(arr)
    m = (a[:, 2] >= _feh_lo) & (a[:, 2] <= _feh_hi)
    return a[m][:, [1, 0]]      # → [TEFF, LOGG]

freb_2d_s1 = _feh_slice_2d(s1_res['confidence_region'])
hpd_2d_s1  = _feh_slice_2d(s1_res['hpd_pts'])
freb_2d_s2 = _feh_slice_2d(s2_res['confidence_region'])
hpd_2d_s2  = _feh_slice_2d(s2_res['hpd_pts'])

def _cov_df(params, cov):
    return pd.DataFrame({
        'parameter1_logg': params[:, 0],
        'parameter2_teff': params[:, 1],
        'parameter3_feh':  params[:, 2],
        'mean_proba':      cov,
    })

_df_lf2i_s1 = _cov_df(s1_diag_params,     s1_mean_cov)
_df_lf2i_s2 = _cov_df(s2_diag_params,     s2_mean_cov)
_df_hpd_s1  = _cov_df(s1_hpd_diag_params, s1_hpd_indic_r)
_df_hpd_s2  = _cov_df(s2_hpd_diag_params, s2_hpd_indic_r)

print(f'FE_H slice [{_feh_lo:.2f}, {_feh_hi:.2f}]')
print(f'LF2I S1: {freb_2d_s1.shape[0]} pts,  HPD S1: {hpd_2d_s1.shape[0]} pts')
print(f'LF2I S2: {freb_2d_s2.shape[0]} pts,  HPD S2: {hpd_2d_s2.shape[0]} pts')

# %% [markdown]
# # UPDATE FIGS MAY 25

# %%
# ─── Figure 1: Confidence Distribution Corner Plot ────────────────────────────
# Upper-right : 2D OAT slice KDE fills (seaborn style, both settings overlaid)
# Lower-left  : CD confidence region for the sun-like star (alpha-shape)
# Diagonal    : Tomographic coverage boxplots (no LF2I model — direct bin stats)

from scipy.stats import gaussian_kde

def _tomo_boxplots(ax, param_vals_list, cov_list, color_list, dim,
                   n_bins=N_BINS, lo=None, hi=None):
    """Side-by-side tomographic coverage boxplots for multiple datasets."""
    lo   = lo or PARAM_LO[dim]
    hi   = hi or PARAM_HI[dim]
    bw   = (hi - lo) / n_bins
    off  = bw * 0.18
    wid  = bw * 0.28
    offs = np.linspace(-off*(len(param_vals_list)-1)/2,
                        off*(len(param_vals_list)-1)/2,
                        len(param_vals_list))

    for (params, cov, fc, shift) in zip(param_vals_list, cov_list, color_list, offs):
        edges = np.linspace(lo, hi, n_bins + 1)
        ctrs, data = [], []
        for b in range(n_bins):
            mk = (params[:, dim] >= edges[b]) & (params[:, dim] < edges[b+1])
            if mk.sum() < 3:
                continue
            ctrs.append(0.5*(edges[b]+edges[b+1]))
            data.append(cov[mk])
        if ctrs:
            ax.boxplot(
                data, positions=[c+shift for c in ctrs],
                widths=wid, patch_artist=True, manage_ticks=False,
                boxprops=dict(facecolor=fc, alpha=0.60),
                medianprops=dict(color='white', lw=1.5),
                whiskerprops=dict(color=fc, lw=0.9),
                capprops=dict(color=fc, lw=0.9),
                flierprops=dict(marker='.', ms=2, color=fc, alpha=0.4),
            )

def make_cd_corner(
    s1_res, s2_res,
    s1_diag_params, s1_mean_cov,
    s2_diag_params, s2_mean_cov,
    true_params,
    suptitle=f'{int(CONFIDENCE_LEVEL*100)}% Confidence Distribution Corner Plot',
    fname='fig1_cd_corner.pdf',
):
    D   = PARAM_DIM
    fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT,
                              gridspec_kw={'hspace':0.06, 'wspace':0.06})

    FLIP = [True, True, False] + [False]*max(0, D-3)
    xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
    ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

    for i in range(D):
        for j in range(D):
            ax = axes[i, j]

            # ── DIAGONAL: tomographic coverage boxplots ───────────────────────
            if i == j:
                _tomo_boxplots(
                    ax,
                    param_vals_list=[s1_diag_params, s2_diag_params],
                    cov_list       =[s1_mean_cov,    s2_mean_cov],
                    color_list     =[COLOR_S1,        COLOR_S2],
                    dim=i,
                )
                ax.axhline(CONFIDENCE_LEVEL, color='black',
                           ls='--', lw=LW_REF, zorder=5)
                ax.axvline(true_params[i], color=COLOR_TRUTH,
                           ls=':', lw=LW_REF*0.8)
                ax.set_xlim(*xlim(i))
                ax.set_ylim(-0.04, 1.12)
                ax.spines[['top','right']].set_visible(False)
                if j != 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)

            # ── UPPER-RIGHT: 2D OAT slice KDE fills (seaborn style) ───────────
            elif j > i:
                for res, fc, thresh, alpha in [
                    (s1_res, COLOR_S1, 0.02, 0.55),
                    (s2_res, COLOR_S2, 0.02, 0.45),
                ]:
                    key = (i, j) if (i, j) in res['oat_2d'] else (j, i)
                    pts = res['oat_2d'][key]          # (n_pts, D)
                    sns.kdeplot(
                        x=pts[:, j], y=pts[:, i], ax=ax,
                        fill=True, color=fc,
                        thresh=thresh, levels=12, alpha=alpha,
                    )
                ax.scatter(true_params[j], true_params[i],
                           marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                           color=COLOR_TRUTH, edgecolors='black',
                           linewidths=MARKER_EW, zorder=10)
                ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
                ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)

            # ── LOWER-LEFT: CD confidence region (alpha-shape) ────────────────
            else:
                for res, fc in [(s1_res, COLOR_S1), (s2_res, COLOR_S2)]:
                    key = (j, i) if (j, i) in res['oat_2d'] else (i, j)
                    pts = res['oat_2d'][key]
                    _plot_region(ax, pts[:, [j, i]], color=fc)
                ax.scatter(true_params[j], true_params[i],
                           marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                           color=COLOR_TRUTH, edgecolors='black',
                           linewidths=MARKER_EW, zorder=10)
                ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
                if j != 0:
                    ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)
                else:
                    ax.set_ylabel(PARAM_NAMES[i], fontsize=FONT_SIZE_LABEL)

            # ── axis labels ───────────────────────────────────────────────────
            if i == D - 1:
                ax.set_xlabel(PARAM_NAMES[j], fontsize=FONT_SIZE_LABEL)
                ax.tick_params(axis='x', labelsize=FONT_SIZE_TICK, rotation=30)
            else:
                ax.set_xticklabels([]);  ax.tick_params(axis='x', length=0)

    # triangle annotations
    axes[0, D-1].text(0.97, 0.97, 'CD slices', transform=axes[0,D-1].transAxes,
                      fontsize=FONT_SIZE_ANNOT, ha='right', va='top',
                      style='italic', color='#444')
    axes[D-1, 0].text(0.03, 0.03, 'CD region', transform=axes[D-1,0].transAxes,
                      fontsize=FONT_SIZE_ANNOT, ha='left', va='bottom',
                      style='italic', color='#444')

    # legend on top-left diagonal
    axes[0, 0].legend(handles=[
        Patch(facecolor=COLOR_S1, alpha=0.60, label=S1_LABEL),
        Patch(facecolor=COLOR_S2, alpha=0.60, label=S2_LABEL),
        Line2D([0],[0], color='black', ls='--', lw=LW_REF, label='Nominal'),
        Line2D([0],[0], marker=MARKER_TRUTH, color='w',
               markerfacecolor=COLOR_TRUTH, markersize=8,
               markeredgecolor='black', label='Sun-like Star'),
    ], fontsize=FONT_SIZE_LEGEND, loc='upper right', framealpha=0.8)

    fig.suptitle(suptitle, fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(fname)
    plt.show()
    return fig

make_cd_corner(
    s1_res, s2_res,
    s1_diag_params, s1_mean_cov,
    s2_diag_params, s2_mean_cov,
    true_theta,
)


# %%
def make_cd_corner(
    res,                        # single setting result from compute_regions
    diag_params, cov,           # coverage diagnostics for this setting
    true_params,
    color,                      # COLOR_S1 or COLOR_S2
    label,                      # S1_LABEL or S2_LABEL
    suptitle=None,
    fname='fig1_cd_corner.pdf',
):
    D   = PARAM_DIM
    fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT,
                              gridspec_kw={'hspace':0.06, 'wspace':0.06})

    FLIP = [True, True, False] + [False]*max(0, D-3)
    xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
    ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

    for i in range(D):
        for j in range(D):
            ax = axes[i, j]

            # ── DIAGONAL: tomographic coverage boxplots ───────────────────────
            if i == j:
                _tomo_boxplots(
                    ax,
                    param_vals_list=[diag_params],
                    cov_list       =[cov],
                    color_list     =[color],
                    dim=i,
                )
                ax.axhline(CONFIDENCE_LEVEL, color='black',
                           ls='--', lw=LW_REF, zorder=5)
                ax.axvline(true_params[i], color=COLOR_TRUTH,
                           ls=':', lw=LW_REF*0.8)
                ax.set_xlim(*xlim(i))
                ax.set_ylim(-0.04, 1.12)
                ax.spines[['top','right']].set_visible(False)
                if j == 0:
                    ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
                else:
                    ax.set_yticklabels([])

            # ── UPPER-RIGHT: 2D OAT slice KDE fill ───────────────────────────
            elif j > i:
                key = (i, j) if (i, j) in res['oat_2d'] else (j, i)
                pts = res['oat_2d'][key]
                sns.kdeplot(x=pts[:, j], y=pts[:, i], ax=ax,
                            fill=True, color=color,
                            thresh=0.02, levels=12, alpha=0.55)
                ax.scatter(true_params[j], true_params[i],
                           marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                           color=COLOR_TRUTH, edgecolors='black',
                           linewidths=MARKER_EW, zorder=10)
                ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
                ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)

            # ── LOWER-LEFT: CD confidence region (alpha-shape) ────────────────
            else:
                key = (j, i) if (j, i) in res['oat_2d'] else (i, j)
                pts = res['oat_2d'][key]
                _plot_region(ax, pts[:, [j, i]], color=color)
                ax.scatter(true_params[j], true_params[i],
                           marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                           color=COLOR_TRUTH, edgecolors='black',
                           linewidths=MARKER_EW, zorder=10)
                ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
                if j == 0:
                    ax.set_ylabel(PARAM_NAMES[i], fontsize=FONT_SIZE_LABEL)
                else:
                    ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)

            if i == D - 1:
                ax.set_xlabel(PARAM_NAMES[j], fontsize=FONT_SIZE_LABEL)
                ax.tick_params(axis='x', labelsize=FONT_SIZE_TICK, rotation=30)
            else:
                ax.set_xticklabels([]);  ax.tick_params(axis='x', length=0)

    axes[0, D-1].text(0.97, 0.97, 'CD slices', transform=axes[0,D-1].transAxes,
                      fontsize=FONT_SIZE_ANNOT, ha='right', va='top',
                      style='italic', color='#444')
    axes[D-1, 0].text(0.03, 0.03, 'CD region', transform=axes[D-1,0].transAxes,
                      fontsize=FONT_SIZE_ANNOT, ha='left', va='bottom',
                      style='italic', color='#444')
    axes[0, 0].legend(handles=[
        Patch(facecolor=color, alpha=0.60, label=label),
        Line2D([0],[0], color='black', ls='--', lw=LW_REF, label='Nominal'),
        Line2D([0],[0], marker=MARKER_TRUTH, color='w',
               markerfacecolor=COLOR_TRUTH, markersize=8,
               markeredgecolor='black', label='Sun-like Star'),
    ], fontsize=FONT_SIZE_LEGEND, loc='upper right', framealpha=0.8)

    fig.suptitle(suptitle or f'CD Corner — {label}', fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(fname)
    plt.show()
    return fig

make_cd_corner(s1_res, s1_diag_params, s1_mean_cov, true_theta,
               COLOR_S1, S1_LABEL, fname='fig1_cd_corner_s1.pdf')

make_cd_corner(s2_res, s2_diag_params, s2_mean_cov, true_theta,
               COLOR_S2, S2_LABEL, fname='fig1_cd_corner_s2.pdf')


# %%
def make_posterior_corner(
    res,
    hpd_diag_params, hpd_indic_r,
    true_params,
    color,
    label,
    cmap_2d='plasma',
    bw_frac=0.22,
    suptitle=None,
    fname='fig2_posterior_corner.pdf',
):
    D   = PARAM_DIM
    fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT,
                              gridspec_kw={'hspace':0.06, 'wspace':0.06})

    FLIP = [True, True, False] + [False]*max(0, D-3)
    xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
    ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

    fp = res['focal_point'].numpy() if hasattr(res['focal_point'], 'numpy') \
         else np.array(res['focal_point'])

    for i in range(D):
        for j in range(D):
            ax = axes[i, j]

            # ── DIAGONAL: HPD tomographic coverage boxplots ───────────────────
            if i == j:
                _tomo_boxplots(
                    ax,
                    param_vals_list=[hpd_diag_params],
                    cov_list       =[hpd_indic_r],
                    color_list     =[color],
                    dim=i,
                )
                ax.axhline(CONFIDENCE_LEVEL, color='black',
                           ls='--', lw=LW_REF, zorder=5)
                ax.axvline(true_params[i], color=COLOR_TRUTH,
                           ls=':', lw=LW_REF*0.8)
                ax.set_xlim(*xlim(i))
                ax.set_ylim(-0.04, 1.12)
                ax.spines[['top','right']].set_visible(False)
                if j == 0:
                    ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
                else:
                    ax.set_yticklabels([])

            # ── UPPER-RIGHT: 2D marginal posterior heatmap ────────────────────────────
            elif j > i:
                _x = res['hpd_pts'][:, j]
                _y = res['hpd_pts'][:, i]
                from scipy.stats import gaussian_kde as _kde
                k2  = _kde(np.vstack([_x, _y]))
                xg  = np.linspace(PARAM_LO[j], PARAM_HI[j], 60)
                yg  = np.linspace(PARAM_LO[i], PARAM_HI[i], 60)
                XX, YY = np.meshgrid(xg, yg)
                ZZ  = k2(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                ax.pcolormesh(xg, yg, ZZ, cmap=cmap_2d,
                            shading='gouraud', rasterized=True)
                ax.scatter(true_params[j], true_params[i],
                        marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                        color=COLOR_TRUTH, edgecolors='black',
                        linewidths=MARKER_EW, zorder=10)
                ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
                ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)

            # ── LOWER-LEFT: 2D marginal HPD region (alpha-shape) ─────────────────────
            else:
                _plot_region(ax, res['hpd_pts'][:, [j, i]], color=color)
                ax.scatter(true_params[j], true_params[i],
                        marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                        color=COLOR_TRUTH, edgecolors='black',
                        linewidths=MARKER_EW, zorder=10)
                ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
                if j == 0:
                    ax.set_ylabel(PARAM_NAMES[i], fontsize=FONT_SIZE_LABEL)
                else:
                    ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)



    axes[0, D-1].text(0.97, 0.97, 'Posterior marginals', transform=axes[0,D-1].transAxes,
                    fontsize=FONT_SIZE_ANNOT, ha='right', va='top',
                    style='italic', color='#444')
    axes[D-1, 0].text(0.03, 0.03, 'HPD region', transform=axes[D-1,0].transAxes,
                    fontsize=FONT_SIZE_ANNOT, ha='left', va='bottom',
                    style='italic', color='#444')
    axes[0, 0].legend(handles=[
        Patch(facecolor=color, alpha=0.60, label=label),
        Line2D([0],[0], color='black', ls='--', lw=LW_REF, label='Nominal'),
        Line2D([0],[0], marker=MARKER_TRUTH, color='w',
               markerfacecolor=COLOR_TRUTH, markersize=8,
               markeredgecolor='black', label='Sun-like Star'),
    ], fontsize=FONT_SIZE_LEGEND, loc='upper right', framealpha=0.8)

    fig.suptitle(suptitle or f'Posterior Corner — {label}',
                 fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(fname)
    plt.show()
    return fig

make_posterior_corner(s1_res, s1_hpd_diag_params, s1_hpd_indic_r, true_theta,
                      COLOR_S1, S1_LABEL, fname='fig2_posterior_corner_s1.pdf')

make_posterior_corner(s2_res, s2_hpd_diag_params, s2_hpd_indic_r, true_theta,
                      COLOR_S2, S2_LABEL, fname='fig2_posterior_corner_s2.pdf')


# %%
# ─── Figure 2: Posterior Corner Plot ──────────────────────────────────────────
# Upper-right : 2D posterior SLICES — KDE heatmap (plasma), conditioning other
#               dims on focal point (not marginalizing)
# Lower-left  : HPD region for the sun-like star (alpha-shape)
# Diagonal    : Tomographic coverage boxplots (HPD coverage per bin)

def _posterior_slice_2d(hpd_samples, pair, fixed_vals, bw_frac=0.22):
    """
    2D slice: keep HPD samples where dims outside `pair` are within
    bw_frac × range of fixed_vals.  Returns (n_kept, 2) array.
    """
    D    = hpd_samples.shape[1]
    mask = np.ones(len(hpd_samples), dtype=bool)
    for d in range(D):
        if d in pair:
            continue
        rng = hpd_samples[:, d].max() - hpd_samples[:, d].min()
        mask &= np.abs(hpd_samples[:, d] - fixed_vals[d]) <= bw_frac * rng
    return hpd_samples[np.ix_(mask, list(pair))]


def make_posterior_corner(
    s1_res, s2_res,
    s1_hpd_diag_params, s1_hpd_indic_r,
    s2_hpd_diag_params, s2_hpd_indic_r,
    true_params,
    cmap_2d='plasma',
    bw_frac=0.22,
    suptitle=f'{int(CONFIDENCE_LEVEL*100)}% Credible Region Corner Plot',
    fname='fig2_posterior_corner.pdf',
):
    D   = PARAM_DIM
    fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT,
                              gridspec_kw={'hspace':0.06, 'wspace':0.06})

    FLIP = [True, True, False] + [False]*max(0, D-3)
    xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
    ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

    # fixed values for slicing = focal points
    fp_s1 = s1_res['focal_point'].numpy() if hasattr(s1_res['focal_point'], 'numpy') \
            else np.array(s1_res['focal_point'])
    fp_s2 = s2_res['focal_point'].numpy() if hasattr(s2_res['focal_point'], 'numpy') \
            else np.array(s2_res['focal_point'])

    rng = np.random.default_rng(SEED)

    for i in range(D):
        for j in range(D):
            ax = axes[i, j]

            # ── DIAGONAL: HPD tomographic coverage boxplots ───────────────────
            if i == j:
                _tomo_boxplots(
                    ax,
                    param_vals_list=[s1_hpd_diag_params, s2_hpd_diag_params],
                    cov_list       =[s1_hpd_indic_r,     s2_hpd_indic_r],
                    color_list     =[COLOR_S1,             COLOR_S2],
                    dim=i,
                )
                ax.axhline(CONFIDENCE_LEVEL, color='black',
                           ls='--', lw=LW_REF, zorder=5)
                ax.axvline(true_params[i], color=COLOR_TRUTH,
                           ls=':', lw=LW_REF*0.8)
                ax.set_xlim(*xlim(i))
                ax.set_ylim(-0.04, 1.12)
                ax.spines[['top','right']].set_visible(False)
                if j != 0:
                    ax.set_yticklabels([])
                else:
                    ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)

            # ── UPPER-RIGHT: 2D posterior slice heatmaps (plasma) ─────────────
            elif j > i:
                for res, fp, alpha in [
                    (s1_res, fp_s1, 1.0),
                    (s2_res, fp_s2, 0.70),
                ]:
                    pts = _posterior_slice_2d(
                        res['hpd_pts'], pair=(i, j),
                        fixed_vals=fp, bw_frac=bw_frac,
                    )
                    if len(pts) < 10:
                        continue
                    _x, _y = pts[:, 1], pts[:, 0]   # pair=(i,j) → col0=dim_i, col1=dim_j
                    try:
                        from scipy.stats import gaussian_kde as _kde
                        k2   = _kde(np.vstack([_x, _y]))
                        xg   = np.linspace(xlim(j)[1], xlim(j)[0], 60) if FLIP[j] \
                               else np.linspace(PARAM_LO[j], PARAM_HI[j], 60)
                        yg   = np.linspace(ylim(i)[1], ylim(i)[0], 60) if FLIP[i] \
                               else np.linspace(PARAM_LO[i], PARAM_HI[i], 60)
                        XX, YY = np.meshgrid(xg, yg)
                        ZZ   = k2(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                        ax.pcolormesh(xg, yg, ZZ, cmap=cmap_2d,
                                      shading='gouraud', alpha=alpha,
                                      rasterized=True)
                    except Exception:
                        ax.scatter(_x, _y, s=SCATTER_S, alpha=0.3,
                                   color=COLOR_S1 if res is s1_res else COLOR_S2,
                                   rasterized=True)

                ax.scatter(true_params[j], true_params[i],
                           marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                           color=COLOR_TRUTH, edgecolors='black',
                           linewidths=MARKER_EW, zorder=10)
                ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
                ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)

            # ── LOWER-LEFT: HPD region (alpha-shape) ──────────────────────────
            else:
                for res, fc in [(s1_res, COLOR_S1), (s2_res, COLOR_S2)]:
                    pts = res['hpd_pts'][:, [j, i]]
                    _plot_region(ax, pts, color=fc)
                ax.scatter(true_params[j], true_params[i],
                           marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                           color=COLOR_TRUTH, edgecolors='black',
                           linewidths=MARKER_EW, zorder=10)
                ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
                if j != 0:
                    ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)
                else:
                    ax.set_ylabel(PARAM_NAMES[i], fontsize=FONT_SIZE_LABEL)

            if i == D - 1:
                ax.set_xlabel(PARAM_NAMES[j], fontsize=FONT_SIZE_LABEL)
                ax.tick_params(axis='x', labelsize=FONT_SIZE_TICK, rotation=30)
            else:
                ax.set_xticklabels([]);  ax.tick_params(axis='x', length=0)

    axes[0, D-1].text(0.97, 0.97, 'Posterior slices', transform=axes[0,D-1].transAxes,
                      fontsize=FONT_SIZE_ANNOT, ha='right', va='top',
                      style='italic', color='#444')
    axes[D-1, 0].text(0.03, 0.03, 'HPD region', transform=axes[D-1,0].transAxes,
                      fontsize=FONT_SIZE_ANNOT, ha='left', va='bottom',
                      style='italic', color='#444')
    axes[0, 0].legend(handles=[
        Patch(facecolor=COLOR_S1, alpha=0.60, label=S1_LABEL),
        Patch(facecolor=COLOR_S2, alpha=0.60, label=S2_LABEL),
        Line2D([0],[0], color='black', ls='--', lw=LW_REF, label='Nominal'),
        Line2D([0],[0], marker=MARKER_TRUTH, color='w',
               markerfacecolor=COLOR_TRUTH, markersize=8,
               markeredgecolor='black', label='Sun-like Star'),
    ], fontsize=FONT_SIZE_LEGEND, loc='upper right', framealpha=0.8)

    fig.suptitle(suptitle, fontsize=FONT_SIZE_SUPTITLE, y=1.01)
    plt.tight_layout()
    savefig(fname)
    plt.show()
    return fig

make_posterior_corner(
    s1_res, s2_res,
    s1_hpd_diag_params, s1_hpd_indic_r,
    s2_hpd_diag_params, s2_hpd_indic_r,
    true_theta,
)


# %%
# ─── Figure 3: Stratified/Tomographic Coverage — CD vs HPD side-by-side ───────
# One column per parameter dimension.
# Top row = No Selection Bias, Bottom row = Selection Bias.
# Within each panel: N_BINS tomographic bins, each with two boxplots
# (blue = CD, orange = HPD) placed side by side.

N_TOMO_BINS = 6

fig, axes = plt.subplots(
    2, PARAM_DIM,
    figsize=(3.8*PARAM_DIM, 7.0),
    sharey=True, sharex='col',
)

_setting_rows = [
    (s1_diag_params, s1_mean_cov,    s1_hpd_diag_params, s1_hpd_indic_r,
     COLOR_S1, S1_LABEL),
    (s2_diag_params, s2_mean_cov,    s2_hpd_diag_params, s2_hpd_indic_r,
     COLOR_S2, S2_LABEL),
]

for row_i, (p_cd, cov_cd, p_hpd, cov_hpd, col, row_lbl) in enumerate(_setting_rows):
    for d in range(PARAM_DIM):
        ax  = axes[row_i, d]
        lo, hi = PARAM_LO[d], PARAM_HI[d]
        bw  = (hi - lo) / N_TOMO_BINS
        off = bw * 0.20
        wid = bw * 0.32
        edges = np.linspace(lo, hi, N_TOMO_BINS + 1)

        for params, cov, fc, shift, lbl in [
            (p_cd,  cov_cd,  col,       -off, 'CD'),
            (p_hpd, cov_hpd, COLOR_HPD, +off, 'HPD'),
        ]:
            ctrs, data = [], []
            for b in range(N_TOMO_BINS):
                mk = (params[:, d] >= edges[b]) & (params[:, d] < edges[b+1])
                if mk.sum() < 3:
                    continue
                ctrs.append(0.5*(edges[b]+edges[b+1]))
                data.append(cov[mk])

            if ctrs:
                bp = ax.boxplot(
                    data,
                    positions=[c+shift for c in ctrs],
                    widths=wid, patch_artist=True, manage_ticks=False,
                    boxprops=dict(facecolor=fc, alpha=0.65),
                    medianprops=dict(color='white', lw=1.8),
                    whiskerprops=dict(color=fc, lw=1.0, ls='-'),
                    capprops=dict(color=fc, lw=1.0),
                    flierprops=dict(marker='.', ms=3, color=fc, alpha=0.5),
                )

        # nominal line + truth marker
        ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                   ls=LS_THRESHOLD, lw=LW_REF, zorder=5)
        ax.axvline(true_theta[d], color=COLOR_TRUTH,
                   ls=LS_TRUTH, lw=LW_REF*0.8, zorder=4)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.04, 1.15)
        ax.spines[['top','right']].set_visible(False)

        if row_i == 0:
            ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)
        if row_i == 1:
            ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
        if d == 0:
            ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)
            ax.text(-0.32, 0.5, row_lbl, transform=ax.transAxes,
                    fontsize=FONT_SIZE_ANNOT+1, rotation=90,
                    va='center', ha='right', color=col, fontweight='bold')

# shared legend (top-right panel)
axes[0, PARAM_DIM-1].legend(handles=[
    Patch(facecolor=COLOR_S1,  alpha=0.65, label=f'CD — {S1_LABEL}'),
    Patch(facecolor=COLOR_HPD, alpha=0.65, label=f'HPD — {S1_LABEL}'),
    Patch(facecolor=COLOR_S2,  alpha=0.65, label=f'CD — {S2_LABEL}'),
    Line2D([0],[0], color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF,
           label=f'Nominal ({CONFIDENCE_LEVEL:.0%})'),
], fontsize=FONT_SIZE_LEGEND, loc='upper right', framealpha=0.85)

fig.suptitle(
    f'Stratified Coverage: CD vs HPD ({CONFIDENCE_LEVEL:.0%} nominal)',
    fontsize=FONT_SIZE_SUPTITLE, y=1.01,
)
plt.tight_layout()
savefig('fig3_stratified_coverage.pdf')
plt.show()


# %%
# ─── Shared helper: one stratified-coverage figure for a single setting ───────
def plot_stratified_coverage(p_cd, cov_cd, p_hpd, cov_hpd,
                             col, setting_label, savename):
    """One figure (1 x PARAM_DIM) of tomographic CD-vs-HPD coverage boxplots
    for a single selection-bias setting."""
    fig, axes = plt.subplots(
        1, PARAM_DIM,
        figsize=(3.8*PARAM_DIM, 3.8),
        sharey=True,
    )
    # guard against PARAM_DIM == 1 (axes would not be an array)
    if PARAM_DIM == 1:
        axes = np.array([axes])

    for d in range(PARAM_DIM):
        ax = axes[d]
        lo, hi = PARAM_LO[d], PARAM_HI[d]
        bw  = (hi - lo) / N_TOMO_BINS
        off = bw * 0.20
        wid = bw * 0.32
        edges = np.linspace(lo, hi, N_TOMO_BINS + 1)

        for params, cov, fc, shift, lbl in [
            (p_cd,  cov_cd,  col,       -off, 'CD'),
            (p_hpd, cov_hpd, COLOR_HPD, +off, 'HPD'),
        ]:
            ctrs, data = [], []
            for b in range(N_TOMO_BINS):
                mk = (params[:, d] >= edges[b]) & (params[:, d] < edges[b+1])
                if mk.sum() < 3:
                    continue
                ctrs.append(0.5*(edges[b]+edges[b+1]))
                data.append(cov[mk])

            if ctrs:
                ax.boxplot(
                    data,
                    positions=[c+shift for c in ctrs],
                    widths=wid, patch_artist=True, manage_ticks=False,
                    boxprops=dict(facecolor=fc, alpha=0.65),
                    medianprops=dict(color='white', lw=1.8),
                    whiskerprops=dict(color=fc, lw=1.0, ls='-'),
                    capprops=dict(color=fc, lw=1.0),
                    flierprops=dict(marker='.', ms=3, color=fc, alpha=0.5),
                )

        # nominal line + truth marker
        ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL,
                   ls=LS_THRESHOLD, lw=LW_REF, zorder=5)
        ax.axvline(true_theta[d], color=COLOR_TRUTH,
                   ls=LS_TRUTH, lw=LW_REF*0.8, zorder=4)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.04, 1.15)
        ax.spines[['top','right']].set_visible(False)

        ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)
        ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
        if d == 0:
            ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)

    # per-figure legend keyed to this setting's CD color
    axes[PARAM_DIM-1].legend(handles=[
        Patch(facecolor=col,       alpha=0.65, label=f'CD — {setting_label}'),
        Patch(facecolor=COLOR_HPD, alpha=0.65, label=f'HPD — {setting_label}'),
        Line2D([0],[0], color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF,
               label=f'Nominal ({CONFIDENCE_LEVEL:.0%})'),
    ], fontsize=FONT_SIZE_LEGEND, loc='upper right', framealpha=0.85)

    fig.suptitle(
        f'Stratified Coverage: CD vs HPD — {setting_label} '
        f'({CONFIDENCE_LEVEL:.0%} nominal)',
        fontsize=FONT_SIZE_SUPTITLE, y=1.02,
    )
    plt.tight_layout()
    savefig(savename)
    plt.show()

# %%
# ─── Figure 3a: No Selection Bias ─────────────────────────────────────────────
plot_stratified_coverage(
    p_cd=s1_diag_params,  cov_cd=s1_mean_cov,
    p_hpd=s1_hpd_diag_params, cov_hpd=s1_hpd_indic_r,
    col=COLOR_S1, setting_label=S1_LABEL,
    savename='fig3a_stratified_coverage_no_bias.pdf',
)

# %%
# ─── Figure 3b: Selection Bias ────────────────────────────────────────────────
plot_stratified_coverage(
    p_cd=s2_diag_params,  cov_cd=s2_mean_cov,
    p_hpd=s2_hpd_diag_params, cov_hpd=s2_hpd_indic_r,
    col=COLOR_S2, setting_label=S2_LABEL,
    savename='fig3b_stratified_coverage_bias.pdf',
)

# %%
def plot_1d_intervals(res, hpd_pts, true_params, color, label, fname):
    y_positions = {'CD': 1, 'HPD': 0}
    height = 0.35

    fig, axes = plt.subplots(
        1, PARAM_DIM,
        figsize=(FIG_SIZE_1D_PANEL[0] * PARAM_DIM, FIG_SIZE_1D_PANEL[1]),
        sharey=True,
    )

    for d in range(PARAM_DIM):
        ax = axes[d]

        # CD interval
        _iv = res['oat_ivs'][0][d]
        ax.barh(y_positions['CD'], _iv[1] - _iv[0], left=_iv[0],
                height=height, color=color, alpha=ALPHA_REGION + 0.1)
        ax.scatter(res['focal_point'][d], y_positions['CD'],
                   marker=MARKER_FOCAL, s=MARKER_SIZE_SM,
                   color=COLOR_FOCAL, edgecolors='black',
                   linewidths=MARKER_EW, zorder=5)

        # HPD interval
        _hlo, _hhi = hpd_pts[:, d].min(), hpd_pts[:, d].max()
        ax.barh(y_positions['HPD'], _hhi - _hlo, left=_hlo,
                height=height, color=COLOR_HPD, alpha=ALPHA_REGION)

        # Truth
        ax.axvline(true_params[d], color=COLOR_TRUTH,
                   ls=LS_TRUTH, lw=LW_REF + 0.3, zorder=10)

        ax.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
        ax.set_xlim(PARAM_LO[d], PARAM_HI[d])
        ax.set_yticks(list(y_positions.values()))
        if d == 0:
            ax.set_yticklabels(['CD', 'HPD'], fontsize=FONT_SIZE_TICK)
        else:
            ax.set_yticklabels([])
        ax.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)

    axes[PARAM_DIM - 1].legend(handles=[
        Patch(facecolor=color,     alpha=ALPHA_REGION + 0.1, label='CD'),
        Patch(facecolor=COLOR_HPD, alpha=ALPHA_REGION,       label='HPD'),
        Line2D([0],[0], color=COLOR_TRUTH, ls=LS_TRUTH, lw=LW_REF, label='Truth'),
    ], fontsize=FONT_SIZE_LEGEND, loc='upper left')

    fig.suptitle(
        f'{int(CONFIDENCE_LEVEL*100)}\\% Confidence vs Credible Intervals — {label}',
        fontsize=FONT_SIZE_SUPTITLE,
    )
    plt.tight_layout()
    savefig(fname)
    plt.show()


# %%
plot_1d_intervals(s1_res, s1_res['hpd_pts'], true_theta,
                  COLOR_S1, S1_LABEL, 'fig5_1d_intervals_s1.pdf')

plot_1d_intervals(s2_res, s2_res['hpd_pts'], true_theta,
                  COLOR_S2, S2_LABEL, 'fig5_1d_intervals_s2.pdf')


# %%
# ─── Figure 4: Data Products — Point Estimates + Uncertainty from CD ──────────
# Panel A (top row): focal-point (point estimate) vs true parameter, per dimension
# Panel B (mid row): OAT half-interval widths vs true parameter
# Panel C (bottom): interval-width ratio  CD / HPD  (summary of how intervals compare)

from matplotlib.ticker import MaxNLocator

N_DIAG_STARS = len(s1_theta_diag_10)    # diagnostic stars with full OAT info

# ── extract OAT intervals for every diagnostic star ───────────────────────────
def _extract_oat_data(res, theta_diag, x_diag, model):
    """Returns focal_pts (N,D), half_widths (N,D), from OAT intervals."""
    theta_t = theta_diag if torch.is_tensor(theta_diag) \
              else torch.tensor(theta_diag, dtype=torch.float32)
    x_t     = x_diag if torch.is_tensor(x_diag) \
              else torch.tensor(x_diag, dtype=torch.float32)

    oat_ivs, _ = model.oat_intervals(
        x=x_t, point_estimates=None,
        confidence_level=CONFIDENCE_LEVEL,
        return_confidence_curve=False,
        evaluation_grid=eval_grid,
    )
    # oat_ivs: list of (D, 2) arrays  [lo, hi] per star
    fps = np.array([iv[:, 0] + 0.5*(iv[:, 1]-iv[:, 0]) for iv in oat_ivs])  # midpoints
    hws = np.array([0.5*(iv[:, 1] - iv[:, 0]) for iv in oat_ivs])            # half-widths
    return fps, hws

# Use precomputed OAT confidence regions if available (avoids re-running)
# s1_conf_regions is a list of (D,2) arrays from Section 6 (loaded from s1_inf)
def _from_conf_regions(conf_regions, theta_diag):
    theta_np = (theta_diag.numpy() if torch.is_tensor(theta_diag)
                else np.array(theta_diag))
    fps, hws = [], []
    for cr in conf_regions:
        cr = np.array(cr, dtype=float)
        if cr.ndim == 0 or cr.size == 0:
            # empty region — fill with NaN
            fps.append(np.full(PARAM_DIM, np.nan))
            hws.append(np.full(PARAM_DIM, np.nan))
        elif cr.ndim == 2 and cr.shape == (PARAM_DIM, 2):
            # (D, 2)  [lo, hi] per dimension
            fps.append(0.5*(cr[:, 0] + cr[:, 1]))
            hws.append(0.5*(cr[:, 1] - cr[:, 0]))
        elif cr.ndim == 2 and cr.shape[-1] == PARAM_DIM:
            # (n_accepted, D) — set of accepted grid points
            fps.append(0.5*(cr.max(axis=0) + cr.min(axis=0)))
            hws.append(0.5*(cr.max(axis=0) - cr.min(axis=0)))
        else:
            fps.append(np.full(PARAM_DIM, np.nan))
            hws.append(np.full(PARAM_DIM, np.nan))
    return np.vstack(fps), np.vstack(hws), theta_np


s1_fps, s1_hws, s1_true = _from_conf_regions(s1_conf_regions, s1_theta_diag_10)
s2_fps, s2_hws, s2_true = _from_conf_regions(s2_conf_regions, s2_theta_diag_10)

# HPD half-widths: compute from precomputed HPD region for each star
def _hpd_halfwidths(hpd_regions):
    """hpd_regions: list of (n_samples, D) arrays."""
    hws = []
    for pts in hpd_regions:
        pts = np.array(pts)
        hws.append(0.5*(pts.max(axis=0) - pts.min(axis=0)))
    return np.array(hws)

s1_hpd_hws = _hpd_halfwidths(s1_hpd_regions)
s2_hpd_hws = _hpd_halfwidths(s2_hpd_regions)

# ─── Build figure ─────────────────────────────────────────────────────────────
n_rows = 3
fig, axes = plt.subplots(
    n_rows, PARAM_DIM,
    figsize=(3.8*PARAM_DIM, 3.2*n_rows),
    sharex='col',
)

for d in range(PARAM_DIM):
    ax_pe   = axes[0, d]   # point estimate
    ax_hw   = axes[1, d]   # half-width
    ax_rat  = axes[2, d]   # CD/HPD width ratio

    # ── Panel A: focal point vs truth ─────────────────────────────────────────
    for fps, true, col, lbl in [
        (s1_fps, s1_true, COLOR_S1, S1_LABEL),
        (s2_fps, s2_true, COLOR_S2, S2_LABEL),
    ]:
        ax_pe.scatter(true[:, d], fps[:, d],
                      color=col, s=SCATTER_S+4, alpha=0.55,
                      rasterized=True, label=lbl)
    lo, hi = PARAM_LO[d], PARAM_HI[d]
    ax_pe.plot([lo, hi], [lo, hi], 'k--', lw=LW_REF, label='Perfect')
    ax_pe.set_ylabel('Point estimate', fontsize=FONT_SIZE_LABEL)
    ax_pe.set_title(PARAM_NAMES[d], fontsize=FONT_SIZE_TITLE)
    ax_pe.set_xlim(lo, hi);  ax_pe.set_ylim(lo, hi)

    # ── Panel B: CD half-width vs truth ───────────────────────────────────────
    for hws, true, col in [
        (s1_hws, s1_true, COLOR_S1),
        (s2_hws, s2_true, COLOR_S2),
    ]:
        ax_hw.scatter(true[:, d], hws[:, d],
                      color=col, s=SCATTER_S+4, alpha=0.55,
                      rasterized=True)
    ax_hw.axvline(true_theta[d], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.8)
    ax_hw.set_ylabel('CD half-width', fontsize=FONT_SIZE_LABEL)
    ax_hw.set_xlim(lo, hi);  ax_hw.set_ylim(bottom=0)

    # ── Panel C: CD/HPD half-width ratio ─────────────────────────────────────
    _eps = 1e-6
    for cd_hws, hpd_hws, true, col in [
        (s1_hws, s1_hpd_hws, s1_true, COLOR_S1),
        (s2_hws, s2_hpd_hws, s2_true, COLOR_S2),
    ]:
        n = min(len(cd_hws), len(hpd_hws))
        rat = cd_hws[:n, d] / (hpd_hws[:n, d] + _eps)
        ax_rat.scatter(true[:n, d], rat,
                       color=col, s=SCATTER_S+4, alpha=0.55,
                       rasterized=True)
    ax_rat.axhline(1.0, color='black', ls='--', lw=LW_REF)
    ax_rat.axhline(CONFIDENCE_LEVEL, color='#aaa', ls=':', lw=LW_REF*0.7)
    ax_rat.axvline(true_theta[d], color=COLOR_TRUTH, ls=':', lw=LW_REF*0.8)
    ax_rat.set_ylabel('CD / HPD width', fontsize=FONT_SIZE_LABEL)
    ax_rat.set_xlabel(PARAM_NAMES[d], fontsize=FONT_SIZE_LABEL)
    ax_rat.set_xlim(lo, hi);  ax_rat.set_ylim(bottom=0)

    for ax in [ax_pe, ax_hw, ax_rat]:
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=FONT_SIZE_TICK)
        if d > 0:
            ax.set_ylabel('')

# row labels on leftmost column
for row_i, lbl in enumerate(['Point estimate', 'CD half-width', 'CD/HPD width ratio']):
    axes[row_i, 0].set_ylabel(lbl, fontsize=FONT_SIZE_LABEL)

# legend
axes[0, PARAM_DIM-1].legend(handles=[
    Patch(facecolor=COLOR_S1, alpha=0.60, label=S1_LABEL),
    Patch(facecolor=COLOR_S2, alpha=0.60, label=S2_LABEL),
    Line2D([0],[0], color='black', ls='--', lw=LW_REF, label='Perfect / ratio=1'),
], fontsize=FONT_SIZE_LEGEND, loc='upper right')

fig.suptitle('Data Products: CD Point Estimates and Uncertainties',
             fontsize=FONT_SIZE_SUPTITLE, y=1.01)
plt.tight_layout()
savefig('fig4_data_products.pdf')
plt.show()


# %% [markdown]
# # FIGURE UPDATES - June 1

# %% [markdown]
# ### Figure 1 - Posterior Corner Plot

# %%
MARKER_TRUTH = "*"
COLOR_TRUTH = "#d62728"
MARKER_SIZE_SM = 50
MARKER_TITLE = "Target Star"
MARKER_EW = 0.8

# %%
from scipy.stats import gaussian_kde

def hpd_bbox(pts, level=0.95, pad=0.18, min_frac=0.01, full_range=None):
    """Ascending bbox (x0,x1,y0,y1) of the HPD point set at `level`."""
    try:
        dens = gaussian_kde(pts.T, bw_method='scott')(pts.T)
        sel  = pts[dens >= np.quantile(dens, 1.0 - level)]
        if len(sel) < 3:
            sel = pts
    except Exception:
        sel = pts
    x0, y0 = sel.min(0); x1, y1 = sel.max(0)
    dx, dy = x1 - x0, y1 - y0
    x0 -= pad*dx; x1 += pad*dx; y0 -= pad*dy; y1 += pad*dy
    if full_range is not None:                       # don't let the box collapse to a point
        (fx0, fx1), (fy0, fy1) = full_range
        mw, mh = min_frac*abs(fx1-fx0), min_frac*abs(fy1-fy0)
        if (x1-x0) < mw: c = 0.5*(x0+x1); x0, x1 = c-mw/2, c+mw/2
        if (y1-y0) < mh: c = 0.5*(y0+y1); y0, y1 = c-mh/2, c+mh/2
    return x0, x1, y0, y1

# %%
def hpd_1d_mask(x_grid, dens, level=0.90):
    """Boolean mask over x_grid where the 1D HPD region at `level` lies.
    HPD = highest-density set whose integrated mass = level."""
    dens = np.asarray(dens, float)
    dx   = np.abs(x_grid[1] - x_grid[0])          # uniform grid spacing
    order = np.argsort(dens)[::-1]                # densest cells first
    csum  = np.cumsum(dens[order]) * dx
    csum /= csum[-1]                              # normalize (KDE ~integrates to 1, but be safe)
    n_keep = np.searchsorted(csum, level) + 1
    thresh = dens[order][n_keep - 1]
    return dens >= thresh

# %%
D = PARAM_DIM
fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT,)
                        # gridspec_kw={'hspace':0.25, 'wspace':0.25})

FLIP = [True, True, False] + [False]*max(0, D-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

for i in range(D):
    for j in range(D):
        ax = axes[i, j]

        # DIAGONAL: 1D Posterior + shaded 90% HPD interval
        if i == j:
            with torch.no_grad():
                _samp_all = s1_posterior.sample((10_000,), x=x_obs[0]).numpy()
            _samp = _samp_all[:, j]
            _x = np.linspace(xlim(j)[0], xlim(j)[1], 10_000)
            from scipy.stats import gaussian_kde
            k1 = gaussian_kde(_samp, bw_method='scott')
            _dens = k1(_x)

            ax.plot(_x, _dens, color="blue", lw=1.5)

            # shade the 90% HPD region under the curve
            _mask = hpd_1d_mask(_x, _dens, level=CONFIDENCE_LEVEL)
            ax.fill_between(_x, _dens, where=_mask,
                            color="blue", alpha=0.25, lw=0,
                            interpolate=True)

            ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(bottom=0)

        # # DIAGONAL: 1D Posterior
        # if i == j:
        #     with torch.no_grad():
        #         _samp_all = s1_posterior.sample((10_000,), x = x_obs[0]).numpy()
        #     _samp = _samp_all[:, j]
        #     _x = np.linspace(xlim(j)[0], xlim(j)[1], 10_000)
        #     from scipy.stats import gaussian_kde
        #     k1 = gaussian_kde(_samp, bw_method='scott')
        #     ax.plot(_x, k1(_x), color="blue", lw=1.5)
        #     ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
        #     ax.set_xlim(*xlim(j))
        #     ax.set_ylim(bottom=0)

        # # UPPER-RIGHT: 2D Posterior
        # if j > i:
        #     with torch.no_grad():
        #         _samp_all = s1_posterior.sample((10_000,), x=x_obs[0]).numpy()
        #     _xj = _samp_all[:, j]              # x-axis param (column)
        #     _yi = _samp_all[:, i]              # y-axis param (row)

        #     # bin over the SORTED range so counts and coords share an extent
        #     _xr = sorted(xlim(j))              # (lo, hi) ascending, regardless of FLIP
        #     _yr = sorted(ylim(i))
        #     H, xe, ye = np.histogram2d(_xj, _yi, bins=100, range=[_xr, _yr])
        #     _xc = 0.5 * (xe[:-1] + xe[1:])     # 100 bin centers
        #     _yc = 0.5 * (ye[:-1] + ye[1:])

        #     ax.pcolormesh(
        #         _xc, _yc, H.T,                 # H is (nx, ny); .T -> (rows=y, cols=x)
        #         cmap='magma', shading='gouraud', alpha=0.8, rasterized=True,
        #     )
        #     ax.scatter(true_theta[j], true_theta[i],
        #                marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
        #                color=COLOR_TRUTH, edgecolors='black',
        #                linewidths=MARKER_EW, zorder=10)
        #     ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))   # FLIP via inverted limits
        #     ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)

        # UPPER-RIGHT: 2D Posterior  (full-range density + boxed zoom inset)
        if j > i:
            with torch.no_grad():
                _samp_all = s1_posterior.sample((10_000,), x=x_obs[0]).numpy()
            _xj = _samp_all[:, j]
            _yi = _samp_all[:, i]
            _pts = np.column_stack([_xj, _yi])
            _xr, _yr = sorted(xlim(j)), sorted(ylim(i))

            # --- main density over the full prior range ---
            H, xe, ye = np.histogram2d(_xj, _yi, bins=60, range=[_xr, _yr])
            ax.pcolormesh(0.5*(xe[:-1]+xe[1:]), 0.5*(ye[:-1]+ye[1:]), H.T,
                          cmap='plasma', shading='gouraud', alpha=0.8, rasterized=True)
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
            ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)

            # --- HPD bounding box (ascending), clipped to the panel ---
            bx0, bx1, by0, by1 = hpd_bbox(_pts, level=0.95, full_range=(_xr, _yr))
            bx0, bx1 = max(bx0, _xr[0]), min(bx1, _xr[1])
            by0, by1 = max(by0, _yr[0]), min(by1, _yr[1])

            # --- zoomed inset parked in the top-right of the panel ---
            axins = ax.inset_axes([0.46, 0.52, 0.50, 0.44])
            Hz, xez, yez = np.histogram2d(_xj, _yi, bins=12,
                                          range=[[bx0, bx1], [by0, by1]])
            axins.pcolormesh(0.5*(xez[:-1]+xez[1:]), 0.5*(yez[:-1]+yez[1:]), Hz.T,
                             cmap='plasma', shading='gouraud', rasterized=True)
            axins.scatter(true_theta[j], true_theta[i],
                          marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                          edgecolors='black', linewidths=MARKER_EW, zorder=10)

            # match parent orientation (respect FLIP) via inverted limits
            axins.set_xlim((bx1, bx0) if FLIP[j] else (bx0, bx1))
            axins.set_ylim((by1, by0) if FLIP[i] else (by0, by1))
            axins.set_xticks([]); axins.set_yticks([])
            for _s in axins.spines.values():
                _s.set_edgecolor('black'); _s.set_linewidth(0.8)
            axins.patch.set_alpha(1.0)                # opaque so the main panel doesn't bleed through

            # box on the parent + connector lines to the inset
            ax.indicate_inset([bx0, by0, bx1-bx0, by1-by0], inset_ax=axins,
                              edgecolor='black', linewidth=0.8, alpha=0.9)

        # LOWER-LEFT: HPD region (alpha-shape)
        if j < i:
            _dx, _dy = j, i
            def _bg_kde(ax):
                sns.kdeplot(x=_y_bg[:, _dx], y=_y_bg[:, _dy], ax=ax,
                            fill=True, color=COLOR_TRAIN_BG,
                            thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)
            _bg_kde(ax)
            _plot_region(ax, s1_res['hpd_pts'][:, [j, i]], color="blue")
            ax.scatter(true_theta[j], true_theta[i],
                        marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                        color=COLOR_TRUTH, edgecolors='black',
                        linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(*ylim(i))
    
    # ---- labels & edge-only tick numbering --------------------------------
    PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']
    # with units, if you want them for the ApJ figure:
    # PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}\ \mathrm{[K]}$', r'$\mathrm{[Fe/H]}$']
    LABEL_FS = 12

    for i in range(D):
        for j in range(D):
            ax = axes[i, j]

            ax.tick_params(which='both', length=3.5)      # restore ticks

            on_bottom = (i == D - 1)
            on_left   = (j == 0)                           # include (0,0) now

            # keep tick marks; show value labels only on outer bottom/left edges
            ax.tick_params(labelbottom=on_bottom, labelleft=on_left)

            ax.set_xlabel(PARAM_LABELS[j] if on_bottom else '', fontsize=LABEL_FS)
            ax.set_ylabel(PARAM_LABELS[i] if on_left   else '', fontsize=LABEL_FS)

            if i == j:                                     # diagonal y = density
                # keep the ylabel (set above for j==0) and keep tick MARKS,
                # but hide the density value numbers
                ax.tick_params(labelleft=False)

    fig.align_labels()
    fig.subplots_adjust(hspace=0.06, wspace=0.06)

# %%
D = PARAM_DIM
fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT)

FLIP = [True, True, False] + [False]*max(0, D-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

from scipy.stats import gaussian_kde
pcm = None   # handle for the colorbar

for i in range(D):
    for j in range(D):
        ax = axes[i, j]

        # DIAGONAL: 1D Posterior + shaded 90% HPD interval
        if i == j:
            with torch.no_grad():
                _samp_all = s1_posterior.sample((10_000,), x=x_obs[0]).numpy()
            _samp = _samp_all[:, j]
            _x = np.linspace(xlim(j)[0], xlim(j)[1], 10_000)
            k1 = gaussian_kde(_samp, bw_method='scott')
            _dens = k1(_x)
            ax.plot(_x, _dens, color="blue", lw=1.5)
            _mask = hpd_1d_mask(_x, _dens, level=CONFIDENCE_LEVEL)
            ax.fill_between(_x, _dens, where=_mask,
                            color="blue", alpha=0.25, lw=0, interpolate=True)
            ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(bottom=0)

        # UPPER-RIGHT: 2D Posterior (normalized density + boxed zoom inset)
        if j > i:
            with torch.no_grad():
                _samp_all = s1_posterior.sample((10_000,), x=x_obs[0]).numpy()
            _xj = _samp_all[:, j]
            _yi = _samp_all[:, i]
            _pts = np.column_stack([_xj, _yi])
            _xr, _yr = sorted(xlim(j)), sorted(ylim(i))

            # main density, normalized to its own peak so the colorbar is shared
            H, xe, ye = np.histogram2d(_xj, _yi, bins=60, range=[_xr, _yr])
            H = H / H.max() if H.max() > 0 else H
            pcm = ax.pcolormesh(0.5*(xe[:-1]+xe[1:]), 0.5*(ye[:-1]+ye[1:]), H.T,
                                cmap='plasma', vmin=0, vmax=1,
                                shading='gouraud', alpha=0.8, rasterized=True)
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
            ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)

            bx0, bx1, by0, by1 = hpd_bbox(_pts, level=0.95, full_range=(_xr, _yr))
            bx0, bx1 = max(bx0, _xr[0]), min(bx1, _xr[1])
            by0, by1 = max(by0, _yr[0]), min(by1, _yr[1])

            axins = ax.inset_axes([0.46, 0.52, 0.50, 0.44])
            Hz, xez, yez = np.histogram2d(_xj, _yi, bins=12, range=[[bx0, bx1], [by0, by1]])
            Hz = Hz / Hz.max() if Hz.max() > 0 else Hz
            axins.pcolormesh(0.5*(xez[:-1]+xez[1:]), 0.5*(yez[:-1]+yez[1:]), Hz.T,
                             cmap='plasma', vmin=0, vmax=1,
                             shading='gouraud', rasterized=True)
            axins.scatter(true_theta[j], true_theta[i],
                          marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                          edgecolors='black', linewidths=MARKER_EW, zorder=10)
            axins.set_xlim((bx1, bx0) if FLIP[j] else (bx0, bx1))
            axins.set_ylim((by1, by0) if FLIP[i] else (by0, by1))
            axins.set_xticks([]); axins.set_yticks([])
            for _s in axins.spines.values():
                _s.set_edgecolor('black'); _s.set_linewidth(0.8)
            axins.patch.set_alpha(1.0)
            ax.indicate_inset([bx0, by0, bx1-bx0, by1-by0], inset_ax=axins,
                              edgecolor='black', linewidth=0.8, alpha=0.9)

        # LOWER-LEFT: HPD region (alpha-shape)
        if j < i:
            _dx, _dy = j, i
            def _bg_kde(ax):
                sns.kdeplot(x=_y_bg[:, _dx], y=_y_bg[:, _dy], ax=ax,
                            fill=True, color=COLOR_TRAIN_BG,
                            thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)
            _bg_kde(ax)
            _plot_region(ax, s1_res['hpd_pts'][:, [j, i]], color="blue")
            ax.scatter(true_theta[j], true_theta[i],
                        marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                        color=COLOR_TRUTH, edgecolors='black',
                        linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(*ylim(i))

# ---- labels & edge-only tick numbering -----------------------------------
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']
LABEL_FS = 12

for i in range(D):
    for j in range(D):
        ax = axes[i, j]
        ax.tick_params(which='both', length=3.5)
        on_bottom = (i == D - 1)
        on_left   = (j == 0)
        ax.tick_params(labelbottom=on_bottom, labelleft=on_left)
        ax.set_xlabel(PARAM_LABELS[j] if on_bottom else '', fontsize=LABEL_FS)
        ax.set_ylabel(PARAM_LABELS[i] if on_left   else '', fontsize=LABEL_FS)
        if i == j:
            ax.tick_params(labelleft=False)

fig.align_labels()
fig.subplots_adjust(hspace=0.06, wspace=0.06)

# ---- colorbar for the posterior density surfaces ----------------------------
if pcm is not None:
    cb = fig.colorbar(pcm, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label('Normalized Posterior Density', fontsize=LABEL_FS)

savefig('fig1_posterior_corner_s1.pdf')
plt.show()

# %%
import matplotlib.cm as cm

D = PARAM_DIM
fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT)

FLIP = [True, True, False] + [False]*max(0, D-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

from scipy.stats import gaussian_kde
_zero = cm.get_cmap('plasma')(0.0)   # plasma's lowest color, for empty inset cells
pcm = None                            # handle for the colorbar

for i in range(D):
    for j in range(D):
        ax = axes[i, j]

        # DIAGONAL: 1D Posterior + shaded 90% HPD interval
        if i == j:
            with torch.no_grad():
                _samp_all = s1_posterior.sample((10_000,), x=x_obs[0]).numpy()
            _samp = _samp_all[:, j]
            _x = np.linspace(xlim(j)[0], xlim(j)[1], 10_000)
            k1 = gaussian_kde(_samp, bw_method='scott')
            _dens = k1(_x)
            ax.plot(_x, _dens, color="blue", lw=1.5)
            _mask = hpd_1d_mask(_x, _dens, level=CONFIDENCE_LEVEL)
            ax.fill_between(_x, _dens, where=_mask,
                            color="blue", alpha=0.25, lw=0, interpolate=True)
            ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(bottom=0)

        # UPPER-RIGHT: 2D Posterior (normalized density + boxed zoom inset)
        if j > i:
            with torch.no_grad():
                _samp_all = s1_posterior.sample((10_000,), x=x_obs[0]).numpy()
            _xj = _samp_all[:, j]
            _yi = _samp_all[:, i]
            _pts = np.column_stack([_xj, _yi])
            _xr, _yr = sorted(xlim(j)), sorted(ylim(i))

            # main density, normalized to its own peak so the colorbar is shared
            H, xe, ye = np.histogram2d(_xj, _yi, bins=60, range=[_xr, _yr])
            H = H / H.max() if H.max() > 0 else H
            pcm = ax.pcolormesh(0.5*(xe[:-1]+xe[1:]), 0.5*(ye[:-1]+ye[1:]), H.T,
                                cmap='plasma', vmin=0, vmax=1,
                                shading='gouraud', alpha=0.8, rasterized=True)
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))
            ax.set_yticklabels([]);  ax.tick_params(axis='y', length=0)

            bx0, bx1, by0, by1 = hpd_bbox(_pts, level=0.95, full_range=(_xr, _yr))
            bx0, bx1 = max(bx0, _xr[0]), min(bx1, _xr[1])
            by0, by1 = max(by0, _yr[0]), min(by1, _yr[1])

            axins = ax.inset_axes([0.46, 0.52, 0.50, 0.44])
            axins.set_facecolor(_zero)        # empty cells render dark, not white
            Hz, xez, yez = np.histogram2d(_xj, _yi, bins=12, range=[[bx0, bx1], [by0, by1]])
            Hz = Hz / Hz.max() if Hz.max() > 0 else Hz
            axins.pcolormesh(0.5*(xez[:-1]+xez[1:]), 0.5*(yez[:-1]+yez[1:]), Hz.T,
                             cmap='plasma', vmin=0, vmax=1,
                             shading='gouraud', rasterized=True)
            axins.scatter(true_theta[j], true_theta[i],
                          marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                          edgecolors='black', linewidths=MARKER_EW, zorder=10)
            axins.set_xlim((bx1, bx0) if FLIP[j] else (bx0, bx1))
            axins.set_ylim((by1, by0) if FLIP[i] else (by0, by1))
            axins.set_xticks([]); axins.set_yticks([])
            for _s in axins.spines.values():
                _s.set_edgecolor('black'); _s.set_linewidth(0.8)
            ax.indicate_inset([bx0, by0, bx1-bx0, by1-by0], inset_ax=axins,
                              edgecolor='black', linewidth=0.8, alpha=0.9)

        # LOWER-LEFT: HPD region (alpha-shape)
        if j < i:
            _dx, _dy = j, i
            def _bg_kde(ax):
                sns.kdeplot(x=_y_bg[:, _dx], y=_y_bg[:, _dy], ax=ax,
                            fill=True, color=COLOR_TRAIN_BG,
                            thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)
            _bg_kde(ax)
            _plot_region(ax, s1_res['hpd_pts'][:, [j, i]], color="blue")
            ax.scatter(true_theta[j], true_theta[i],
                        marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                        color=COLOR_TRUTH, edgecolors='black',
                        linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(*ylim(i))

# ---- labels & edge-only tick numbering -----------------------------------
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']
LABEL_FS = 12

for i in range(D):
    for j in range(D):
        ax = axes[i, j]
        ax.tick_params(which='both', length=3.5)
        on_bottom = (i == D - 1)
        on_left   = (j == 0)
        ax.tick_params(labelbottom=on_bottom, labelleft=on_left)
        ax.set_xlabel(PARAM_LABELS[j] if on_bottom else '', fontsize=LABEL_FS)
        ax.set_ylabel(PARAM_LABELS[i] if on_left   else '', fontsize=LABEL_FS)
        if i == j:
            ax.tick_params(labelleft=False)

fig.align_labels()
fig.subplots_adjust(hspace=0.06, wspace=0.06)

# ---- colorbar for the posterior density surfaces ----------------------------
if pcm is not None:
    cb = fig.colorbar(pcm, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label('Posterior density (normalized)', fontsize=LABEL_FS)

savefig('fig1_posterior_corner_s1.pdf')
plt.show()

# %% [markdown]
# ### Figure 2 - Confidence Distribution Corner Plot

# %%
D = PARAM_DIM
fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT)

FLIP = [True, True, False] + [False]*max(0, D-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

_alpha = 1.0 - CONFIDENCE_LEVEL

# global max p-value across all 1D diagonal slices
_diag_ymax = max(s1_res['oat_pvals'][0, d].max() for d in range(D))
_diag_top  = 0.05 + _diag_ymax

for i in range(D):
    for j in range(D):
        ax = axes[i, j]

        # # DIAGONAL: 1D confidence distribution (p-value curve)
        # if i == j:
        #     _pv = s1_res['oat_pvals'][0, j]
        #     _gv = s1_res['oat_grid'][j]
        #     ax.plot(_gv, _pv, color="green", lw=1.5)
        #     ax.fill_between(_gv, _pv, _alpha, where=(_pv >= _alpha),
        #                     color="green", alpha=0.18)
        #     ax.axhline(_alpha, color=COLOR_THRESHOLD, ls=LS_THRESHOLD, lw=LW_REF*0.8)
        #     ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
        #     ax.set_xlim(*xlim(j))
        #     ax.set_ylim(-0.02, 1.08)

        # DIAGONAL: 1D confidence distribution (p-value curve)
        if i == j:
            _pv = s1_res['oat_pvals'][0, j]
            _gv = s1_res['oat_grid'][j]
            ax.plot(_gv, _pv, color="green", lw=1.5)
            ax.fill_between(_gv, _pv, _alpha, where=(_pv >= _alpha),
                            color="green", alpha=0.18)
            ax.axhline(_alpha, color=COLOR_THRESHOLD, ls=LS_THRESHOLD, lw=LW_REF*0.8)
            ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(-0.02, _diag_top)

        # UPPER-RIGHT: 2D CD slice (region density + boxed zoom inset)
        if j > i:
            _pts_all = s1_res['oat_2d'][(i, j)]          # (n_pts, D) accepted CD region
            _xj, _yi = _pts_all[:, j], _pts_all[:, i]
            _pts = np.column_stack([_xj, _yi])
            _xr, _yr = sorted(xlim(j)), sorted(ylim(i))

            H, xe, ye = np.histogram2d(_xj, _yi, bins=60, range=[_xr, _yr])
            ax.pcolormesh(0.5*(xe[:-1]+xe[1:]), 0.5*(ye[:-1]+ye[1:]), H.T,
                          cmap='plasma', shading='gouraud', alpha=0.8, rasterized=True)
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

            bx0, bx1, by0, by1 = hpd_bbox(_pts, level=0.95, full_range=(_xr, _yr))
            bx0, bx1 = max(bx0, _xr[0]), min(bx1, _xr[1])
            by0, by1 = max(by0, _yr[0]), min(by1, _yr[1])

            axins = ax.inset_axes([0.46, 0.52, 0.50, 0.44])
            Hz, xez, yez = np.histogram2d(_xj, _yi, bins=12, range=[[bx0, bx1], [by0, by1]])
            axins.pcolormesh(0.5*(xez[:-1]+xez[1:]), 0.5*(yez[:-1]+yez[1:]), Hz.T,
                             cmap='plasma', shading='gouraud', rasterized=True)
            axins.scatter(true_theta[j], true_theta[i],
                          marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                          edgecolors='black', linewidths=MARKER_EW, zorder=10)
            axins.set_xlim((bx1, bx0) if FLIP[j] else (bx0, bx1))
            axins.set_ylim((by1, by0) if FLIP[i] else (by0, by1))
            axins.set_xticks([]); axins.set_yticks([])
            for _s in axins.spines.values():
                _s.set_edgecolor('black'); _s.set_linewidth(0.8)
            axins.patch.set_alpha(1.0)
            ax.indicate_inset([bx0, by0, bx1-bx0, by1-by0], inset_ax=axins,
                              edgecolor='black', linewidth=0.8, alpha=0.9)

        # LOWER-LEFT: 2D confidence region (alpha-shape)
        if j < i:
            _dx, _dy = j, i
            def _bg_kde(ax):
                sns.kdeplot(x=_y_bg[:, _dx], y=_y_bg[:, _dy], ax=ax,
                            fill=True, color=COLOR_TRAIN_BG,
                            thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)
            _bg_kde(ax)
            _cd_pts = s1_res['oat_2d'][(j, i)]           # key is (min,max)=(j,i)
            _plot_region(ax, _cd_pts[:, [j, i]], color="green")
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                       color=COLOR_TRUTH, edgecolors='black',
                       linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

# ---- labels & edge-only tick numbering -----------------------------------
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']
LABEL_FS = 12

for i in range(D):
    for j in range(D):
        ax = axes[i, j]
        ax.tick_params(which='both', length=3.5)
        on_bottom = (i == D - 1)
        on_left   = (j == 0)
        ax.tick_params(labelbottom=on_bottom, labelleft=on_left)
        ax.set_xlabel(PARAM_LABELS[j] if on_bottom else '', fontsize=LABEL_FS)
        ax.set_ylabel(PARAM_LABELS[i] if on_left   else '', fontsize=LABEL_FS)
        if i == j:                       # diagonal y = p-value; hide numbers, keep marks
            ax.tick_params(labelleft=False)

fig.align_labels()
fig.subplots_adjust(hspace=0.06, wspace=0.06)
savefig('fig2_cd_corner_s1.pdf')
plt.show()

# %%
D = PARAM_DIM
fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT)

FLIP = [True, True, False] + [False]*max(0, D-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

_alpha  = 1.0 - CONFIDENCE_LEVEL
_calib  = s1_model.calibration_model[f'{CONFIDENCE_LEVEL:.2f}']
_ref    = np.asarray(s1_res['focal_point']).ravel().astype(np.float32)  # slice through focal point
_N2D    = 70                                                            # surface grid resolution
_FRAC   = 0.12                                                          # zoom window = ±_FRAC of axis range

# ---- log-posterior λ(θ, x_obs) at each row of theta_grid --------------------
def _ts_lambda(theta_grid):
    _th = torch.tensor(theta_grid, dtype=torch.float32)
    _x  = x_obs[0:1]                       # single observed sample
    with torch.no_grad():
        lam = s1_model.test_statistic.evaluate(_th, _x, mode='confidence_sets')  # (1, n_params)
    return np.asarray(lam).ravel()

def _cd_surface(j, i):
    """Calibrated p-value surface F̂(λ(θ,x)|θ) over (θ_j, θ_i), other dims at _ref."""
    _gj = np.linspace(*sorted(xlim(j)), _N2D)
    _gi = np.linspace(*sorted(ylim(i)), _N2D)
    GJ, GI = np.meshgrid(_gj, _gi)
    theta = np.tile(_ref, (GJ.size, 1))
    theta[:, j] = GJ.ravel()
    theta[:, i] = GI.ravel()
    lam  = _ts_lambda(theta)
    X    = np.column_stack([lam, theta])
    pval = _calib.predict_proba(X)[:, 1].reshape(GJ.shape)
    return _gj, _gi, pval

for i in range(D):
    for j in range(D):
        ax = axes[i, j]

        # DIAGONAL: 1D confidence distribution (p-value curve)
        if i == j:
            _pv = s1_res['oat_pvals'][0, j]
            _gv = s1_res['oat_grid'][j]
            ax.plot(_gv, _pv, color="green", lw=1.5)
            ax.fill_between(_gv, _pv, _alpha, where=(_pv >= _alpha),
                            color="green", alpha=0.18)
            ax.axhline(_alpha, color=COLOR_THRESHOLD, ls=LS_THRESHOLD, lw=LW_REF*0.8)
            ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(-0.02, 1.08)

        # UPPER-RIGHT: 2D confidence-distribution SURFACE (p-value field) + α contour
        if j > i:
            _gj, _gi, _pval = _cd_surface(j, i)

            pcm = ax.pcolormesh(_gj, _gi, _pval, cmap='plasma',
                                vmin=0, vmax=1, shading='gouraud',
                                alpha=0.9, rasterized=True)
            ax.contour(_gj, _gi, _pval, levels=[_alpha],
                       colors='white', linewidths=1.0)
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

            # zoom box: delta-window centered on the truth (red star)
            _xr, _yr = sorted(xlim(j)), sorted(ylim(i))
            _cx, _cy = float(true_theta[j]), float(true_theta[i])
            _hx = _FRAC * abs(_xr[1] - _xr[0])
            _hy = _FRAC * abs(_yr[1] - _yr[0])
            bx0, bx1 = _cx - _hx, _cx + _hx
            by0, by1 = _cy - _hy, _cy + _hy
            bx0, bx1 = max(bx0, _xr[0]), min(bx1, _xr[1])
            by0, by1 = max(by0, _yr[0]), min(by1, _yr[1])

            axins = ax.inset_axes([0.46, 0.52, 0.50, 0.44])
            _zj = np.linspace(bx0, bx1, _N2D)
            _zi = np.linspace(by0, by1, _N2D)
            ZJ, ZI = np.meshgrid(_zj, _zi)
            thz = np.tile(_ref, (ZJ.size, 1))
            thz[:, j] = ZJ.ravel(); thz[:, i] = ZI.ravel()
            _pz = _calib.predict_proba(
                np.column_stack([_ts_lambda(thz), thz]))[:, 1].reshape(ZJ.shape)
            
            axins.pcolormesh(_zj, _zi, _pz, cmap='plasma', vmin=0, vmax=1,
                             shading='gouraud', rasterized=True)
            axins.contour(_zj, _zi, _pz, levels=[_alpha],
                          colors='white', linewidths=0.9)
            axins.scatter(true_theta[j], true_theta[i],
                          marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                          edgecolors='black', linewidths=MARKER_EW, zorder=10)
            axins.set_xlim((bx1, bx0) if FLIP[j] else (bx0, bx1))
            axins.set_ylim((by1, by0) if FLIP[i] else (by0, by1))
            axins.set_xticks([]); axins.set_yticks([])
            for _s in axins.spines.values():
                _s.set_edgecolor('black'); _s.set_linewidth(0.8)
            axins.patch.set_alpha(1.0)
            ax.indicate_inset([bx0, by0, bx1-bx0, by1-by0], inset_ax=axins,
                              edgecolor='black', linewidth=0.8, alpha=0.9)

        # LOWER-LEFT: 2D confidence region (alpha-shape)
        if j < i:
            _dx, _dy = j, i
            def _bg_kde(ax):
                sns.kdeplot(x=_y_bg[:, _dx], y=_y_bg[:, _dy], ax=ax,
                            fill=True, color=COLOR_TRAIN_BG,
                            thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)
            _bg_kde(ax)
            _cd_pts = s1_res['oat_2d'][(j, i)]
            _plot_region(ax, _cd_pts[:, [j, i]], color="green")
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                       color=COLOR_TRUTH, edgecolors='black',
                       linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

# ---- labels & edge-only tick numbering -----------------------------------
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']
LABEL_FS = 12

for i in range(D):
    for j in range(D):
        ax = axes[i, j]
        ax.tick_params(which='both', length=3.5)
        on_bottom = (i == D - 1)
        on_left   = (j == 0)
        ax.tick_params(labelbottom=on_bottom, labelleft=on_left)
        ax.set_xlabel(PARAM_LABELS[j] if on_bottom else '', fontsize=LABEL_FS)
        ax.set_ylabel(PARAM_LABELS[i] if on_left   else '', fontsize=LABEL_FS)
        if i == j:
            ax.tick_params(labelleft=False)

fig.align_labels()
fig.subplots_adjust(hspace=0.06, wspace=0.06)
savefig('fig2_cd_corner_s1.pdf')
plt.show()

# %%
D = PARAM_DIM
fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT)

FLIP = [True, True, False] + [False]*max(0, D-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

_alpha  = 1.0 - CONFIDENCE_LEVEL
_calib  = s1_model.calibration_model[f'{CONFIDENCE_LEVEL:.2f}']
_ref    = np.asarray(s1_res['focal_point']).ravel().astype(np.float32)  # fixed θ for the slice
_N2D    = 70
_FRAC   = 0.12

# ---- log-posterior λ(θ, x_obs) at each row of theta_grid --------------------
def _ts_lambda(theta_grid):
    _th = torch.tensor(theta_grid, dtype=torch.float32)
    _x  = x_obs[0:1]
    with torch.no_grad():
        lam = s1_model.test_statistic.evaluate(_th, _x, mode='confidence_sets')  # (1, n_params)
    return np.asarray(lam).ravel()

def _cd_surface(j, i):
    """CD surface F̂(λ(θ,x)|θ) over (θ_j, θ_i), third dim held fixed at _ref (OAT-style slice)."""
    _gj = np.linspace(*sorted(xlim(j)), _N2D)
    _gi = np.linspace(*sorted(ylim(i)), _N2D)
    GJ, GI = np.meshgrid(_gj, _gi)
    theta = np.tile(_ref, (GJ.size, 1))          # non-plotted dims fixed at _ref
    theta[:, j] = GJ.ravel()
    theta[:, i] = GI.ravel()
    lam  = _ts_lambda(theta)
    X    = np.column_stack([lam, theta])
    pval = _calib.predict_proba(X)[:, 1].reshape(GJ.shape)
    return _gj, _gi, pval

for i in range(D):
    for j in range(D):
        ax = axes[i, j]

        # DIAGONAL: 1D OAT confidence distribution (p-value curve)
        if i == j:
            _pv = s1_res['oat_pvals'][0, j]
            _gv = s1_res['oat_grid'][j]
            ax.plot(_gv, _pv, color="green", lw=1.5)
            ax.fill_between(_gv, _pv, _alpha, where=(_pv >= _alpha),
                            color="green", alpha=0.18)
            ax.axhline(_alpha, color=COLOR_THRESHOLD, ls=LS_THRESHOLD, lw=LW_REF*0.8)
            ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(-0.02, 1.08)

        # UPPER-RIGHT: 2D CD surface, third dim held fixed at _ref + α contour
        if j > i:
            _gj, _gi, _pval = _cd_surface(j, i)

            pcm = ax.pcolormesh(_gj, _gi, _pval, cmap='plasma',
                                vmin=0, vmax=1, shading='gouraud',
                                alpha=0.9, rasterized=True)
            ax.contour(_gj, _gi, _pval, levels=[_alpha],
                       colors='black', linewidths=1.0, linestyles=':')   # black dotted
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

            # zoom inset centered on the truth (handles bimodal regions)
            _xr, _yr = sorted(xlim(j)), sorted(ylim(i))
            _cx, _cy = float(true_theta[j]), float(true_theta[i])
            _hx = _FRAC * abs(_xr[1] - _xr[0]); _hy = _FRAC * abs(_yr[1] - _yr[0])
            bx0, bx1 = max(_cx-_hx, _xr[0]), min(_cx+_hx, _xr[1])
            by0, by1 = max(_cy-_hy, _yr[0]), min(_cy+_hy, _yr[1])

            axins = ax.inset_axes([0.46, 0.52, 0.50, 0.44])
            _zj = np.linspace(bx0, bx1, _N2D)
            _zi = np.linspace(by0, by1, _N2D)
            ZJ, ZI = np.meshgrid(_zj, _zi)
            thz = np.tile(_ref, (ZJ.size, 1))
            thz[:, j] = ZJ.ravel(); thz[:, i] = ZI.ravel()
            _pz = _calib.predict_proba(
                np.column_stack([_ts_lambda(thz), thz]))[:, 1].reshape(ZJ.shape)
            axins.pcolormesh(_zj, _zi, _pz, cmap='plasma', vmin=0, vmax=1,
                             shading='gouraud', rasterized=True)
            axins.contour(_zj, _zi, _pz, levels=[_alpha],
                          colors='black', linewidths=0.9, linestyles=':')  # black dotted
            axins.scatter(true_theta[j], true_theta[i],
                          marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                          edgecolors='black', linewidths=MARKER_EW, zorder=10)
            axins.set_xlim((bx1, bx0) if FLIP[j] else (bx0, bx1))
            axins.set_ylim((by1, by0) if FLIP[i] else (by0, by1))
            axins.set_xticks([]); axins.set_yticks([])
            for _s in axins.spines.values():
                _s.set_edgecolor('black'); _s.set_linewidth(0.8)
            axins.patch.set_alpha(1.0)
            ax.indicate_inset([bx0, by0, bx1-bx0, by1-by0], inset_ax=axins,
                              edgecolor='black', linewidth=0.8, alpha=0.9)

        # LOWER-LEFT: 2D OAT confidence region (alpha-shape)
        if j < i:
            _dx, _dy = j, i
            def _bg_kde(ax):
                sns.kdeplot(x=_y_bg[:, _dx], y=_y_bg[:, _dy], ax=ax,
                            fill=True, color=COLOR_TRAIN_BG,
                            thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)
            _bg_kde(ax)
            _cd_pts = s1_res['oat_2d'][(j, i)]
            _plot_region(ax, _cd_pts[:, [j, i]], color="green")
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                       color=COLOR_TRUTH, edgecolors='black',
                       linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

# ---- labels & edge-only tick numbering -----------------------------------
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']
LABEL_FS = 12

for i in range(D):
    for j in range(D):
        ax = axes[i, j]
        ax.tick_params(which='both', length=3.5)
        on_bottom = (i == D - 1)
        on_left   = (j == 0)
        ax.tick_params(labelbottom=on_bottom, labelleft=on_left)
        ax.set_xlabel(PARAM_LABELS[j] if on_bottom else '', fontsize=LABEL_FS)
        ax.set_ylabel(PARAM_LABELS[i] if on_left   else '', fontsize=LABEL_FS)
        if i == j:
            ax.tick_params(labelleft=False)

fig.align_labels()
fig.subplots_adjust(hspace=0.06, wspace=0.06)
savefig('fig2_cd_corner_s1.pdf')
plt.show()

# %%
from matplotlib.colors import TwoSlopeNorm

D = PARAM_DIM
fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT)

FLIP = [True, True, False] + [False]*max(0, D-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

_alpha  = 1.0 - CONFIDENCE_LEVEL
_calib  = s1_model.calibration_model[f'{CONFIDENCE_LEVEL:.2f}']
_ref    = np.asarray(s1_res['focal_point']).ravel().astype(np.float32)  # fixed θ for the slice
_N2D    = 70
_FRAC   = 0.12

_CDCMAP = 'RdYlBu'
_cdnorm = TwoSlopeNorm(vmin=0.0, vcenter=_alpha, vmax=1.0)   # red<α (excluded), blue>α (included)

# ---- log-posterior λ(θ, x_obs) at each row of theta_grid --------------------
def _ts_lambda(theta_grid):
    _th = torch.tensor(theta_grid, dtype=torch.float32)
    _x  = x_obs[0:1]
    with torch.no_grad():
        lam = s1_model.test_statistic.evaluate(_th, _x, mode='confidence_sets')  # (1, n_params)
    return np.asarray(lam).ravel()

def _cd_surface(j, i):
    """CD surface F̂(λ(θ,x)|θ) over (θ_j, θ_i), third dim held fixed at _ref."""
    _gj = np.linspace(*sorted(xlim(j)), _N2D)
    _gi = np.linspace(*sorted(ylim(i)), _N2D)
    GJ, GI = np.meshgrid(_gj, _gi)
    theta = np.tile(_ref, (GJ.size, 1))          # non-plotted dims fixed at _ref
    theta[:, j] = GJ.ravel()
    theta[:, i] = GI.ravel()
    lam  = _ts_lambda(theta)
    X    = np.column_stack([lam, theta])
    pval = _calib.predict_proba(X)[:, 1].reshape(GJ.shape)
    return _gj, _gi, pval

pcm = None   # keep a handle for the colorbar

for i in range(D):
    for j in range(D):
        ax = axes[i, j]

        # DIAGONAL: 1D OAT confidence distribution (p-value curve)
        if i == j:
            _pv = s1_res['oat_pvals'][0, j]
            _gv = s1_res['oat_grid'][j]
            ax.plot(_gv, _pv, color="green", lw=1.5)
            ax.fill_between(_gv, _pv, _alpha, where=(_pv >= _alpha),
                            color="green", alpha=0.18)
            ax.axhline(_alpha, color=COLOR_THRESHOLD, ls=LS_THRESHOLD, lw=LW_REF*0.8)
            ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(-0.02, 1.08)

        # UPPER-RIGHT: 2D CD surface, third dim fixed at _ref + α contour
        if j > i:
            _gj, _gi, _pval = _cd_surface(j, i)

            pcm = ax.pcolormesh(_gj, _gi, _pval, cmap=_CDCMAP, norm=_cdnorm,
                                shading='gouraud', alpha=1.0, rasterized=True)
            ax.contour(_gj, _gi, _pval, levels=[_alpha],
                       colors='black', linewidths=1.0, linestyles=':')   # black dotted
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

            # zoom inset centered on the truth (handles bimodal regions)
            _xr, _yr = sorted(xlim(j)), sorted(ylim(i))
            _cx, _cy = float(true_theta[j]), float(true_theta[i])
            _hx = _FRAC * abs(_xr[1] - _xr[0]); _hy = _FRAC * abs(_yr[1] - _yr[0])
            bx0, bx1 = max(_cx-_hx, _xr[0]), min(_cx+_hx, _xr[1])
            by0, by1 = max(_cy-_hy, _yr[0]), min(_cy+_hy, _yr[1])

            axins = ax.inset_axes([0.46, 0.52, 0.50, 0.44])
            _zj = np.linspace(bx0, bx1, _N2D)
            _zi = np.linspace(by0, by1, _N2D)
            ZJ, ZI = np.meshgrid(_zj, _zi)
            thz = np.tile(_ref, (ZJ.size, 1))
            thz[:, j] = ZJ.ravel(); thz[:, i] = ZI.ravel()
            _pz = _calib.predict_proba(
                np.column_stack([_ts_lambda(thz), thz]))[:, 1].reshape(ZJ.shape)
            axins.pcolormesh(_zj, _zi, _pz, cmap=_CDCMAP, norm=_cdnorm,
                             shading='gouraud', rasterized=True)
            axins.contour(_zj, _zi, _pz, levels=[_alpha],
                          colors='black', linewidths=0.9, linestyles=':')  # black dotted
            axins.scatter(true_theta[j], true_theta[i],
                          marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                          edgecolors='black', linewidths=MARKER_EW, zorder=10)
            axins.set_xlim((bx1, bx0) if FLIP[j] else (bx0, bx1))
            axins.set_ylim((by1, by0) if FLIP[i] else (by0, by1))
            axins.set_xticks([]); axins.set_yticks([])
            for _s in axins.spines.values():
                _s.set_edgecolor('black'); _s.set_linewidth(0.8)
            axins.patch.set_alpha(1.0)
            ax.indicate_inset([bx0, by0, bx1-bx0, by1-by0], inset_ax=axins,
                              edgecolor='black', linewidth=0.8, alpha=0.9)

        # LOWER-LEFT: 2D OAT confidence region (alpha-shape)
        if j < i:
            _dx, _dy = j, i
            def _bg_kde(ax):
                sns.kdeplot(x=_y_bg[:, _dx], y=_y_bg[:, _dy], ax=ax,
                            fill=True, color=COLOR_TRAIN_BG,
                            thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)
            _bg_kde(ax)
            _cd_pts = s1_res['oat_2d'][(j, i)]
            _plot_region(ax, _cd_pts[:, [j, i]], color="green")
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                       color=COLOR_TRUTH, edgecolors='black',
                       linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

# ---- labels & edge-only tick numbering -----------------------------------
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']
LABEL_FS = 12

for i in range(D):
    for j in range(D):
        ax = axes[i, j]
        ax.tick_params(which='both', length=3.5)
        on_bottom = (i == D - 1)
        on_left   = (j == 0)
        ax.tick_params(labelbottom=on_bottom, labelleft=on_left)
        ax.set_xlabel(PARAM_LABELS[j] if on_bottom else '', fontsize=LABEL_FS)
        ax.set_ylabel(PARAM_LABELS[i] if on_left   else '', fontsize=LABEL_FS)
        if i == j:
            ax.tick_params(labelleft=False)

fig.align_labels()
fig.subplots_adjust(hspace=0.06, wspace=0.06)

# ---- colorbar for the CD surfaces, with the α threshold marked --------------
if pcm is not None:
    cb = fig.colorbar(pcm, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label(r'$p$-value  $\hat{F}(\lambda\mid\theta)$', fontsize=LABEL_FS)
    cb.ax.axhline(_alpha, color='black', lw=1.0, ls=':')

savefig('fig2_cd_corner_s1.pdf')
plt.show()

# %%
D = PARAM_DIM
fig, axes = plt.subplots(D, D, figsize=FIG_SIZE_PAIRPLOT)

FLIP = [True, True, False] + [False]*max(0, D-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])
ylim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

_alpha  = 1.0 - CONFIDENCE_LEVEL
_calib  = s1_model.calibration_model[f'{CONFIDENCE_LEVEL:.2f}']
_ref    = np.asarray(s1_res['focal_point']).ravel().astype(np.float32)  # fixed θ for the slice
_N2D    = 70
_FRAC   = 0.12

# diagonal height truncation: 0.1 + global max p-value across the 1D curves
_diag_top = 0.025 + max(s1_res['oat_pvals'][0, d].max() for d in range(D))

# ---- log-posterior λ(θ, x_obs) at each row of theta_grid --------------------
def _ts_lambda(theta_grid):
    _th = torch.tensor(theta_grid, dtype=torch.float32)
    _x  = x_obs[0:1]
    with torch.no_grad():
        lam = s1_model.test_statistic.evaluate(_th, _x, mode='confidence_sets')  # (1, n_params)
    return np.asarray(lam).ravel()

def _cd_surface(j, i):
    """CD surface F̂(λ(θ,x)|θ) over (θ_j, θ_i), third dim held fixed at _ref."""
    _gj = np.linspace(*sorted(xlim(j)), _N2D)
    _gi = np.linspace(*sorted(ylim(i)), _N2D)
    GJ, GI = np.meshgrid(_gj, _gi)
    theta = np.tile(_ref, (GJ.size, 1))
    theta[:, j] = GJ.ravel()
    theta[:, i] = GI.ravel()
    lam  = _ts_lambda(theta)
    X    = np.column_stack([lam, theta])
    pval = _calib.predict_proba(X)[:, 1].reshape(GJ.shape)
    return _gj, _gi, pval

# ---- pre-pass: compute all upper-right surfaces, get global vmin/vmax --------
_surf = {}
for i in range(D):
    for j in range(D):
        if j > i:
            _surf[(i, j)] = _cd_surface(j, i)
_vmin = min(s[2].min() for s in _surf.values())
_vmax = max(s[2].max() for s in _surf.values())

pcm = None
for i in range(D):
    for j in range(D):
        ax = axes[i, j]

        # DIAGONAL: 1D OAT confidence distribution (p-value curve)
        if i == j:
            _pv = s1_res['oat_pvals'][0, j]
            _gv = s1_res['oat_grid'][j]
            ax.plot(_gv, _pv, color="green", lw=1.5)
            ax.fill_between(_gv, _pv, _alpha, where=(_pv >= _alpha),
                            color="green", alpha=0.18)
            ax.axhline(_alpha, color=COLOR_THRESHOLD, ls=LS_THRESHOLD, lw=LW_REF*0.8)
            ax.axvline(true_theta[j], color=COLOR_TRUTH, ls='-', lw=LW_REF)
            ax.set_xlim(*xlim(j))
            ax.set_ylim(-0.02, _diag_top)

        # UPPER-RIGHT: 2D CD surface (plasma stretched to global p-value range)
        if j > i:
            _gj, _gi, _pval = _surf[(i, j)]

            pcm = ax.pcolormesh(_gj, _gi, _pval, cmap='plasma',
                                vmin=_vmin, vmax=_vmax, shading='gouraud',
                                alpha=1.0, rasterized=True)
            ax.contour(_gj, _gi, _pval, levels=[_alpha],
                       colors='black', linewidths=1.0, linestyles=':')   # black dotted
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                       edgecolors='black', linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

            # zoom inset centered on the truth
            _xr, _yr = sorted(xlim(j)), sorted(ylim(i))
            _cx, _cy = float(true_theta[j]), float(true_theta[i])
            _hx = _FRAC * abs(_xr[1] - _xr[0]); _hy = _FRAC * abs(_yr[1] - _yr[0])
            bx0, bx1 = max(_cx-_hx, _xr[0]), min(_cx+_hx, _xr[1])
            by0, by1 = max(_cy-_hy, _yr[0]), min(_cy+_hy, _yr[1])

            axins = ax.inset_axes([0.46, 0.52, 0.50, 0.44])
            _zj = np.linspace(bx0, bx1, _N2D)
            _zi = np.linspace(by0, by1, _N2D)
            ZJ, ZI = np.meshgrid(_zj, _zi)
            thz = np.tile(_ref, (ZJ.size, 1))
            thz[:, j] = ZJ.ravel(); thz[:, i] = ZI.ravel()
            _pz = _calib.predict_proba(
                np.column_stack([_ts_lambda(thz), thz]))[:, 1].reshape(ZJ.shape)
            axins.pcolormesh(_zj, _zi, _pz, cmap='plasma',
                             vmin=_vmin, vmax=_vmax, shading='gouraud', rasterized=True)
            axins.contour(_zj, _zi, _pz, levels=[_alpha],
                          colors='black', linewidths=0.9, linestyles=':')  # black dotted
            axins.scatter(true_theta[j], true_theta[i],
                          marker=MARKER_TRUTH, s=MARKER_SIZE_SM, color=COLOR_TRUTH,
                          edgecolors='black', linewidths=MARKER_EW, zorder=10)
            axins.set_xlim((bx1, bx0) if FLIP[j] else (bx0, bx1))
            axins.set_ylim((by1, by0) if FLIP[i] else (by0, by1))
            axins.set_xticks([]); axins.set_yticks([])
            for _s in axins.spines.values():
                _s.set_edgecolor('black'); _s.set_linewidth(0.8)
            axins.patch.set_alpha(1.0)
            ax.indicate_inset([bx0, by0, bx1-bx0, by1-by0], inset_ax=axins,
                              edgecolor='black', linewidth=0.8, alpha=0.9)

        # LOWER-LEFT: 2D OAT confidence region (alpha-shape)
        if j < i:
            _dx, _dy = j, i
            def _bg_kde(ax):
                sns.kdeplot(x=_y_bg[:, _dx], y=_y_bg[:, _dy], ax=ax,
                            fill=True, color=COLOR_TRAIN_BG,
                            thresh=KDE_THRESH, levels=15, alpha=ALPHA_BG)
            _bg_kde(ax)
            _cd_pts = s1_res['oat_2d'][(j, i)]
            _plot_region(ax, _cd_pts[:, [j, i]], color="green")
            ax.scatter(true_theta[j], true_theta[i],
                       marker=MARKER_TRUTH, s=MARKER_SIZE_SM,
                       color=COLOR_TRUTH, edgecolors='black',
                       linewidths=MARKER_EW, zorder=10)
            ax.set_xlim(*xlim(j));  ax.set_ylim(*ylim(i))

# ---- labels & edge-only tick numbering -----------------------------------
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']
LABEL_FS = 12

for i in range(D):
    for j in range(D):
        ax = axes[i, j]
        ax.tick_params(which='both', length=3.5)
        on_bottom = (i == D - 1)
        on_left   = (j == 0)
        ax.tick_params(labelbottom=on_bottom, labelleft=on_left)
        ax.set_xlabel(PARAM_LABELS[j] if on_bottom else '', fontsize=LABEL_FS)
        ax.set_ylabel(PARAM_LABELS[i] if on_left   else '', fontsize=LABEL_FS)
        if i == j:
            ax.tick_params(labelleft=False)

fig.align_labels()
fig.subplots_adjust(hspace=0.06, wspace=0.06)

# ---- colorbar for the CD surfaces -------------------------------------------
if pcm is not None:
    cb = fig.colorbar(pcm, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label(r'$p$-value', fontsize=LABEL_FS)
    # cb.set_label(r'$p$-value  $\hat{F}(\lambda\mid\theta)$', fontsize=LABEL_FS)
    cb.ax.axhline(_alpha, color='black', lw=1.0, ls=':')   # α threshold

savefig('fig2_cd_corner_s1.pdf')
plt.show()

# %% [markdown]
# ### Figure 3 - Coverage Diagnostics Plot

# %%
COLOR_S1 = "green"
COLOR_HPD = "blue"

# %%
N_TOMO_BINS = 6
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']

FLIP = [True, True, False] + [False]*max(0, PARAM_DIM-3)

def _fmt(v):
    return f'{v:.0f}' if abs(v) >= 100 else f'{v:.2f}'

fig, axes = plt.subplots(1, PARAM_DIM, figsize=(3.7*PARAM_DIM, 4.2), sharey=True)
if PARAM_DIM == 1:
    axes = np.array([axes])

_off  = 0.20
_bw   = 0.34

for d in range(PARAM_DIM):
    ax = axes[d]
    lo, hi = PARAM_LO[d], PARAM_HI[d]
    edges  = np.linspace(lo, hi, N_TOMO_BINS + 1)

    h_pos, h_dat, c_pos, c_dat, ticklabels = [], [], [], [], []
    truth_bin = None
    for b in range(N_TOMO_BINS):
        _lo, _hi = edges[b], edges[b+1]
        _mh = (s1_hpd_diag_params[:, d] >= _lo) & (s1_hpd_diag_params[:, d] < _hi)
        _mc = (s1_diag_params[:, d]     >= _lo) & (s1_diag_params[:, d]     < _hi)
        if _mh.sum() >= 3:
            h_pos.append(b - _off);  h_dat.append(s1_hpd_indic_r[_mh])
        if _mc.sum() >= 3:
            c_pos.append(b + _off);  c_dat.append(s1_mean_cov[_mc])
        ticklabels.append(f'[{_fmt(_lo)},\n{_fmt(_hi)}]')
        if _lo <= true_theta[d] < _hi:
            truth_bin = b

    if truth_bin is not None:                       # subtle highlight of truth's bin
        ax.axvspan(truth_bin - 0.5, truth_bin + 0.5,
                   color=COLOR_TRUTH, alpha=0.07, zorder=0)

    # light dotted fences between bin pairings
    for _b in range(N_TOMO_BINS - 1):
        ax.axvline(_b + 0.5, color='0.7', ls=':', lw=0.8, zorder=1)

    if h_dat:
        ax.boxplot(h_dat, positions=h_pos, widths=_bw,
                   patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor=COLOR_HPD, alpha=0.65),
                   medianprops=dict(color='white', lw=1.6),
                   whiskerprops=dict(color=COLOR_HPD, lw=1.0),
                   capprops=dict(color=COLOR_HPD, lw=1.0),
                   flierprops=dict(marker='.', ms=3, color=COLOR_HPD, alpha=0.5))
    if c_dat:
        ax.boxplot(c_dat, positions=c_pos, widths=_bw,
                   patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor=COLOR_S1, alpha=0.65),
                   medianprops=dict(color='white', lw=1.6),
                   whiskerprops=dict(color=COLOR_S1, lw=1.0),
                   capprops=dict(color=COLOR_S1, lw=1.0),
                   flierprops=dict(marker='.', ms=3, color=COLOR_S1, alpha=0.5))

    ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF)
    ax.set_xticks(range(N_TOMO_BINS))
    ax.set_xticklabels(ticklabels, fontsize=FONT_SIZE_TICK - 2)
    ax.set_ylim(-0.04, 1.12)
    # FLIP-aware x orientation: high→low for flipped params, matching other plots
    if FLIP[d]:
        ax.set_xlim(N_TOMO_BINS - 0.5, -0.5)
    else:
        ax.set_xlim(-0.5, N_TOMO_BINS - 0.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel(PARAM_LABELS[d], fontsize=FONT_SIZE_LABEL)
    if d == 0:
        ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)

axes[-1].legend(handles=[
    Patch(facecolor=COLOR_HPD, alpha=0.65, label='HPD'),
    Patch(facecolor=COLOR_S1,  alpha=0.65, label='CD'),
    Line2D([0],[0], color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF,
           label=f'Nominal ({CONFIDENCE_LEVEL:.0%})'),
], fontsize=FONT_SIZE_LEGEND, loc='lower right', framealpha=0.85)

plt.tight_layout()
savefig('fig3_coverage_boxplots_s1.pdf')
plt.show()

# %%
N_TOMO_BINS = 6
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']

FLIP = [True, True, False] + [False]*max(0, PARAM_DIM-3)

def _fmt(v):
    return f'{v:.0f}' if abs(v) >= 100 else f'{v:.2f}'

fig, axes = plt.subplots(1, PARAM_DIM, figsize=(3.7*PARAM_DIM, 4.2), sharey=True)
if PARAM_DIM == 1:
    axes = np.array([axes])

_off  = 0.20
_bw   = 0.34

for d in range(PARAM_DIM):
    ax = axes[d]
    lo, hi = PARAM_LO[d], PARAM_HI[d]
    edges  = np.linspace(lo, hi, N_TOMO_BINS + 1)

    h_pos, h_dat, c_pos, c_dat, ticklabels = [], [], [], [], []
    truth_bin = None
    for b in range(N_TOMO_BINS):
        _lo, _hi = edges[b], edges[b+1]
        _mh = (s1_hpd_diag_params[:, d] >= _lo) & (s1_hpd_diag_params[:, d] < _hi)
        _mc = (s1_diag_params[:, d]     >= _lo) & (s1_diag_params[:, d]     < _hi)
        if _mh.sum() >= 3:
            h_pos.append(b - _off);  h_dat.append(s1_hpd_indic_r[_mh])
        if _mc.sum() >= 3:
            c_pos.append(b + _off);  c_dat.append(s1_mean_cov[_mc])
        ticklabels.append(f'[{_fmt(_lo)},\n{_fmt(_hi)}]')
        if _lo <= true_theta[d] < _hi:
            truth_bin = b

    # alternating white / light-gray bands, one per bin slot (pairing cue)
    for b in range(N_TOMO_BINS):
        if b % 2 == 1:
            ax.axvspan(b - 0.5, b + 0.5, color='0.9', alpha=0.5, zorder=0)

    # light dotted fences between bin pairings
    for _b in range(N_TOMO_BINS - 1):
        ax.axvline(_b + 0.5, color='0.7', ls=':', lw=0.8, zorder=1)

    # red solid bar at center of the bin the truth falls in
    if truth_bin is not None:
        ax.axvline(truth_bin, color='red', ls='-', lw=1.8, zorder=6)

    if h_dat:
        ax.boxplot(h_dat, positions=h_pos, widths=_bw,
                   patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor=COLOR_HPD, alpha=0.65),
                   medianprops=dict(color='white', lw=1.6),
                   whiskerprops=dict(color=COLOR_HPD, lw=1.0),
                   capprops=dict(color=COLOR_HPD, lw=1.0),
                   flierprops=dict(marker='.', ms=3, color=COLOR_HPD, alpha=0.5))
    if c_dat:
        ax.boxplot(c_dat, positions=c_pos, widths=_bw,
                   patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor=COLOR_S1, alpha=0.65),
                   medianprops=dict(color='white', lw=1.6),
                   whiskerprops=dict(color=COLOR_S1, lw=1.0),
                   capprops=dict(color=COLOR_S1, lw=1.0),
                   flierprops=dict(marker='.', ms=3, color=COLOR_S1, alpha=0.5))

    ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF)
    ax.set_xticks(range(N_TOMO_BINS))
    ax.set_xticklabels(ticklabels, fontsize=FONT_SIZE_TICK - 2)
    ax.set_ylim(-0.04, 1.12)
    # FLIP-aware x orientation: high→low for flipped params, matching other plots
    if FLIP[d]:
        ax.set_xlim(N_TOMO_BINS - 0.5, -0.5)
    else:
        ax.set_xlim(-0.5, N_TOMO_BINS - 0.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel(PARAM_LABELS[d], fontsize=FONT_SIZE_LABEL)
    if d == 0:
        ax.set_ylabel('Coverage', fontsize=FONT_SIZE_LABEL)

axes[-1].legend(handles=[
    Patch(facecolor=COLOR_HPD, alpha=0.65, label='HPD'),
    Patch(facecolor=COLOR_S1,  alpha=0.65, label='CD'),
    Line2D([0],[0], color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF,
           label=f'Nominal ({CONFIDENCE_LEVEL:.0%})'),
    Line2D([0],[0], color='red', ls='-', lw=1.8, label='Target Star (Truth)'),
], fontsize=FONT_SIZE_LEGEND, loc='lower right', framealpha=0.85)

plt.tight_layout()
savefig('fig3_coverage_boxplots_s1.pdf')
plt.show()

# %% [markdown]
# ### Figure 4 - Example Data Product Plot

# %%
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']

FLIP = [True, True, False] + [False]*max(0, PARAM_DIM-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

_y_hpd, _y_ci = 1.0, 0.0           # HPD stacked above, CI below
_bar_h = 0.55
_fp = np.asarray(s1_res['focal_point']).ravel()

fig, axes = plt.subplots(1, PARAM_DIM, figsize=(3.3*PARAM_DIM, 1.9), sharey=True)
if PARAM_DIM == 1:
    axes = np.array([axes])

for d in range(PARAM_DIM):
    ax = axes[d]

    # CI (LF2I OAT) interval + focal-point estimate
    _clo, _chi = s1_res['oat_ivs'][0][d]
    ax.barh(_y_ci, _chi - _clo, left=_clo, height=_bar_h,
            color=COLOR_S1, alpha=0.55, edgecolor=COLOR_S1, lw=1.2, zorder=3)
    ax.scatter(_fp[d], _y_ci, marker='|', s=420, color='black', lw=1.8, zorder=5)

    # HPD interval + posterior-median estimate
    _hlo, _hhi = s1_res['hpd_pts'][:, d].min(), s1_res['hpd_pts'][:, d].max()
    _hmed = np.median(s1_res['hpd_pts'][:, d])
    ax.barh(_y_hpd, _hhi - _hlo, left=_hlo, height=_bar_h,
            color=COLOR_HPD, alpha=0.55, edgecolor=COLOR_HPD, lw=1.2, zorder=3)
    ax.scatter(_hmed, _y_hpd, marker='|', s=420, color='black', lw=1.8, zorder=5)

    # truth
    ax.axvline(true_theta[d], color='red', lw=1.8, zorder=6)

    # full parameter range (matches corner/coverage plots, FLIP-aware)
    ax.set_xlim(*xlim(d))

    ax.set_ylim(-0.55, 1.55)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.tick_params(labelsize=FONT_SIZE_TICK - 1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel(PARAM_LABELS[d], fontsize=FONT_SIZE_LABEL)
    if d == 0:
        ax.set_yticks([_y_ci, _y_hpd])
        ax.set_yticklabels(['CI', 'HPD'], fontsize=FONT_SIZE_TICK)
    else:
        ax.set_yticks([_y_ci, _y_hpd]); ax.set_yticklabels([])

axes[-1].legend(handles=[
    Patch(facecolor=COLOR_HPD, alpha=0.55, label='HPD'),
    Patch(facecolor=COLOR_S1,  alpha=0.55, label='Conf. Int.'),
    Line2D([0],[0], color='black', marker='|', ls='none', ms=10, label='Point estimate'),
    Line2D([0],[0], color='red', lw=1.8, label='Truth'),
], fontsize=FONT_SIZE_LEGEND - 1, loc='center left',
   bbox_to_anchor=(1.01, 0.5), framealpha=0.85)

plt.tight_layout()
savefig('fig4_intervals_s1.pdf')
plt.show()

# %%
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']

FLIP = [True, True, False] + [False]*max(0, PARAM_DIM-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

N_STARS = 5

# ---- select N_STARS spread across parameter space (greedy farthest-point) ----
_theta_pool = s1_theta_diag_10.numpy() if hasattr(s1_theta_diag_10, 'numpy') \
              else np.asarray(s1_theta_diag_10)
_x_pool     = s1_x_diag_10.numpy() if hasattr(s1_x_diag_10, 'numpy') \
              else np.asarray(s1_x_diag_10)

# normalize per-dim so the spread isn't dominated by T_eff's large scale
_lo = _theta_pool.min(0); _rng = _theta_pool.max(0) - _lo; _rng[_rng == 0] = 1.0
_norm = (_theta_pool - _lo) / _rng

_sel = [int(np.argmax(np.linalg.norm(_norm - _norm.mean(0), axis=1)))]  # start: most extreme
for _ in range(N_STARS - 1):
    _d2 = np.min([np.sum((_norm - _norm[s])**2, axis=1) for s in _sel], axis=0)
    _sel.append(int(np.argmax(_d2)))
_sel = np.array(_sel)

# ---- Gaia ID hook: wire this to your real per-diagnostic-star ID array --------
# If you have e.g. s1_inf['gaia_ids_diag_10'], use that. Otherwise fall back.
def _gaia_id_for(idx):
    _ids = globals().get('s1_diag_gaia_ids', None)   # <-- set this to your ID array
    if _ids is not None:
        return f'Gaia {int(_ids[idx])}'
    return f'star #{idx}'                             # fallback label

# ---- compute intervals per selected star -------------------------------------
_star_res = []
for _idx in _sel:
    _x_star = torch.tensor(_x_pool[_idx:_idx+1], dtype=torch.float32) \
              if not torch.is_tensor(s1_x_diag_10) else s1_x_diag_10[_idx:_idx+1]
    _res = compute_regions(s1_model, s1_posterior, _x_star, eval_grid, CONFIDENCE_LEVEL)
    _star_res.append({
        'idx':    int(_idx),
        'truth':  _theta_pool[_idx],
        'oat':    _res['oat_ivs'],
        'fp':     np.asarray(_res['focal_point']).ravel(),
        'hpd':    _res['hpd_pts'],
        'label':  _gaia_id_for(int(_idx)),
    })

# ---- layout: each star occupies a 2-row slot (HPD above, CI below) ----------
_bar_h    = 0.30
_pair_off = 0.22                      # HPD/CI separation within a star slot
_slot_h   = 1.0                       # vertical space per star
# y-centers per star, top star first
_centers  = np.arange(N_STARS)[::-1] * _slot_h
_fmt_y    = lambda c, which: c + (_pair_off if which == 'hpd' else -_pair_off)

fig, axes = plt.subplots(1, PARAM_DIM,
                         figsize=(3.5*PARAM_DIM, 1.1*N_STARS + 0.6),
                         sharey=True)
if PARAM_DIM == 1:
    axes = np.array([axes])

for d in range(PARAM_DIM):
    ax = axes[d]

    # alternating gray bands + dotted separators between star slots
    for k, c in enumerate(_centers):
        if k % 2 == 1:
            ax.axhspan(c - _slot_h/2, c + _slot_h/2, color='0.90', zorder=0)
        if k < N_STARS - 1:
            ax.axhline(c - _slot_h/2, color='0.7', ls=':', lw=0.8, zorder=1)

    for st in _star_res:
        k = list(_sel).index(st['idx'])
        c = _centers[k]
        y_hpd, y_ci = _fmt_y(c, 'hpd'), _fmt_y(c, 'ci')

        # CI bar + focal point
        _clo, _chi = st['oat'][0][d]
        ax.barh(y_ci, _chi - _clo, left=_clo, height=_bar_h,
                color=COLOR_S1, alpha=0.55, edgecolor=COLOR_S1, lw=1.0, zorder=3)
        ax.scatter(st['fp'][d], y_ci, marker='|', s=380, color='black', lw=3.0, zorder=5)

        # HPD bar + posterior median
        _hlo, _hhi = st['hpd'][:, d].min(), st['hpd'][:, d].max()
        _hmed = np.median(st['hpd'][:, d])
        ax.barh(y_hpd, _hhi - _hlo, left=_hlo, height=_bar_h,
                color=COLOR_HPD, alpha=0.55, edgecolor=COLOR_HPD, lw=1.0, zorder=3)
        ax.scatter(_hmed, y_hpd, marker='|', s=380, color='black', lw=3.0, zorder=5)

        # truth for this star
        ax.axvline(st['truth'][d], color='red', lw=1.6, zorder=6,
                   ymin=(c - _slot_h/2 + 0.55)/((N_STARS)*_slot_h),  # rough; see note
                   ymax=(c + _slot_h/2 + 0.55)/((N_STARS)*_slot_h))

    ax.set_xlim(*xlim(d))
    ax.set_ylim(-_slot_h/2 - 0.05, (N_STARS - 1)*_slot_h + _slot_h/2 + 0.05)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.tick_params(labelsize=FONT_SIZE_TICK - 1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel(PARAM_LABELS[d], fontsize=FONT_SIZE_LABEL)

    if d == 0:
        # one y-tick per star slot, labeled with Gaia ID
        ax.set_yticks(list(_centers))
        ax.set_yticklabels([st['label'] for st in
                            sorted(_star_res, key=lambda s: -list(_sel).index(s['idx']))],
                           fontsize=FONT_SIZE_TICK - 1)
    else:
        ax.set_yticks(list(_centers)); ax.set_yticklabels([])

axes[-1].legend(handles=[
    Patch(facecolor=COLOR_HPD, alpha=0.55, label='HPD'),
    Patch(facecolor=COLOR_S1,  alpha=0.55, label='Conf. Int.'),
    Line2D([0],[0], color='black', marker='|', ls='none', ms=10, mew=3.0, label='Point estimate'),
    Line2D([0],[0], color='red', lw=1.6, label='Truth'),
], fontsize=FONT_SIZE_LEGEND - 1, loc='center left',
   bbox_to_anchor=(1.01, 0.5), framealpha=0.85)

plt.tight_layout()
savefig('fig4_intervals_5stars_s1.pdf')
plt.show()

# %%
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']

FLIP = [True, True, False] + [False]*max(0, PARAM_DIM-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

N_STARS = 5

# ---- select N_STARS spread across parameter space (greedy farthest-point) ----
_theta_pool = s1_theta_diag_10.numpy() if hasattr(s1_theta_diag_10, 'numpy') \
              else np.asarray(s1_theta_diag_10)
_x_pool     = s1_x_diag_10.numpy() if hasattr(s1_x_diag_10, 'numpy') \
              else np.asarray(s1_x_diag_10)

_lo = _theta_pool.min(0); _rng = _theta_pool.max(0) - _lo; _rng[_rng == 0] = 1.0
_norm = (_theta_pool - _lo) / _rng

_sel = [int(np.argmax(np.linalg.norm(_norm - _norm.mean(0), axis=1)))]  # most extreme
for _ in range(N_STARS - 1):
    _d2 = np.min([np.sum((_norm - _norm[s])**2, axis=1) for s in _sel], axis=0)
    _sel.append(int(np.argmax(_d2)))
_sel = np.array(_sel)

# ---- compute intervals per selected star -------------------------------------
_star_res = []
for _k, _idx in enumerate(_sel):
    _x_star = s1_x_diag_10[_idx:_idx+1] if torch.is_tensor(s1_x_diag_10) \
              else torch.tensor(_x_pool[_idx:_idx+1], dtype=torch.float32)
    _res = compute_regions(s1_model, s1_posterior, _x_star, eval_grid, CONFIDENCE_LEVEL)
    _star_res.append({
        'idx':   int(_idx),
        'truth': _theta_pool[_idx],
        'oat':   _res['oat_ivs'],
        'fp':    np.asarray(_res['focal_point']).ravel(),
        'hpd':   _res['hpd_pts'],
        'label': f'Star {_k + 1}',          # Star 1 = first selected = top slot
    })

# ---- layout: each star occupies a vertical slot (HPD above, CI below) --------
_bar_h    = 0.30
_pair_off = 0.22                      # HPD/CI separation within a star slot
_slot_h   = 1.0                       # vertical space per star
_centers  = np.arange(N_STARS)[::-1] * _slot_h     # star 0 (index 0) on top
_fmt_y    = lambda c, which: c + (_pair_off if which == 'hpd' else -_pair_off)

fig, axes = plt.subplots(1, PARAM_DIM,
                         figsize=(3.5*PARAM_DIM, 1.1*N_STARS + 0.6),
                         sharey=True)
if PARAM_DIM == 1:
    axes = np.array([axes])

for d in range(PARAM_DIM):
    ax = axes[d]

    # alternating gray bands + dotted separators between star slots
    for k, c in enumerate(_centers):
        if k % 2 == 1:
            ax.axhspan(c - _slot_h/2, c + _slot_h/2, color='0.90', zorder=0)
        if k < N_STARS - 1:
            ax.axhline(c - _slot_h/2, color='0.7', ls=':', lw=0.8, zorder=1)

    for k, st in enumerate(_star_res):
        c = _centers[k]
        y_hpd, y_ci = _fmt_y(c, 'hpd'), _fmt_y(c, 'ci')

        # CI bar + focal point
        _clo, _chi = st['oat'][0][d]
        ax.barh(y_ci, _chi - _clo, left=_clo, height=_bar_h,
                color=COLOR_S1, alpha=0.55, edgecolor=COLOR_S1, lw=1.0, zorder=3)
        ax.scatter(st['fp'][d], y_ci, marker='|', s=380, color='black', lw=3.0, zorder=5)

        # HPD bar + posterior median
        _hlo, _hhi = st['hpd'][:, d].min(), st['hpd'][:, d].max()
        _hmed = np.median(st['hpd'][:, d])
        ax.barh(y_hpd, _hhi - _hlo, left=_hlo, height=_bar_h,
                color=COLOR_HPD, alpha=0.55, edgecolor=COLOR_HPD, lw=1.0, zorder=3)
        ax.scatter(_hmed, y_hpd, marker='|', s=380, color='black', lw=3.0, zorder=5)

        # per-star truth: short vertical segment scoped to this slot (data coords)
        ax.plot([st['truth'][d], st['truth'][d]],
                [c - _slot_h/2 + 0.08, c + _slot_h/2 - 0.08],
                color='red', lw=1.6, zorder=6)

    ax.set_xlim(*xlim(d))
    ax.set_ylim(-_slot_h/2 - 0.05, (N_STARS - 1)*_slot_h + _slot_h/2 + 0.05)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.tick_params(labelsize=FONT_SIZE_TICK - 1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel(PARAM_LABELS[d], fontsize=FONT_SIZE_LABEL)

    if d == 0:
        ax.set_yticks(list(_centers))
        ax.set_yticklabels([st['label'] for st in _star_res],
                           fontsize=FONT_SIZE_TICK)
    else:
        ax.set_yticks(list(_centers)); ax.set_yticklabels([])

axes[-1].legend(handles=[
    Patch(facecolor=COLOR_HPD, alpha=0.55, label='HPD'),
    Patch(facecolor=COLOR_S1,  alpha=0.55, label='Conf. Int.'),
    Line2D([0],[0], color='black', marker='|', ls='none', ms=10, mew=3.0, label='Point estimate'),
    Line2D([0],[0], color='red', lw=1.6, label='Truth'),
], fontsize=FONT_SIZE_LEGEND - 1, loc='center left',
   bbox_to_anchor=(1.01, 0.5), framealpha=0.85)

plt.tight_layout()
savefig('fig4_intervals_5stars_s1.pdf')
plt.show()

# %%
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']

FLIP = [True, True, False] + [False]*max(0, PARAM_DIM-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

N_STARS = 5

# ---- select N_STARS spread across parameter space (greedy farthest-point) ----
_theta_pool = s1_theta_diag_10.numpy() if hasattr(s1_theta_diag_10, 'numpy') \
              else np.asarray(s1_theta_diag_10)
_x_pool     = s1_x_diag_10.numpy() if hasattr(s1_x_diag_10, 'numpy') \
              else np.asarray(s1_x_diag_10)

_lo = _theta_pool.min(0); _rng = _theta_pool.max(0) - _lo; _rng[_rng == 0] = 1.0
_norm = (_theta_pool - _lo) / _rng

_sel = [int(np.argmax(np.linalg.norm(_norm - _norm.mean(0), axis=1)))]
for _ in range(N_STARS - 1):
    _d2 = np.min([np.sum((_norm - _norm[s])**2, axis=1) for s in _sel], axis=0)
    _sel.append(int(np.argmax(_d2)))
_sel = np.array(_sel)

# ---- compute intervals per selected star -------------------------------------
_star_res = []
for _k, _idx in enumerate(_sel):
    _x_star = s1_x_diag_10[_idx:_idx+1] if torch.is_tensor(s1_x_diag_10) \
              else torch.tensor(_x_pool[_idx:_idx+1], dtype=torch.float32)
    _res = compute_regions(s1_model, s1_posterior, _x_star, eval_grid, CONFIDENCE_LEVEL)
    _star_res.append({
        'idx':   int(_idx),
        'truth': _theta_pool[_idx],
        'oat':   _res['oat_ivs'],
        'fp':    np.asarray(_res['focal_point']).ravel(),
        'hpd':   _res['hpd_pts'],
        'label': f'Star {_k + 1}',
    })

# ---- layout -------------------------------------------------------------------
_bar_h    = 0.20                      # narrower bars
_pair_off = 0.15                      # tighter HPD/CI separation
_slot_h   = 1.0
_centers  = np.arange(N_STARS)[::-1] * _slot_h     # Star 1 (index 0) on top
_fmt_y    = lambda c, which: c + (_pair_off if which == 'hpd' else -_pair_off)

fig, axes = plt.subplots(1, PARAM_DIM,
                         figsize=(3.5*PARAM_DIM, 1.1*N_STARS + 0.6),
                         sharey=True)
if PARAM_DIM == 1:
    axes = np.array([axes])

# collect HPD/CI tick positions + labels for the leftmost panel
_bar_ticks, _bar_labels = [], []
for k, c in enumerate(_centers):
    _bar_ticks += [_fmt_y(c, 'hpd'), _fmt_y(c, 'ci')]
    _bar_labels += ['HPD', 'Conf. Int.']

for d in range(PARAM_DIM):
    ax = axes[d]

    for k, c in enumerate(_centers):
        if k % 2 == 1:
            ax.axhspan(c - _slot_h/2, c + _slot_h/2, color='0.90', zorder=0)
        if k < N_STARS - 1:
            ax.axhline(c - _slot_h/2, color='0.7', ls=':', lw=0.8, zorder=1)

    for k, st in enumerate(_star_res):
        c = _centers[k]
        y_hpd, y_ci = _fmt_y(c, 'hpd'), _fmt_y(c, 'ci')

        _clo, _chi = st['oat'][0][d]
        ax.barh(y_ci, _chi - _clo, left=_clo, height=_bar_h,
                color=COLOR_S1, alpha=0.55, edgecolor=COLOR_S1, lw=1.0, zorder=3)
        ax.scatter(st['fp'][d], y_ci, marker='|', s=380, color='black', lw=3.0, zorder=5)

        _hlo, _hhi = st['hpd'][:, d].min(), st['hpd'][:, d].max()
        _hmed = np.median(st['hpd'][:, d])
        ax.barh(y_hpd, _hhi - _hlo, left=_hlo, height=_bar_h,
                color=COLOR_HPD, alpha=0.55, edgecolor=COLOR_HPD, lw=1.0, zorder=3)
        ax.scatter(_hmed, y_hpd, marker='|', s=380, color='black', lw=3.0, zorder=5)

        ax.plot([st['truth'][d], st['truth'][d]],
                [c - _slot_h/2 + 0.08, c + _slot_h/2 - 0.08],
                color='red', lw=1.6, zorder=6)

    ax.set_xlim(*xlim(d))
    ax.set_ylim(-_slot_h/2 - 0.05, (N_STARS - 1)*_slot_h + _slot_h/2 + 0.05)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.tick_params(labelsize=FONT_SIZE_TICK - 1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel(PARAM_LABELS[d], fontsize=FONT_SIZE_LABEL)

    if d == 0:
        # primary y-axis: HPD / Conf. Int. label at each bar
        ax.set_yticks(_bar_ticks)
        ax.set_yticklabels(_bar_labels, fontsize=FONT_SIZE_TICK - 2)
        # secondary (outer) labels: Star N at each slot center
        for c, st in zip(_centers, _star_res):
            ax.text(-0.32, c, st['label'], transform=ax.get_yaxis_transform(),
                    ha='right', va='center', rotation=90,
                    fontsize=FONT_SIZE_TICK, fontweight='bold')
    else:
        ax.set_yticks(_bar_ticks); ax.set_yticklabels([])

axes[-1].legend(handles=[
    Patch(facecolor=COLOR_HPD, alpha=0.55, label='HPD'),
    Patch(facecolor=COLOR_S1,  alpha=0.55, label='Conf. Int.'),
    Line2D([0],[0], color='black', marker='|', ls='none', ms=10, mew=3.0, label='Point estimate'),
    Line2D([0],[0], color='red', lw=1.6, label='Truth'),
], fontsize=FONT_SIZE_LEGEND - 1, loc='center left',
   bbox_to_anchor=(1.01, 0.5), framealpha=0.85)

fig.subplots_adjust(left=0.16)        # room for the rotated Star N labels
plt.tight_layout(rect=[0.04, 0, 1, 1])
savefig('fig4_intervals_5stars_s1.pdf')
plt.show()

# %%
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']

FLIP = [True, True, False] + [False]*max(0, PARAM_DIM-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

N_STARS = 3

# ---- select N_STARS spread across parameter space (greedy farthest-point) ----
_theta_pool = s1_theta_diag_10.numpy() if hasattr(s1_theta_diag_10, 'numpy') \
              else np.asarray(s1_theta_diag_10)
_x_pool     = s1_x_diag_10.numpy() if hasattr(s1_x_diag_10, 'numpy') \
              else np.asarray(s1_x_diag_10)

_lo = _theta_pool.min(0); _rng = _theta_pool.max(0) - _lo; _rng[_rng == 0] = 1.0
_norm = (_theta_pool - _lo) / _rng

_sel = [int(np.argmax(np.linalg.norm(_norm - _norm.mean(0), axis=1)))]
for _ in range(N_STARS - 1):
    _d2 = np.min([np.sum((_norm - _norm[s])**2, axis=1) for s in _sel], axis=0)
    _sel.append(int(np.argmax(_d2)))
_sel = np.array(_sel)

# desired target for star 2: [log g, T_eff, [Fe/H]] — edit to taste
_star2_target = np.array([3.5, 5000.0, -0.5])

_sel = [int(np.argmax(np.linalg.norm(_norm - _norm.mean(0), axis=1)))]
_t2n = (_star2_target - _lo) / _rng
_sel.append(int(np.argmin(np.sum((_norm - _t2n)**2, axis=1))))   # star 2 = nearest to target
for _ in range(N_STARS - 2):
    _d2 = np.min([np.sum((_norm - _norm[s])**2, axis=1) for s in _sel], axis=0)
    _sel.append(int(np.argmax(_d2)))
_sel = np.array(_sel)

# ---- compute intervals per selected star -------------------------------------
_star_res = []
for _k, _idx in enumerate(_sel):
    _x_star = s1_x_diag_10[_idx:_idx+1] if torch.is_tensor(s1_x_diag_10) \
              else torch.tensor(_x_pool[_idx:_idx+1], dtype=torch.float32)
    _res = compute_regions(s1_model, s1_posterior, _x_star, eval_grid, CONFIDENCE_LEVEL)
    _star_res.append({
        'idx':   int(_idx),
        'truth': _theta_pool[_idx],
        'oat':   _res['oat_ivs'],
        'fp':    np.asarray(_res['focal_point']).ravel(),
        'hpd':   _res['hpd_pts'],
        'label': f'Star {_k + 1}',
    })

# ---- layout -------------------------------------------------------------------
_bar_h    = 0.20
_pair_off = 0.15
_slot_h   = 1.0
_centers  = np.arange(N_STARS)[::-1] * _slot_h     # Star 1 (index 0) on top
_fmt_y    = lambda c, which: c + (_pair_off if which == 'hpd' else -_pair_off)
_pe_half  = _bar_h * 0.5                            # point-estimate tick half-height = bar half-height

fig, axes = plt.subplots(1, PARAM_DIM,
                         figsize=(3.5*PARAM_DIM, 1.1*N_STARS + 0.6),
                         sharey=True)
if PARAM_DIM == 1:
    axes = np.array([axes])

_bar_ticks, _bar_labels = [], []
for k, c in enumerate(_centers):
    _bar_ticks += [_fmt_y(c, 'hpd'), _fmt_y(c, 'ci')]
    _bar_labels += ['HPD', 'Conf. Int.']

for d in range(PARAM_DIM):
    ax = axes[d]

    for k, c in enumerate(_centers):
        if k % 2 == 1:
            ax.axhspan(c - _slot_h/2, c + _slot_h/2, color='0.90', zorder=0)
        if k < N_STARS - 1:
            ax.axhline(c - _slot_h/2, color='0.7', ls=':', lw=0.8, zorder=1)

    for k, st in enumerate(_star_res):
        c = _centers[k]
        y_hpd, y_ci = _fmt_y(c, 'hpd'), _fmt_y(c, 'ci')

        # CI bar + focal-point tick (contained within bar height)
        _clo, _chi = st['oat'][0][d]
        ax.barh(y_ci, _chi - _clo, left=_clo, height=_bar_h,
                color=COLOR_S1, alpha=0.55, edgecolor=COLOR_S1, lw=1.0, zorder=3)
        ax.plot([st['fp'][d], st['fp'][d]], [y_ci - _pe_half, y_ci + _pe_half],
                color='black', lw=2.5, zorder=5)

        # HPD bar + posterior-median tick (contained within bar height)
        _hlo, _hhi = st['hpd'][:, d].min(), st['hpd'][:, d].max()
        _hmed = np.median(st['hpd'][:, d])
        ax.barh(y_hpd, _hhi - _hlo, left=_hlo, height=_bar_h,
                color=COLOR_HPD, alpha=0.55, edgecolor=COLOR_HPD, lw=1.0, zorder=3)
        ax.plot([_hmed, _hmed], [y_hpd - _pe_half, y_hpd + _pe_half],
                color='black', lw=2.5, zorder=5)

        # per-star truth segment scoped to this slot
        ax.plot([st['truth'][d], st['truth'][d]],
                [c - _slot_h/2 + 0.08, c + _slot_h/2 - 0.08],
                color='red', lw=1.6, zorder=6)

    ax.set_xlim(*xlim(d))
    ax.set_ylim(-_slot_h/2 - 0.05, (N_STARS - 1)*_slot_h + _slot_h/2 + 0.05)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.tick_params(labelsize=FONT_SIZE_TICK - 1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel(PARAM_LABELS[d], fontsize=FONT_SIZE_LABEL)

    if d == 0:
        ax.set_yticks([])                      # no tick labels at all
        for c, st in zip(_centers, _star_res):
            ax.text(-0.04, c, st['label'], transform=ax.get_yaxis_transform(),
                    ha='right', va='center', rotation=90,
                    fontsize=FONT_SIZE_TICK, fontweight='bold')
    else:
        ax.set_yticks([])

axes[-1].legend(handles=[
    Patch(facecolor=COLOR_HPD, alpha=0.55, label='HPD'),
    Patch(facecolor=COLOR_S1,  alpha=0.55, label='Conf. Int.'),
    Line2D([0],[0], color='black', lw=2.5, label='Point estimate'),
    Line2D([0],[0], color='red', lw=1.6, label='Truth'),
], fontsize=FONT_SIZE_LEGEND - 1, loc='center left',
   bbox_to_anchor=(1.01, 0.5), framealpha=0.85)

fig.subplots_adjust(left=0.16)
plt.tight_layout(rect=[0.04, 0, 1, 1])
savefig('fig4_intervals_3stars_s1.pdf')
plt.show()

# %%
PARAM_LABELS = [r'$\log g$', r'$T_{\mathrm{eff}}$', r'$\mathrm{[Fe/H]}$']

FLIP = [True, True, False] + [False]*max(0, PARAM_DIM-3)
xlim = lambda d: (PARAM_HI[d], PARAM_LO[d]) if FLIP[d] else (PARAM_LO[d], PARAM_HI[d])

N_STARS = 3

# ---- select stars across parameter space -------------------------------------
_theta_pool = s1_theta_diag_10.numpy() if hasattr(s1_theta_diag_10, 'numpy') \
              else np.asarray(s1_theta_diag_10)
_x_pool     = s1_x_diag_10.numpy() if hasattr(s1_x_diag_10, 'numpy') \
              else np.asarray(s1_x_diag_10)

_lo = _theta_pool.min(0); _rng = _theta_pool.max(0) - _lo; _rng[_rng == 0] = 1.0
_norm = (_theta_pool - _lo) / _rng

# desired target for star 2: [log g, T_eff, [Fe/H]] — edit to taste
_star2_target = np.array([2, 500.0, -0.5])

_sel = [int(np.argmax(np.linalg.norm(_norm - _norm.mean(0), axis=1)))]   # star 1: most extreme
_t2n = (_star2_target - _lo) / _rng
_sel.append(int(np.argmin(np.sum((_norm - _t2n)**2, axis=1))))           # star 2: nearest to target
for _ in range(N_STARS - 2):                                            # remaining: farthest-point
    _d2 = np.min([np.sum((_norm - _norm[s])**2, axis=1) for s in _sel], axis=0)
    _sel.append(int(np.argmax(_d2)))
_sel = np.array(_sel)

# ---- compute intervals per selected star -------------------------------------
_star_res = []
for _k, _idx in enumerate(_sel):
    _x_star = s1_x_diag_10[_idx:_idx+1] if torch.is_tensor(s1_x_diag_10) \
              else torch.tensor(_x_pool[_idx:_idx+1], dtype=torch.float32)
    _res = compute_regions(s1_model, s1_posterior, _x_star, eval_grid, CONFIDENCE_LEVEL)
    _star_res.append({
        'idx':   int(_idx),
        'truth': _theta_pool[_idx],
        'oat':   _res['oat_ivs'],
        'fp':    np.asarray(_res['focal_point']).ravel(),
        'hpd':   _res['hpd_pts'],
        'label': f'Star {_k + 1}',
    })

# ---- layout -------------------------------------------------------------------
_bar_h    = 0.1
_pair_off = 0.1
_slot_h   = 0.6
_centers  = np.arange(N_STARS)[::-1] * _slot_h     # Star 1 (index 0) on top
_fmt_y    = lambda c, which: c + (_pair_off if which == 'hpd' else -_pair_off)
_pe_half  = _bar_h * 0.5

# fig, axes = plt.subplots(1, PARAM_DIM,
#                          figsize=(3.5*PARAM_DIM, 1.1*N_STARS + 0.6),
#                          sharey=True)
fig, axes = plt.subplots(1, PARAM_DIM,
                         figsize=(3.5*PARAM_DIM, _slot_h*N_STARS + 0.6),
                         sharey=True)
if PARAM_DIM == 1:
    axes = np.array([axes])

for d in range(PARAM_DIM):
    ax = axes[d]

    for k, c in enumerate(_centers):
        if k % 2 == 1:
            ax.axhspan(c - _slot_h/2, c + _slot_h/2, color='0.90', zorder=0)
        if k < N_STARS - 1:
            ax.axhline(c - _slot_h/2, color='0.7', ls=':', lw=0.8, zorder=1)

    for k, st in enumerate(_star_res):
        c = _centers[k]
        y_hpd, y_ci = _fmt_y(c, 'hpd'), _fmt_y(c, 'ci')

        # CI bar + focal-point tick (contained within bar height)
        _clo, _chi = st['oat'][0][d]
        ax.barh(y_ci, _chi - _clo, left=_clo, height=_bar_h,
                color=COLOR_S1, alpha=0.55, edgecolor=COLOR_S1, lw=1.0, zorder=3)
        ax.plot([st['fp'][d], st['fp'][d]], [y_ci - _pe_half, y_ci + _pe_half],
                color='black', lw=2.5, zorder=5)

        # HPD bar + posterior-median tick (contained within bar height)
        _hlo, _hhi = st['hpd'][:, d].min(), st['hpd'][:, d].max()
        _hmed = np.median(st['hpd'][:, d])
        ax.barh(y_hpd, _hhi - _hlo, left=_hlo, height=_bar_h,
                color=COLOR_HPD, alpha=0.55, edgecolor=COLOR_HPD, lw=1.0, zorder=3)
        ax.plot([_hmed, _hmed], [y_hpd - _pe_half, y_hpd + _pe_half],
                color='black', lw=2.5, zorder=5)

        # per-star truth segment scoped to this slot
        # ax.plot([st['truth'][d], st['truth'][d]],
        #         [c - _slot_h/2 + 0.08, c + _slot_h/2 - 0.08],
        #         color='red', lw=1.6, zorder=6)
        # per-star truth segment scoped to this slot (proportional inset)
        ax.plot([st['truth'][d], st['truth'][d]],
                [c - _slot_h/2 + 0.08*_slot_h, c + _slot_h/2 - 0.08*_slot_h],
                color='red', lw=1.6, zorder=6)

    ax.set_xlim(*xlim(d))
    ax.set_ylim(-_slot_h/2 - 0.05, (N_STARS - 1)*_slot_h + _slot_h/2 + 0.05)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.tick_params(labelsize=FONT_SIZE_TICK - 1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel(PARAM_LABELS[d], fontsize=FONT_SIZE_LABEL)

    if d == 0:
        ax.set_yticks([])                      # no HPD/CI tick labels
        for c, st in zip(_centers, _star_res):
            ax.text(-0.04, c, st['label'], transform=ax.get_yaxis_transform(),
                    ha='right', va='center', rotation=90,
                    fontsize=FONT_SIZE_TICK, fontweight='bold')
    else:
        ax.set_yticks([])

axes[-1].legend(handles=[
    Patch(facecolor=COLOR_HPD, alpha=0.55, label='HPD'),
    Patch(facecolor=COLOR_S1,  alpha=0.55, label='Conf. Int.'),
    Line2D([0],[0], color='black', lw=2.5, label='Point estimate'),
    Line2D([0],[0], color='red', lw=1.6, label='Target Stars (Truth)'),
], fontsize=FONT_SIZE_LEGEND - 1, loc='center left',
   bbox_to_anchor=(1.01, 0.5), framealpha=0.85)

plt.tight_layout(rect=[0.04, 0, 1, 1])
savefig('fig4_intervals_3stars_s1.pdf')
plt.show()

# ---- confirm the selected stars landed where expected ------------------------
for _k, _i in enumerate(_sel):
    print(f"Star {_k+1}: log g={_theta_pool[_i,0]:.2f}, "
          f"Teff={_theta_pool[_i,1]:.0f}, [Fe/H]={_theta_pool[_i,2]:.2f}")

# %% [markdown]
# ## Figure 10 - Coverage Heatmap on Kiel Diagram

# %%
printttt()

# %%
class _PinNorm(mpl.colors.Normalize):
    """Normalize that pins `vcenter` to `green_index` in [0,1]."""
    def __init__(self, vmin=0, vmax=100, vcenter=90, green_index=1.0):
        super().__init__(vmin, vmax)
        self.vcenter = vcenter
        self.green_index = green_index

    def __call__(self, value, clip=None):
        x = np.ma.masked_array(np.asarray(value, float), np.isnan(np.asarray(value, float)))
        out = np.ma.empty_like(x)
        lo = x <= self.vcenter
        hi = ~lo
        span_lo = self.vcenter - self.vmin  or 1.0
        span_hi = self.vmax   - self.vcenter or 1.0
        out[lo] = (x[lo] - self.vmin) / span_lo * self.green_index
        out[hi] = self.green_index + (x[hi] - self.vcenter) / span_hi * (1.0 - self.green_index)
        return np.clip(out, 0, 1)

def create_jetr_cmap(confidence_level=90):
    """Red→green colormap with green pinned at `confidence_level`."""
    base = plt.get_cmap('jet_r')
    cmap = LinearSegmentedColormap.from_list('rg', base(np.linspace(0, 0.35, 256)))
    norm = _PinNorm(vmin=0, vmax=100, vcenter=confidence_level, green_index=1.0)
    return cmap, norm

def _heatmap_kiel(ax, params, cov, bg_teff, bg_logg, conf_level, n_bins=28):
    """Overlay a 2D coverage heatmap on a Kiel-diagram KDE background."""
    sns.kdeplot(x=bg_teff, y=bg_logg, ax=ax, fill=True, color=COLOR_TRAIN_BG,
                alpha=ALPHA_BG, thresh=0.01, levels=8, linewidths=LW_REF * 0.5)
    _x = params[:, 1]          # TEFF
    _y = params[:, 0]          # LOGG
    _c = np.round(cov * 100, 2)
    _xb = np.histogram_bin_edges(_x, bins=n_bins)
    _yb = np.histogram_bin_edges(_y, bins=n_bins)
    _bs, _xe, _ye = np.histogram2d(_x, _y, bins=[_xb, _yb], weights=_c)
    _ct, _, _     = np.histogram2d(_x, _y, bins=[_xb, _yb])
    with np.errstate(invalid='ignore'):
        _hm = _bs / _ct
    _cm, _nm = create_jetr_cmap(conf_level * 100)
    im = ax.imshow(_hm.T[::-1, :], cmap=_cm, norm=_nm, aspect='auto',
                   extent=[_xe[0], _xe[-1], _ye[0], _ye[-1]], zorder=2)
    return im

# ── Figure 10: 2×2 coverage heatmap (LF2I / HPD  ×  S1 / S2) ────────────────
fig, axes = plt.subplots(2, 2, figsize=(FIG_SIZE_COV_2D[0] * 2.2, FIG_SIZE_COV_2D[1] * 2.0))

_panels = [
    (s1_diag_params,     s1_mean_cov,    y_train_all[:, 1],      y_train_all[:, 0],      f'{S1_LABEL} — LF2I',  0, 0),
    (s1_hpd_diag_params, s1_hpd_indic_r, y_train_all[:, 1],      y_train_all[:, 0],      f'{S1_LABEL} — HPD',   0, 1),
    (s2_diag_params,     s2_mean_cov,    y_train_pristine[:, 1], y_train_pristine[:, 0], f'{S2_LABEL} — LF2I',  1, 0),
    (s2_hpd_diag_params, s2_hpd_indic_r, y_train_pristine[:, 1], y_train_pristine[:, 0], f'{S2_LABEL} — HPD',   1, 1),
]

_last_im = None
for params, cov, bg_t, bg_l, title, row, col in _panels:
    ax = axes[row, col]
    _last_im = _heatmap_kiel(ax, params, cov, bg_t, bg_l, CONFIDENCE_LEVEL)
    ax.scatter(_ref_teff, _ref_logg, marker=MARKER_TRUTH, s=MARKER_SIZE_LG,
               color=COLOR_TRUTH, edgecolors='black', linewidths=MARKER_EW, zorder=6)
    ax.set_xlim(PARAM_HI[1], PARAM_LO[1])   # T_eff inverted
    ax.set_ylim(PARAM_HI[0], PARAM_LO[0])   # log g inverted
    ax.set_xlabel(PARAM_NAMES[1], fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(PARAM_NAMES[0], fontsize=FONT_SIZE_LABEL)
    ax.set_title(title, fontsize=FONT_SIZE_TITLE)
    ax.tick_params(labelsize=FONT_SIZE_TICK)

_cm_cb, _nm_cb = create_jetr_cmap(CONFIDENCE_LEVEL * 100)
_sm = ScalarMappable(cmap=_cm_cb, norm=_nm_cb)
_sm.set_array([])
_cbar = fig.colorbar(_sm, ax=axes.ravel().tolist(), shrink=0.65, aspect=22, pad=0.03)
_cbar.set_label('Coverage (%)', fontsize=FONT_SIZE_LABEL)
_cbar.ax.axhline(CONFIDENCE_LEVEL * 100, color='black', lw=LW_REF, ls='--')
_cbar.ax.tick_params(labelsize=FONT_SIZE_TICK)

fig.suptitle(
    f'{int(CONFIDENCE_LEVEL*100)}% Coverage Heatmaps on Kiel Diagram: LF2I vs HPD',
    fontsize=FONT_SIZE_SUPTITLE,
)
plt.tight_layout()
savefig('fig10_coverage_heatmap_kiel.pdf')
plt.show()

# %% [markdown]
# ## Figure 11 - Coverage Boxplots

# %%
# ── Figure 11: Coverage distribution boxplots ─────────────────────────────────
_bx_data   = [s1_mean_cov,    s2_mean_cov,    s1_hpd_indic_r, s2_hpd_indic_r]
_bx_colors = [COLOR_S1,       COLOR_S2,       COLOR_HPD,      COLOR_HPD      ]
_bx_labels = [
    f'{S1_LABEL}\nCD',
    f'{S2_LABEL}\nCD',
    f'{S1_LABEL}\nHPD',
    f'{S2_LABEL}\nHPD',
]

fig, ax = plt.subplots(figsize=(8.5, 5.0))

bp = ax.boxplot(
    _bx_data,
    patch_artist=True,
    notch=False,
    widths=0.5,
    medianprops=dict(color='white', linewidth=2.2),
    whiskerprops=dict(linewidth=LW_REF),
    capprops=dict(linewidth=LW_REF),
    flierprops=dict(marker='o', markersize=3, linestyle='none', alpha=0.5),
)
for patch, color in zip(bp['boxes'], _bx_colors):
    patch.set_facecolor(color)
    patch.set_alpha(ALPHA_REGION + 0.15)
for flier, color in zip(bp['fliers'], _bx_colors):
    flier.set(markerfacecolor=color, markeredgecolor=color)

ax.axhline(CONFIDENCE_LEVEL, color=COLOR_NOMINAL, ls=LS_THRESHOLD, lw=LW_REF,
           label=f'{int(CONFIDENCE_LEVEL*100)}% nominal')

ax.set_xticks(range(1, len(_bx_labels) + 1))
ax.set_xticklabels(_bx_labels, fontsize=FONT_SIZE_TICK)
ax.set_ylabel('Estimated Coverage', fontsize=FONT_SIZE_LABEL)
ax.set_ylim(0.0, 1.08)
ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK)
ax.legend(fontsize=FONT_SIZE_LEGEND)
ax.set_title(
    f'{int(CONFIDENCE_LEVEL*100)}\\% Coverage: CD vs HPD — Both Settings',
    fontsize=FONT_SIZE_TITLE,
)

plt.tight_layout()
savefig('fig11_coverage_boxplots.pdf')
plt.show()

# %% [markdown]
# # SECTION: Paper Style Figure Reconstruction

# %%
# ── Adapted plot functions from FreB paper notebook ────────────────────────────

def _kiel_bg(ax, teff, logg, color=COLOR_TRAIN_BG, alpha=ALPHA_BG, levels=12):
    sns.kdeplot(x=teff, y=logg, ax=ax, fill=True, color=color,
                alpha=alpha, thresh=0.01, levels=levels, linewidths=LW_REF * 0.6)

def _ref_marker(ax, ref_teff, ref_logg,
                cs=':', cc='red', cl=2, ms=MARKER_SIZE_SM):
    ax.axhline(ref_logg, ls=cs, color=cc, lw=cl, zorder=4)
    ax.axvline(ref_teff, ls=cs, color=cc, lw=cl, zorder=4)
    ax.scatter([ref_teff], [ref_logg], marker='o', s=ms,
               color='yellow', edgecolors='black', linewidths=0.8, zorder=5)

def _kiel_style(ax, title='', fs_title=None, fs_label=None, fs_tick=None):
    fs_title = fs_title or FONT_SIZE_TITLE
    fs_label = fs_label or FONT_SIZE_LABEL
    fs_tick  = fs_tick  or FONT_SIZE_TICK
    ax.set_xlim(6750, 2750)
    ax.set_ylim(5, -0.5)
    ax.set_xlabel(r'$T_{\rm eff}$ [K]', fontsize=fs_label)
    ax.set_ylabel(r'log $g$ [dex]',     fontsize=fs_label)
    ax.set_title(title, fontsize=fs_title)
    ax.tick_params(labelsize=fs_tick)

def _freb_kiel(ax, teff_bg, logg_bg, ref_teff, ref_logg, title='',
               teff_prior=None, logg_prior=None, color_prior=COLOR_BIAS_OVERLAY):
    _kiel_bg(ax, teff_bg, logg_bg)
    if teff_prior is not None:
        _kiel_bg(ax, teff_prior, logg_prior, color=color_prior,
                 alpha=ALPHA_OVERLAY, levels=10)
    _ref_marker(ax, ref_teff, ref_logg)
    _kiel_style(ax, title)

def _freb_spectrum(ax, flux, wavelength, ref_logg, ref_teff, ref_feh):
    ax.plot(wavelength, flux / 1e-16, color=COLOR_SPECTRUM, lw=LW_CURVE)
    ax.set_xlabel(r'Wavelength [nm]',            fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(r'Flux [$10^{-16}$ W nm$^{-1}$ m$^{-2}$]', fontsize=FONT_SIZE_LABEL)
    ax.set_title('XP Spectrum',                  fontsize=FONT_SIZE_TITLE)
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    info = (rf'log $g$ = {ref_logg:.2f}'   + '\n' +
            rf'$T_{{\rm eff}}$ = {ref_teff:.0f} K' + '\n' +
            rf'[Fe/H] = {ref_feh:.2f}')
    ax.text(0.97, 0.95, info, transform=ax.transAxes,
            fontsize=FONT_SIZE_ANNOT + 1, va='top', ha='right', color=COLOR_SPECTRUM,
            bbox=dict(fc='white', ec='none', alpha=0.75))

def _freb_region(ax, region_2d, teff_bg, logg_bg, ref_teff, ref_logg,
                 color, title='', alpha_shape_param=0.05):
    _kiel_bg(ax, teff_bg, logg_bg)
    pts = region_2d.astype(float)
    drawn = False
    if len(pts) > 3 and _HAS_POLYGON_PATCH:
        try:
            shape = alphashape.alphashape(pts, alpha_shape_param)
            if shape and not shape.is_empty:
                patch = PolygonPatchFixed(shape,
                                         fc=to_rgba(color, ALPHA_REGION),
                                         ec=to_rgba(color, 0.9),
                                         lw=LW_CURVE, zorder=3)
                ax.add_patch(patch)
                drawn = True
        except Exception:
            pass
    if not drawn:
        ax.scatter(pts[:, 0], pts[:, 1], s=SCATTER_S,
                   c=color, alpha=ALPHA_SCATTER_PTS, zorder=3)
    _ref_marker(ax, ref_teff, ref_logg)
    _kiel_style(ax, title)

def _freb_diag(ax, df_cov, teff_bg, logg_bg, ref_teff, ref_logg,
               conf_level=0.90, title='', n_bins=25):
    _kiel_bg(ax, teff_bg, logg_bg)
    _x = df_cov['parameter2_teff'].values
    _y = df_cov['parameter1_logg'].values
    _c = np.round(df_cov['mean_proba'].values * 100, 2)
    _xb = np.histogram_bin_edges(_x, bins=n_bins)
    _yb = np.histogram_bin_edges(_y, bins=n_bins)
    _bs, _xe, _ye = np.histogram2d(_x, _y, bins=[_xb, _yb], weights=_c)
    _ct, _,   _   = np.histogram2d(_x, _y, bins=[_xb, _yb])
    with np.errstate(invalid='ignore'):
        _hm = _bs / _ct
    _cm, _nm = create_jetr_cmap(conf_level * 100)
    im = ax.imshow(_hm.T[::-1, :], cmap=_cm, norm=_nm, aspect='auto',
                   extent=[_xe[0], _xe[-1], _ye[0], _ye[-1]], zorder=2)
    _ref_marker(ax, ref_teff, ref_logg)
    _kiel_style(ax, title)
    return im

# %%
# ── Figure 12: Full composite figure (FreB paper Figure 5 layout) ─────────────
# GridSpec layout mirrors the paper:
#   Row 0 (tall):   Kiel S1 | Kiel S2 (+ bias overlay) | XP Spectrum
#   Row 1 (thin):   horizontal separator
#   Row 2 (label):  setting labels
#   Row 3 (medium): HPD set | LF2I set  × both settings
#   Row 4 (medium): HPD diag | LF2I diag  × both settings
#   Row 5 (thin):   shared colorbar

_FIG_X = 20.0
_FIG_Y = 16.0
_Y_RATIOS = [1.35, 0.05, 0.22, 1.15, 1.15, 0.12]
_X_TOP    = [0.1, 1, 0.1, 1, 0.1, 1, 0.0001]
_X_MID    = [0.1, 1, 0.1, 1, 0.25, 1, 0.1, 1, 0.0001]
_Y_INNER  = [0.08, 1, 0.08]

fig12 = plt.figure(figsize=(_FIG_X, _FIG_Y))
gs_outer = gridspec.GridSpec(6, 1, figure=fig12, height_ratios=_Y_RATIOS,
                              hspace=0.40)

# ── Row 0: Kiel diagrams + spectrum ──────────────────────────────────────────
gs_top = gridspec.GridSpecFromSubplotSpec(
    3, 7, subplot_spec=gs_outer[0],
    height_ratios=[0.15, 1, 0.1],
    width_ratios=_X_TOP, hspace=0.05, wspace=0.42,
)
ax_k1 = fig12.add_subplot(gs_top[1, 1])
ax_k2 = fig12.add_subplot(gs_top[1, 3])
ax_sp = fig12.add_subplot(gs_top[1, 5])

_freb_kiel(ax_k1, y_train_all[:, 1], y_train_all[:, 0],
           _ref_teff, _ref_logg, title=S1_LABEL)
_freb_kiel(ax_k2, y_train_all[:, 1], y_train_all[:, 0],
           _ref_teff, _ref_logg, title=S2_LABEL,
           teff_prior=y_train_pristine[:, 1], logg_prior=y_train_pristine[:, 0])
_freb_spectrum(ax_sp, _flux, xp_sampling_grid, _ref_logg, _ref_teff, _ref_feh)

# ── Row 1: separator line ─────────────────────────────────────────────────────
ax_sep = fig12.add_subplot(gs_outer[1])
ax_sep.axhline(0.5, color='black', lw=1.8)
ax_sep.axis('off')

# ── Row 2: setting title labels ───────────────────────────────────────────────
gs_lbl = gridspec.GridSpecFromSubplotSpec(
    1, 5, subplot_spec=gs_outer[2],
    width_ratios=[1, 0.05, 0.25, 0.05, 1], wspace=0.0,
)
for _c, _txt, _col in [(0, S1_LABEL, COLOR_S1), (4, S2_LABEL, COLOR_S2)]:
    _ax = fig12.add_subplot(gs_lbl[0, _c])
    _ax.text(0.5, 0.5, _txt, ha='center', va='center',
             fontsize=FONT_SIZE_TITLE + 2, fontweight='bold', color=_col,
             transform=_ax.transAxes)
    _ax.axis('off')
_ax_sep_lbl = fig12.add_subplot(gs_lbl[0, 2])
_ax_sep_lbl.axvline(0.5, color='black', lw=1.5)
_ax_sep_lbl.axis('off')

# ── Rows 3 & 4: region plots and diagnostics ──────────────────────────────────
_last_diag_im = None

for _row_i, _gs_sub in enumerate([gs_outer[3], gs_outer[4]]):
    gs_row = gridspec.GridSpecFromSubplotSpec(
        3, 9, subplot_spec=_gs_sub,
        height_ratios=_Y_INNER, width_ratios=_X_MID,
        hspace=0.05, wspace=0.42,
    )
    ax_s1h = fig12.add_subplot(gs_row[1, 1])
    ax_s1f = fig12.add_subplot(gs_row[1, 3])
    ax_s2h = fig12.add_subplot(gs_row[1, 5])
    ax_s2f = fig12.add_subplot(gs_row[1, 7])

    _bg_t1, _bg_l1 = y_train_all[:, 1],      y_train_all[:, 0]
    _bg_t2, _bg_l2 = y_train_pristine[:, 1], y_train_pristine[:, 0]

    if _row_i == 0:
        _freb_region(ax_s1h, hpd_2d_s1,  _bg_t1, _bg_l1, _ref_teff, _ref_logg,
                     COLOR_HPD,  title=f'{int(CONFIDENCE_LEVEL*100)}% HPD — {S1_LABEL}')
        _freb_region(ax_s1f, freb_2d_s1, _bg_t1, _bg_l1, _ref_teff, _ref_logg,
                     COLOR_S1,   title=f'{int(CONFIDENCE_LEVEL*100)}% LF2I — {S1_LABEL}')
        _freb_region(ax_s2h, hpd_2d_s2,  _bg_t2, _bg_l2, _ref_teff, _ref_logg,
                     COLOR_HPD,  title=f'{int(CONFIDENCE_LEVEL*100)}% HPD — {S2_LABEL}')
        _freb_region(ax_s2f, freb_2d_s2, _bg_t2, _bg_l2, _ref_teff, _ref_logg,
                     COLOR_S2,   title=f'{int(CONFIDENCE_LEVEL*100)}% LF2I — {S2_LABEL}')
    else:
        _freb_diag(ax_s1h, _df_hpd_s1,  _bg_t1, _bg_l1, _ref_teff, _ref_logg,
                   CONFIDENCE_LEVEL, title=f'HPD Coverage — {S1_LABEL}')
        _freb_diag(ax_s1f, _df_lf2i_s1, _bg_t1, _bg_l1, _ref_teff, _ref_logg,
                   CONFIDENCE_LEVEL, title=f'LF2I Coverage — {S1_LABEL}')
        _freb_diag(ax_s2h, _df_hpd_s2,  _bg_t2, _bg_l2, _ref_teff, _ref_logg,
                   CONFIDENCE_LEVEL, title=f'HPD Coverage — {S2_LABEL}')
        _last_diag_im = _freb_diag(
            ax_s2f, _df_lf2i_s2, _bg_t2, _bg_l2, _ref_teff, _ref_logg,
            CONFIDENCE_LEVEL, title=f'LF2I Coverage — {S2_LABEL}')

# ── Row 5: shared colorbar ────────────────────────────────────────────────────
gs_cb = gridspec.GridSpecFromSubplotSpec(
    1, 3, subplot_spec=gs_outer[5], width_ratios=[0.15, 1, 0.15], wspace=0.1,
)
ax_cb = fig12.add_subplot(gs_cb[0, 1])
_cm_f, _nm_f = create_jetr_cmap(CONFIDENCE_LEVEL * 100)
_sm_f = ScalarMappable(cmap=_cm_f, norm=_nm_f)
_sm_f.set_array([])
_cbar12 = plt.colorbar(_sm_f, cax=ax_cb, orientation='horizontal')
_cbar12.set_label('Coverage (%)', fontsize=FONT_SIZE_LABEL)
_cbar12.ax.axvline(CONFIDENCE_LEVEL * 100, color='black', lw=LW_REF, ls='--')
_cbar12.ax.tick_params(labelsize=FONT_SIZE_TICK)

fig12.suptitle(
    'Reliable Uncertainties for Stellar Properties from Gaia XP Spectra',
    fontsize=FONT_SIZE_SUPTITLE + 2, y=0.995,
)

savefig('fig12_freb_composite.pdf')
plt.show()

# %%
import matplotlib.gridspec as gridspec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, to_rgba

try:
    from lf2i.plot.miscellanea import PolygonPatchFixed
    _HAS_POLYGON_PATCH = True
except ImportError:
    _HAS_POLYGON_PATCH = False

# ── Helper: numpy conversion ───────────────────────────────────────────────────
def _to_np(x):
    if torch.is_tensor(x):
        return x.numpy()
    return np.asarray(x, dtype=float)

# ── FreB data preparation ──────────────────────────────────────────────────────
_SLICE_FRAC = 0.35
_feh_rng = float(y_train_all[:, 2].max() - y_train_all[:, 2].min())
_ref_teff = float(true_theta[1])
_ref_logg = float(true_theta[0])
_ref_feh  = float(true_theta[2])
_feh_lo   = _ref_feh - _SLICE_FRAC * _feh_rng
_feh_hi   = _ref_feh + _SLICE_FRAC * _feh_rng

def _feh_slice_2d(arr):
    a = _to_np(arr)
    m = (a[:, 2] >= _feh_lo) & (a[:, 2] <= _feh_hi)
    return a[m][:, [1, 0]]      # → [TEFF, LOGG]

freb_2d_s1 = _feh_slice_2d(s1_res['confidence_region'])
hpd_2d_s1  = _feh_slice_2d(s1_res['hpd_pts'])
freb_2d_s2 = _feh_slice_2d(s2_res['confidence_region'])
hpd_2d_s2  = _feh_slice_2d(s2_res['hpd_pts'])

def _cov_df(params, cov):
    return pd.DataFrame({
        'parameter1_logg': params[:, 0],
        'parameter2_teff': params[:, 1],
        'parameter3_feh':  params[:, 2],
        'mean_proba':      cov,
    })

_df_lf2i_s1 = _cov_df(s1_diag_params,     s1_mean_cov)
_df_lf2i_s2 = _cov_df(s2_diag_params,     s2_mean_cov)
_df_hpd_s1  = _cov_df(s1_hpd_diag_params, s1_hpd_indic_r)
_df_hpd_s2  = _cov_df(s2_hpd_diag_params, s2_hpd_indic_r)

print(f'FE_H slice [{_feh_lo:.2f}, {_feh_hi:.2f}]')
print(f'LF2I S1: {freb_2d_s1.shape[0]} pts,  HPD S1: {hpd_2d_s1.shape[0]} pts')
print(f'LF2I S2: {freb_2d_s2.shape[0]} pts,  HPD S2: {hpd_2d_s2.shape[0]} pts')

# %%
# ── Adapted plot functions from FreB paper notebook ────────────────────────────

def _kiel_bg(ax, teff, logg, color=COLOR_TRAIN_BG, alpha=ALPHA_BG, levels=12):
    sns.kdeplot(x=teff, y=logg, ax=ax, fill=True, color=color,
                alpha=alpha, thresh=0.01, levels=levels, linewidths=LW_REF * 0.6)

def _ref_marker(ax, ref_teff, ref_logg,
                cs=':', cc='red', cl=2, ms=MARKER_SIZE_SM):
    ax.axhline(ref_logg, ls=cs, color=cc, lw=cl, zorder=4)
    ax.axvline(ref_teff, ls=cs, color=cc, lw=cl, zorder=4)
    ax.scatter([ref_teff], [ref_logg], marker='o', s=ms,
               color='yellow', edgecolors='black', linewidths=0.8, zorder=5)

def _kiel_style(ax, title='', fs_title=None, fs_label=None, fs_tick=None):
    fs_title = fs_title or FONT_SIZE_TITLE
    fs_label = fs_label or FONT_SIZE_LABEL
    fs_tick  = fs_tick  or FONT_SIZE_TICK
    ax.set_xlim(6750, 2750)
    ax.set_ylim(5, -0.5)
    ax.set_xlabel(r'$T_{\rm eff}$ [K]', fontsize=fs_label)
    ax.set_ylabel(r'log $g$ [dex]',     fontsize=fs_label)
    ax.set_title(title, fontsize=fs_title)
    ax.tick_params(labelsize=fs_tick)

def _freb_kiel(ax, teff_bg, logg_bg, ref_teff, ref_logg, title='',
               teff_prior=None, logg_prior=None, color_prior=COLOR_BIAS_OVERLAY):
    _kiel_bg(ax, teff_bg, logg_bg)
    if teff_prior is not None:
        _kiel_bg(ax, teff_prior, logg_prior, color=color_prior,
                 alpha=ALPHA_OVERLAY, levels=10)
    _ref_marker(ax, ref_teff, ref_logg)
    _kiel_style(ax, title)

def _freb_spectrum(ax, flux, wavelength, ref_logg, ref_teff, ref_feh):
    ax.plot(wavelength, flux / 1e-16, color=COLOR_SPECTRUM, lw=LW_CURVE)
    ax.set_xlabel(r'Wavelength [nm]',            fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(r'Flux [$10^{-16}$ W nm$^{-1}$ m$^{-2}$]', fontsize=FONT_SIZE_LABEL)
    ax.set_title('XP Spectrum',                  fontsize=FONT_SIZE_TITLE)
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    info = (rf'log $g$ = {ref_logg:.2f}'   + '\n' +
            rf'$T_{{\rm eff}}$ = {ref_teff:.0f} K' + '\n' +
            rf'[Fe/H] = {ref_feh:.2f}')
    ax.text(0.97, 0.95, info, transform=ax.transAxes,
            fontsize=FONT_SIZE_ANNOT + 1, va='top', ha='right', color=COLOR_SPECTRUM,
            bbox=dict(fc='white', ec='none', alpha=0.75))

def _freb_region(ax, region_2d, teff_bg, logg_bg, ref_teff, ref_logg,
                 color, title='', alpha_shape_param=0.3, max_pts=2000):
    _kiel_bg(ax, teff_bg, logg_bg)
    pts = np.asarray(region_2d, dtype=float)
    if pts.shape[0] > max_pts:
        _rng = np.random.default_rng(42)
        pts = pts[_rng.choice(pts.shape[0], max_pts, replace=False)]
    drawn = False
    if len(pts) > 3 and _HAS_POLYGON_PATCH:
        try:
            lo = pts.min(axis=0)
            rng_pts = pts.max(axis=0) - lo
            rng_pts[rng_pts == 0] = 1.0
            pts_norm = (pts - lo) / rng_pts
            shape_norm = alphashape.alphashape(pts_norm.astype(np.float64), alpha_shape_param)
            if shape_norm and not shape_norm.is_empty:
                from shapely.affinity import affine_transform as _affine
                shape_data = _affine(shape_norm,
                                     [rng_pts[0], 0, 0, rng_pts[1], lo[0], lo[1]])
                patch = PolygonPatchFixed(shape_data,
                                         fc=to_rgba(color, ALPHA_REGION),
                                         ec=to_rgba(color, 0.9),
                                         lw=LW_CURVE, zorder=3)
                ax.add_patch(patch)
                drawn = False
        except Exception:
            pass
    if not drawn:
        ax.scatter(pts[:, 0], pts[:, 1], s=SCATTER_S,
                   c=color, alpha=ALPHA_SCATTER_PTS, zorder=3)
    _ref_marker(ax, ref_teff, ref_logg)
    _kiel_style(ax, title)

def _freb_diag(ax, df_cov, teff_bg, logg_bg, ref_teff, ref_logg,
               conf_level=0.90, title='', n_bins=25):
    _kiel_bg(ax, teff_bg, logg_bg)
    _x = df_cov['parameter2_teff'].values
    _y = df_cov['parameter1_logg'].values
    _c = np.round(df_cov['mean_proba'].values * 100, 2)
    _xb = np.histogram_bin_edges(_x, bins=n_bins)
    _yb = np.histogram_bin_edges(_y, bins=n_bins)
    _bs, _xe, _ye = np.histogram2d(_x, _y, bins=[_xb, _yb], weights=_c)
    _ct, _,   _   = np.histogram2d(_x, _y, bins=[_xb, _yb])
    with np.errstate(invalid='ignore'):
        _hm = _bs / _ct
    _cm, _nm = create_jetr_cmap(conf_level * 100)
    im = ax.imshow(_hm.T[::-1, :], cmap=_cm, norm=_nm, aspect='auto',
                   extent=[_xe[0], _xe[-1], _ye[0], _ye[-1]], zorder=2)
    _ref_marker(ax, ref_teff, ref_logg)
    _kiel_style(ax, title)
    return im


# %%
# ── Figure 12: Full composite figure (FreB paper Figure 5 layout) ─────────────
# GridSpec layout mirrors the paper:
#   Row 0 (tall):   Kiel S1 | Kiel S2 (+ bias overlay) | XP Spectrum
#   Row 1 (thin):   horizontal separator
#   Row 2 (label):  setting labels
#   Row 3 (medium): HPD set | LF2I set  × both settings
#   Row 4 (medium): HPD diag | LF2I diag  × both settings
#   Row 5 (thin):   shared colorbar

_FIG_X = 20.0
_FIG_Y = 16.0
_Y_RATIOS = [1.35, 0.05, 0.22, 1.15, 1.15, 0.12]
_X_TOP    = [0.1, 1, 0.1, 1, 0.1, 1, 0.0001]
_X_MID    = [0.1, 1, 0.1, 1, 0.25, 1, 0.1, 1, 0.0001]
_Y_INNER  = [0.08, 1, 0.08]

fig12 = plt.figure(figsize=(_FIG_X, _FIG_Y))
gs_outer = gridspec.GridSpec(6, 1, figure=fig12, height_ratios=_Y_RATIOS,
                              hspace=0.40)

# ── Row 0: Kiel diagrams + spectrum ──────────────────────────────────────────
gs_top = gridspec.GridSpecFromSubplotSpec(
    3, 7, subplot_spec=gs_outer[0],
    height_ratios=[0.15, 1, 0.1],
    width_ratios=_X_TOP, hspace=0.05, wspace=0.42,
)
ax_k1 = fig12.add_subplot(gs_top[1, 1])
ax_k2 = fig12.add_subplot(gs_top[1, 3])
ax_sp = fig12.add_subplot(gs_top[1, 5])

_freb_kiel(ax_k1, y_train_all[:, 1], y_train_all[:, 0],
           _ref_teff, _ref_logg, title=S1_LABEL)
_freb_kiel(ax_k2, y_train_all[:, 1], y_train_all[:, 0],
           _ref_teff, _ref_logg, title=S2_LABEL,
           teff_prior=y_train_pristine[:, 1], logg_prior=y_train_pristine[:, 0])
_freb_spectrum(ax_sp, _flux, xp_sampling_grid, _ref_logg, _ref_teff, _ref_feh)

# ── Row 1: separator line ─────────────────────────────────────────────────────
ax_sep = fig12.add_subplot(gs_outer[1])
ax_sep.axhline(0.5, color='black', lw=1.8)
ax_sep.axis('off')

# ── Row 2: setting title labels ───────────────────────────────────────────────
gs_lbl = gridspec.GridSpecFromSubplotSpec(
    1, 5, subplot_spec=gs_outer[2],
    width_ratios=[1, 0.05, 0.25, 0.05, 1], wspace=0.0,
)
for _c, _txt, _col in [(0, S1_LABEL, COLOR_S1), (4, S2_LABEL, COLOR_S2)]:
    _ax = fig12.add_subplot(gs_lbl[0, _c])
    _ax.text(0.5, 0.5, _txt, ha='center', va='center',
             fontsize=FONT_SIZE_TITLE + 2, fontweight='bold', color=_col,
             transform=_ax.transAxes)
    _ax.axis('off')
_ax_sep_lbl = fig12.add_subplot(gs_lbl[0, 2])
_ax_sep_lbl.axvline(0.5, color='black', lw=1.5)
_ax_sep_lbl.axis('off')

# ── Rows 3 & 4: region plots and diagnostics ──────────────────────────────────
_last_diag_im = None

for _row_i, _gs_sub in enumerate([gs_outer[3], gs_outer[4]]):
    gs_row = gridspec.GridSpecFromSubplotSpec(
        3, 9, subplot_spec=_gs_sub,
        height_ratios=_Y_INNER, width_ratios=_X_MID,
        hspace=0.05, wspace=0.42,
    )
    ax_s1h = fig12.add_subplot(gs_row[1, 1])
    ax_s1f = fig12.add_subplot(gs_row[1, 3])
    ax_s2h = fig12.add_subplot(gs_row[1, 5])
    ax_s2f = fig12.add_subplot(gs_row[1, 7])

    _bg_t1, _bg_l1 = y_train_all[:, 1],      y_train_all[:, 0]
    _bg_t2, _bg_l2 = y_train_pristine[:, 1], y_train_pristine[:, 0]

    if _row_i == 0:
        _freb_region(ax_s1h, hpd_2d_s1,  _bg_t1, _bg_l1, _ref_teff, _ref_logg,
                     COLOR_HPD,  title=f'{int(CONFIDENCE_LEVEL*100)}% HPD — {S1_LABEL}')
        _freb_region(ax_s1f, _to_np(s1_res['oat_2d'][(0, 1)])[:, [1, 0]], _bg_t1, _bg_l1, _ref_teff, _ref_logg,
                     COLOR_S1,   title=f'{int(CONFIDENCE_LEVEL*100)}% LF2I OAT — {S1_LABEL}')
        _freb_region(ax_s2h, hpd_2d_s2,  _bg_t2, _bg_l2, _ref_teff, _ref_logg,
                     COLOR_HPD,  title=f'{int(CONFIDENCE_LEVEL*100)}% HPD — {S2_LABEL}')
        _freb_region(ax_s2f, _to_np(s2_res['oat_2d'][(0, 1)])[:, [1, 0]], _bg_t2, _bg_l2, _ref_teff, _ref_logg,
                     COLOR_S2,   title=f'{int(CONFIDENCE_LEVEL*100)}% LF2I OAT — {S2_LABEL}')
    else:
        _freb_diag(ax_s1h, _df_hpd_s1,  _bg_t1, _bg_l1, _ref_teff, _ref_logg,
                   CONFIDENCE_LEVEL, title=f'HPD Coverage — {S1_LABEL}')
        _freb_diag(ax_s1f, _df_lf2i_s1, _bg_t1, _bg_l1, _ref_teff, _ref_logg,
                   CONFIDENCE_LEVEL, title=f'LF2I Coverage — {S1_LABEL}')
        _freb_diag(ax_s2h, _df_hpd_s2,  _bg_t2, _bg_l2, _ref_teff, _ref_logg,
                   CONFIDENCE_LEVEL, title=f'HPD Coverage — {S2_LABEL}')
        _last_diag_im = _freb_diag(
            ax_s2f, _df_lf2i_s2, _bg_t2, _bg_l2, _ref_teff, _ref_logg,
            CONFIDENCE_LEVEL, title=f'LF2I Coverage — {S2_LABEL}')

# ── Row 5: shared colorbar ────────────────────────────────────────────────────
gs_cb = gridspec.GridSpecFromSubplotSpec(
    1, 3, subplot_spec=gs_outer[5], width_ratios=[0.15, 1, 0.15], wspace=0.1,
)
ax_cb = fig12.add_subplot(gs_cb[0, 1])
_cm_f, _nm_f = create_jetr_cmap(CONFIDENCE_LEVEL * 100)
_sm_f = ScalarMappable(cmap=_cm_f, norm=_nm_f)
_sm_f.set_array([])
_cbar12 = plt.colorbar(_sm_f, cax=ax_cb, orientation='horizontal')
_cbar12.set_label('Coverage (%)', fontsize=FONT_SIZE_LABEL)
_cbar12.ax.axvline(CONFIDENCE_LEVEL * 100, color='black', lw=LW_REF, ls='--')
_cbar12.ax.tick_params(labelsize=FONT_SIZE_TICK)

fig12.suptitle(
    'Reliable Uncertainties for Stellar Properties from Gaia XP Spectra',
    fontsize=FONT_SIZE_SUPTITLE + 2, y=0.995,
)

savefig('fig12_freb_composite.pdf')
plt.show()


