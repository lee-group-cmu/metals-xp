# %% [markdown]
# # Results as of May 5, 2026: Stellar Parameter Inference with Gaia/APOGEE Data

# %% [markdown]
# ## Star Selection
# Set `USE_GAIA_TARGET = True` to use the specific Sun-like star by Gaia ID,
# or `False` to use a diagnostic-set star by index.

# %%
USE_GAIA_TARGET = True      # True → TARGET_GAIA_ID;  False → STAR_IDX
STAR_IDX        = 1         # 0-indexed into the run's heldout diagnostic stars
TARGET_GAIA_ID  = 4660210013529490176   # Sun-like star (log g≈4.36, Teff=5772, Fe/H≈-0.03)

# %% [markdown]
# ---
# # Setting 1: No Selection Bias + Weighted CRPS

# %% [markdown]
# ### Settings

# %%
NPE_CKPT       = '../data/runs/no_selection_bias_v3/no_selection_bias_v3_npe.pkl'
CALIB_CKPT     = '../data/runs/no_selection_bias_v3/no_selection_bias_v3_calib.pkl'
INFERENCE_CKPT = '../data/runs/no_selection_bias_v3/no_selection_bias_v3_inference.pkl'
DIAG_CKPT      = '../data/runs/no_selection_bias_v3/no_selection_bias_v3_diag.pkl'

DATA_PATH = '../data/xp_apogee_cat.h5'

FEATURES    = ['LOGG', 'TEFF', 'FE_H', 'ALPHA_M']
PARAM_NAMES = [r'log $g$', r'$T_{\rm eff}$', r'[Fe/H]', r'[$\alpha$/M]']
PARAM_DIM   = 4
SEED        = 42
TRAIN_FRAC  = 0.60
CALIB_FRAC  = 0.25
DIAG_FRAC   = 0.15

CONFIDENCE_LEVEL     = 0.90
INTERVAL_TYPE        = 'oat'
OAT_GRID_SIZE        = 1_000
OAT_GRID_SIZE_2D     = 250
TRAIN_PLOT_SUBSAMPLE = 1_000
TRAIN_BG_SUBSAMPLE   = 2_000

SAVE_FIGS = True
FIG_DIR   = '../results/figures/no_selection_bias_v3/results_update'

# %% [markdown]
# ### Imports

# %%
import os
import pickle
import warnings
import itertools
warnings.filterwarnings('ignore')

import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import seaborn as sns
from astropy import table
from sklearn.model_selection import train_test_split
from scipy.stats import gaussian_kde

from gaiaxpy.core.config import load_xpmerge_from_xml, load_xpsampling_from_xml

from lf2i.inference import LF2I
from lf2i.test_statistics.posterior import Posterior
from lf2i.plot.parameter_regions import (
    parameter_regions_pairplot,
    plot_parameter_intervals,
    plot_confidence_distributions_1D,
    plot_posterior_distributions_1D,
)

from scipy.ndimage import uniform_filter1d
from lf2i.plot.coverage_diagnostics import coverage_probability_plot, coverage_pairplot
from lf2i.diagnostics.coverage_probability import estimate_coverage_proba

from sbi.inference import SNPE

matplotlib.rcParams['figure.dpi'] = 120
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_ckpt(path):
    print(f'Loading: {path}')
    with open(path, 'rb') as fh:
        return pickle.load(fh)

def savefig(name):
    if SAVE_FIGS:
        p = os.path.join(FIG_DIR, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        plt.savefig(p, dpi=120, bbox_inches='tight')
        print(f'  Saved → {p}')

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

print(f'Device: {DEVICE}')

# %% [markdown]
# ### Load Catalog
# Loaded once — `raw`, `y_train_all`, `PARAM_BOUNDS` are reused by all settings.

# %%
raw      = table.Table.read(DATA_PATH, format='hdf5')
good_idx = np.where(good_mask(raw))[0]
print(f'Good pool: {len(good_idx):,} stars')

all_good     = np.arange(len(good_idx))
rest, _diag  = train_test_split(all_good, test_size=DIAG_FRAC, random_state=SEED)
train_split, _ = train_test_split(rest, test_size=CALIB_FRAC / (TRAIN_FRAC + CALIB_FRAC), random_state=SEED)
raw_train_idx  = good_idx[train_split]

y_train_all = np.column_stack([
    raw[f][raw_train_idx].data.astype(np.float32) for f in FEATURES
])

y_all_good = np.column_stack([raw[f][good_idx].data.astype(np.float32) for f in FEATURES])
_pad       = 0.05 * (y_all_good.max(axis=0) - y_all_good.min(axis=0))
PARAM_LO   = y_all_good.min(axis=0) - _pad
PARAM_HI   = y_all_good.max(axis=0) + _pad
PARAM_BOUNDS = {
    name: {'low': float(lo), 'high': float(hi)}
    for name, lo, hi in zip(PARAM_NAMES, PARAM_LO, PARAM_HI)
}
oat_grid_bounds = np.stack([PARAM_LO, PARAM_HI], axis=1)  # (PARAM_DIM, 2)
print(f'Training pool: {len(y_train_all):,} stars')

# %% [markdown]
# ### Load Pipeline Checkpoints

# %%
os.makedirs(FIG_DIR, exist_ok=True)

inf_ckpt  = load_ckpt(INFERENCE_CKPT)
diag_ckpt = load_ckpt(DIAG_CKPT)
cal_ckpt  = load_ckpt(CALIB_CKPT)
npe_ckpt  = load_ckpt(NPE_CKPT)

confidence_regions = inf_ckpt['confidence_regions']
hpd_regions        = inf_ckpt['hpd_regions']
theta_diag_10      = torch.tensor(inf_ckpt['theta_diag_10'], dtype=torch.float32)
x_diag_10          = torch.tensor(inf_ckpt['x_diag_10'],     dtype=torch.float32)
eval_grid          = torch.tensor(inf_ckpt['eval_grid'],      dtype=torch.float32)
diag_sample_idx    = inf_ckpt['diag_sample_idx']
N_STARS            = len(confidence_regions)

diag_params     = diag_ckpt['diag_params']
mean_cov        = diag_ckpt['mean_cov']
upper_cov       = diag_ckpt['upper_cov']
lower_cov       = diag_ckpt['lower_cov']
theta_diag_eval = diag_ckpt['theta_diag_eval']
x_diag_eval     = diag_ckpt['x_diag_eval']

calib_estimator = cal_ckpt['calib_estimator']
theta_calib     = torch.tensor(cal_ckpt['theta_calib'], dtype=torch.float32)
x_calib         = torch.tensor(cal_ckpt['x_calib'],     dtype=torch.float32)
ts_calib        = cal_ckpt['ts_calib']

_dev = torch.device(DEVICE)
if calib_estimator.beta_net_ is not None:
    calib_estimator.beta_net_.to(_dev)
calib_estimator.device = _dev

posterior   = npe_ckpt['posterior']
theta_train = npe_ckpt['theta_train']

ts = Posterior(poi_dim=PARAM_DIM, estimator=npe_ckpt['inference'], n_jobs=1)
ts.estimator = posterior
ts._estimator_trained['posterior'] = True

lf2i_model = LF2I(test_statistic=ts)
calib_key  = f'{CONFIDENCE_LEVEL:.2f}'
lf2i_model.calibration_model[calib_key] = calib_estimator
lf2i_model.parameters_calib      = theta_calib
lf2i_model.samples_calib         = x_calib
lf2i_model.test_statistics_calib = ts_calib
lf2i_model.recalibrate_p_values  = False

# %% [markdown]
# ### Selected Star

# %%
if USE_GAIA_TARGET:
    _ridx      = int(np.where(raw['GAIAEDR3_SOURCE_ID'] == TARGET_GAIA_ID)[0][0])
    _srow      = raw[_ridx]
    x_obs      = torch.tensor(np.array(_srow['coeffs'], dtype=np.float32)).unsqueeze(0)
    true_theta = np.array([float(_srow[f]) for f in FEATURES], dtype=np.float32)
    star_label = f'gaia{TARGET_GAIA_ID}'
else:
    si         = STAR_IDX
    x_obs      = x_diag_10[si:si+1]
    true_theta = theta_diag_10[si].numpy()
    star_label = f'star_{si+1:02d}'

print('Selected star:')
for name, val in zip(PARAM_NAMES, true_theta):
    print(f'  {name}: {val:.4f}')

print('\nComputing focal point ...')
cr_list, fp = lf2i_model.inference(
    x=x_obs,
    evaluation_grid=eval_grid,
    confidence_level=CONFIDENCE_LEVEL,
    calibration_method='p-values',
    calibration_model=lf2i_model.calibration_model,
    return_point_estimate=True,
    verbose=False,
)
confidence_region = cr_list[0]
focal_point       = fp[0]
posterior_mode    = focal_point.copy()

print('Computing HPD region (posterior samples) ...')
N_POST_SAMPLES = 10_000
with torch.no_grad():
    _samp = posterior.sample((N_POST_SAMPLES,), x=x_obs[0])
    _lp   = posterior.log_prob(_samp, x=x_obs[0])
_k         = int(CONFIDENCE_LEVEL * N_POST_SAMPLES)
_threshold = torch.topk(_lp, _k).values.min()
hpd_pts    = _samp[_lp >= _threshold].numpy()
print(f'  HPD pts: {len(hpd_pts):,}')

print(f'Computing OAT intervals (grid_size={OAT_GRID_SIZE}) ...')
oat_ivs, oat_pvals, oat_grid = lf2i_model.oat_intervals(
    x=x_obs, point_estimates=fp, confidence_level=CONFIDENCE_LEVEL,
    grid_size=OAT_GRID_SIZE, return_confidence_curve=True,
    grid_bounds=oat_grid_bounds,
)

print(f'Computing OAT 2D slices (grid_size={OAT_GRID_SIZE_2D}) ...')
oat_2d_cache = {}
for r, c in itertools.combinations(range(PARAM_DIM), 2):
    _acc, _, _ = lf2i_model.oat_intervals(
        x=x_obs, point_estimates=fp, confidence_level=CONFIDENCE_LEVEL,
        grid_size=OAT_GRID_SIZE_2D, slice_dims=[r, c], return_confidence_curve=True,
        grid_bounds=oat_grid_bounds,
    )
    oat_2d_cache[(r, c)] = _acc[0]
    print(f'  ({PARAM_NAMES[r]}, {PARAM_NAMES[c]}): {_acc[0].shape[0]} pts')

print(f'\nFocal : {focal_point}')
print(f'True  : {true_theta}')
print(f'OAT:\n{oat_ivs[0]}')

# %% [markdown]
# ### Figure 1: Distribution of Training Data

# %%
if TRAIN_PLOT_SUBSAMPLE and len(y_train_all) > TRAIN_PLOT_SUBSAMPLE:
    _rng  = np.random.default_rng(SEED)
    _idx  = _rng.choice(len(y_train_all), TRAIN_PLOT_SUBSAMPLE, replace=False)
    y_plot = y_train_all[_idx]
else:
    y_plot = y_train_all
df_train = pd.DataFrame(y_plot, columns=PARAM_NAMES)

g = sns.PairGrid(df_train, diag_sharey=False)
g.map_diag(sns.kdeplot, fill=True, color='steelblue', alpha=0.6)
g.map_upper(sns.kdeplot, fill=True, cmap='Blues', thresh=0.05, levels=8, alpha=0.8)
g.map_lower(sns.kdeplot, fill=True, cmap='Blues', thresh=0.05, levels=8, alpha=0.8)

for i, ax_row in enumerate(g.axes):
    for j, ax in enumerate(ax_row):
        ax.set_xlim(PARAM_LO[j], PARAM_HI[j])
        if i != j:
            ax.set_ylim(PARAM_LO[i], PARAM_HI[i])
        if i == j:
            ax.axvline(true_theta[i], color='red', lw=1.5, ls='--', alpha=0.8)
        else:
            ax.scatter(true_theta[j], true_theta[i], marker='*', s=300, color='red',
                       edgecolors='black', zorder=10, linewidths=0.6)

g.figure.suptitle(
    rf'{star_label}:  log $g$={true_theta[0]:.2f},  $T_{{\rm eff}}$={true_theta[1]:.0f} K,'
    rf'  [Fe/H]={true_theta[2]:.2f},  [$\alpha$/M]={true_theta[3]:.2f}',
    y=1.01, fontsize=11,
)
plt.tight_layout()
savefig(f'{star_label}_training_pairplot.png')
plt.show()

# %% [markdown]
# ### Figure 2: XP Spectrum

# %%
xp_sampling_grid, xp_merge = load_xpmerge_from_xml()
xp_design_matrices         = load_xpsampling_from_xml()

_coeffs = x_obs[0].numpy()
_bprp   = {'bp': _coeffs[:55], 'rp': _coeffs[55:]}
_flux   = (_bprp['bp'].dot(xp_design_matrices['bp']) * xp_merge['bp']
         + _bprp['rp'].dot(xp_design_matrices['rp']) * xp_merge['rp'])

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(xp_sampling_grid, _flux / 1e-16, color='steelblue', lw=2)
ax.set_xlabel('Wavelength (nm)', fontsize=12)
ax.set_ylabel(r'Flux ($10^{-16}$ W nm$^{-1}$ m$^{-2}$)', fontsize=12)
ax.set_title(
    rf'{star_label}:  log $g$={true_theta[0]:.2f},  $T_{{\rm eff}}$={true_theta[1]:.0f} K,'
    rf'  [Fe/H]={true_theta[2]:.2f},  [$\alpha$/M]={true_theta[3]:.2f}',
    fontsize=11,
)
plt.tight_layout()
savefig(f'{star_label}_spectrum.png')
plt.show()

# %% [markdown]
# ### Figure 3: 1D Confidence Distributions

# %%
if INTERVAL_TYPE == 'oat':
    oat_ivs, oat_pvals, oat_grid = lf2i_model.oat_intervals(
        x=x_obs, point_estimates=fp, confidence_level=CONFIDENCE_LEVEL,
        grid_size=OAT_GRID_SIZE, return_confidence_curve=True,
        grid_bounds=oat_grid_bounds,
    )
    print(f'OAT intervals:\n{oat_ivs[0]}')
else:
    oat_ivs = oat_pvals = oat_grid = None

for d in range(PARAM_DIM):
    _pname = FEATURES[d].lower()
    if INTERVAL_TYPE == 'oat':
        plot_confidence_distributions_1D(
            all_pvalues=oat_pvals[:, d:d+1, :],
            grid_values=oat_grid[d],
            confidence_levels=[CONFIDENCE_LEVEL],
            point_estimates=[focal_point[d:d+1]],
            true_theta=true_theta[d] * np.ones((1, 1)),
            param_names=[PARAM_NAMES[d]],
            xlim=(float(PARAM_LO[d]), float(PARAM_HI[d])),
        )
    else:
        _lo_d = float(confidence_region[:, d].min())
        _hi_d = float(confidence_region[:, d].max())
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.barh(0, _hi_d - _lo_d, left=_lo_d, height=0.4, color='steelblue', alpha=0.6,
                label=f'{int(CONFIDENCE_LEVEL*100)}% projection')
        ax.scatter(focal_point[d], 0, marker='*', s=200, color='blue',
                   edgecolors='white', zorder=5, label='Focal point')
        ax.scatter(true_theta[d], 0, marker='*', s=200, color='red',
                   edgecolors='white', zorder=5, label='Truth')
        ax.set_xlabel(PARAM_NAMES[d], fontsize=12)
        ax.set_yticks([])
        ax.legend(fontsize=10)
        ax.set_xlim(float(PARAM_LO[d]), float(PARAM_HI[d]))
        ax.set_title(f'Projection interval — {PARAM_NAMES[d]}', fontsize=12)
        plt.tight_layout()
    savefig(f'{star_label}_1d_confidence_{_pname}.png')
    plt.show()

# %% [markdown]
# ### Figure 4: 1D Confidence Intervals Summary

# %%
hpd_ivs = np.stack([hpd_pts.min(axis=0), hpd_pts.max(axis=0)], axis=1)  # (PARAM_DIM, 2)

if INTERVAL_TYPE == 'oat':
    _lf2i_ivs = oat_ivs[0]
else:
    _lf2i_ivs = np.stack([confidence_region.min(axis=0), confidence_region.max(axis=0)], axis=1)

plot_parameter_intervals(
    param_dim=PARAM_DIM,
    point_estimates=[focal_point, posterior_mode],
    true_parameters=[true_theta, true_theta],
    interval_type='oat',
    oat_intervals=[_lf2i_ivs, hpd_ivs],
    param_names=PARAM_NAMES,
    region_names=[f'LF2I {INTERVAL_TYPE.upper()}', 'HPD'],
    colors=['steelblue', 'coral'],
    title=f'{star_label}: {int(CONFIDENCE_LEVEL*100)}% intervals',
    parameter_space_bounds=PARAM_BOUNDS,
)
savefig(f'{star_label}_intervals_combined.png')
plt.show()

# %% [markdown]
# ### Figure 5: OAT Confidence Region Pairplot

# %%
fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low']
    col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low']
    row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']

    if row == col:
        ax.plot(oat_grid[row], oat_pvals[0, row], color='steelblue')
        ax.axhline(1 - CONFIDENCE_LEVEL, color='k', linestyle='--', lw=1)
        ax.axvline(true_theta[row],  color='red',  linestyle='--', lw=1.5)
        ax.axvline(focal_point[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi)
    else:
        _pts = oat_2d_cache[(min(row, col), max(row, col))]
        ax.scatter(_pts[:, col], _pts[:, row], s=2, alpha=0.3, color='steelblue')
        ax.scatter(true_theta[col],  true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(focal_point[col], focal_point[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi)
        ax.set_ylim(row_lo, row_hi)

    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

axes[0, PARAM_DIM - 1].legend(handles=[
    Line2D([0], [0], marker='*', color='w', markerfacecolor='red',  markersize=10,
           markeredgecolor='black', label='Truth'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', markersize=10,
           markeredgecolor='black', label='Focal point'),
], fontsize=9, loc='upper right')

plt.tight_layout()
savefig(f'{star_label}_oat_pairplot_2d.png')
plt.show()

# %% [markdown]
# ### Figure 6: 1D Posterior Distributions

# %%
for d in range(PARAM_DIM):
    _pname = FEATURES[d].lower()
    plot_posterior_distributions_1D(
        posterior_estimator=posterior,
        observations=[x_obs[0]],
        credibility_levels=[CONFIDENCE_LEVEL],
        param_dim=d,
        point_estimates=[posterior_mode],
        true_theta=true_theta.reshape(1, -1),
        param_names=[PARAM_NAMES[d]],
        xlim=(float(PARAM_LO[d]), float(PARAM_HI[d])),
    )
    savefig(f'{star_label}_1d_hpd_{_pname}.png')
    plt.show()

# %% [markdown]
# ### Figure 7: HPD Posterior Pairplot

# %%
fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low']
    col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low']
    row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']

    if row == col:
        _xr = np.linspace(row_lo, row_hi, 500)
        _d  = gaussian_kde(hpd_pts[:, row])(_xr)
        _d /= _d.max()
        ax.fill_between(_xr, _d, alpha=0.3, color='coral')
        ax.plot(_xr, _d, color='coral', lw=1.5)
        ax.axvline(true_theta[row],     color='red',  linestyle='--', lw=1.5)
        ax.axvline(posterior_mode[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi)
        ax.set_ylim(0, 1.1)
    else:
        ax.scatter(hpd_pts[:, col], hpd_pts[:, row], s=2, alpha=0.3, color='coral')
        ax.scatter(true_theta[col],     true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(posterior_mode[col], posterior_mode[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi)
        ax.set_ylim(row_lo, row_hi)

    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

plt.tight_layout()
savefig(f'{star_label}_posterior_pairplot_hpd.png')
plt.show()

# %% [markdown]
# ### Figure 8: Combined Pairplot (Training + OAT Confidence + HPD Posterior)

# %%
_rng_bg = np.random.default_rng(SEED)
if TRAIN_BG_SUBSAMPLE and len(y_train_all) > TRAIN_BG_SUBSAMPLE:
    _bg_idx   = _rng_bg.choice(len(y_train_all), size=TRAIN_BG_SUBSAMPLE, replace=False)
    y_train_bg = y_train_all[_bg_idx]
else:
    y_train_bg = y_train_all

fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low']
    col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low']
    row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']

    if row == col:
        _xr = np.linspace(row_lo, row_hi, 500)
        _td = gaussian_kde(y_train_bg[:, row])(_xr);  _td /= _td.max()
        ax.fill_between(_xr, _td, alpha=0.2, color='grey')
        ax.plot(_xr, _td, color='grey', lw=1.0, alpha=0.6)
        _pd = gaussian_kde(hpd_pts[:, row])(_xr);     _pd /= _pd.max()
        ax.fill_between(_xr, _pd, alpha=0.3, color='coral')
        ax.plot(_xr, _pd, color='coral', lw=1.5)
        _on = oat_pvals[0, row] / oat_pvals[0, row].max()
        ax.plot(oat_grid[row], _on, color='steelblue', lw=1.5)
        ax.axvline(true_theta[row],     color='red',  linestyle='--', lw=1.5)
        ax.axvline(posterior_mode[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi)
        ax.set_ylim(0, 1.1)
    else:
        sns.kdeplot(x=y_train_bg[:, col], y=y_train_bg[:, row], ax=ax,
                    fill=True, cmap='Greys', thresh=0.01, levels=2, alpha=0.15)
        _pts = oat_2d_cache[(min(row, col), max(row, col))]
        ax.scatter(_pts[:, col],    _pts[:, row],    s=2, alpha=0.4, color='steelblue')
        ax.scatter(hpd_pts[:, col], hpd_pts[:, row], s=2, alpha=0.4, color='coral')
        ax.scatter(true_theta[col],     true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(posterior_mode[col], posterior_mode[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi)
        ax.set_ylim(row_lo, row_hi)

    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

axes[0, 0].legend(handles=[
    Line2D([0], [0], color='grey',      lw=2, label='Training data'),
    Line2D([0], [0], color='steelblue', lw=2, label='Confidence Region (Slice)'),
    Line2D([0], [0], color='coral',     lw=2, label='Posterior (Marginal)'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
           markersize=10, markeredgecolor='black', label='Truth'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='blue',
           markersize=10, markeredgecolor='black', label='Point Estimate (Mode)'),
], fontsize=8, loc='upper right')

savefig(f'{star_label}_combined_oat_posterior_train_pairplot.png')
plt.show()

# %% [markdown]
# ### Diagnostics: HPD Coverage Indicators

# %%
print('Computing HPD coverage indicators ...')
N_HPD_DIAG = 1_000   # diagnostic stars for HPD coverage (per setting)
N_HPD_SAMP = 2_000   # posterior samples per star

_rng_hpd = np.random.default_rng(SEED + 10)
_n_avail  = len(theta_diag_eval)
_hidx     = _rng_hpd.choice(_n_avail, size=min(N_HPD_DIAG, _n_avail), replace=False)
_th_hpd   = torch.tensor(theta_diag_eval[_hidx], dtype=torch.float32)
_x_hpd    = torch.tensor(x_diag_eval[_hidx],     dtype=torch.float32)

hpd_indicators = np.zeros(len(_hidx))
for _i in range(len(_hidx)):
    with torch.no_grad():
        _samp    = posterior.sample((N_HPD_SAMP,), x=_x_hpd[_i])
        _lp      = posterior.log_prob(_samp, x=_x_hpd[_i])
        _lp_true = posterior.log_prob(_th_hpd[_i:_i+1], x=_x_hpd[_i])
    _thresh = torch.topk(_lp, int(CONFIDENCE_LEVEL * N_HPD_SAMP)).values.min()
    hpd_indicators[_i] = 1 if float(_lp_true) >= float(_thresh) else 0

print(f'  HPD empirical coverage: {hpd_indicators.mean():.3f}  (nominal {CONFIDENCE_LEVEL:.2f})')

_, hpd_diag_params, hpd_mean_cov, _, _ = estimate_coverage_proba(
    indicators=hpd_indicators,
    parameters=_th_hpd.numpy(),
    estimator='cat-gb',
    estimator_kwargs={'iterations': 300, 'depth': 4},
    param_dim=PARAM_DIM,
)
print(f'  Coverage estimator fitted on {len(hpd_indicators)} stars')

# %% [markdown]
# ### Figure 9: Coverage per Parameter — LF2I vs HPD

# %%
fig, axes = plt.subplots(1, PARAM_DIM, figsize=(4 * PARAM_DIM, 4), sharey=True)
for d in range(PARAM_DIM):
    ax = axes[d]
    _si_l = np.argsort(diag_params[:, d])
    _si_h = np.argsort(hpd_diag_params[:, d])
    _ns_l = max(1, len(_si_l) // 60)
    _ns_h = max(1, len(_si_h) // 60)
    ax.plot(
        diag_params[_si_l, d],
        uniform_filter1d(mean_cov[_si_l], _ns_l),
        color='steelblue', lw=2, label='LF2I',
    )
    ax.plot(
        hpd_diag_params[_si_h, d],
        uniform_filter1d(hpd_mean_cov[_si_h], _ns_h),
        color='coral', lw=2, label='HPD',
    )
    ax.axhline(CONFIDENCE_LEVEL, color='k', ls='--', lw=1.5, label='Nominal')
    ax.set_xlim(float(PARAM_LO[d]), float(PARAM_HI[d]))
    ax.set_ylim(0, 1)
    ax.set_xlabel(PARAM_NAMES[d], fontsize=12)
    if d == 0:
        ax.set_ylabel('Coverage', fontsize=12)
        ax.legend(fontsize=9)
plt.suptitle(
    f'{int(CONFIDENCE_LEVEL*100)}% Coverage Diagnostics: LF2I vs HPD', fontsize=13
)
plt.tight_layout()
savefig('coverage_1d_lf2i_vs_hpd.png')
plt.show()

# %% [markdown]
# ### Figure 10: LF2I 2D Coverage Pairplot

# %%
_proba_lf2i = {
    f'{r}{c}': {'mean_proba': mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
_lf2i_cov_path = os.path.join(FIG_DIR, 'coverage_2d_pairplot_lf2i.png') if SAVE_FIGS else None
if _lf2i_cov_path:
    os.makedirs(os.path.dirname(_lf2i_cov_path), exist_ok=True)
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=diag_params,
    probabilities=_proba_lf2i,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[0, 100],
    params_labels=PARAM_NAMES,
    plot_title=f'LF2I {int(CONFIDENCE_LEVEL*100)}% Coverage',
    save_fig_path=_lf2i_cov_path,
)

# %% [markdown]
# ### Figure 11: HPD 2D Coverage Pairplot

# %%
_proba_hpd = {
    f'{r}{c}': {'mean_proba': hpd_mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
_hpd_cov_path = os.path.join(FIG_DIR, 'coverage_2d_pairplot_hpd.png') if SAVE_FIGS else None
if _hpd_cov_path:
    os.makedirs(os.path.dirname(_hpd_cov_path), exist_ok=True)
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=hpd_diag_params,
    probabilities=_proba_hpd,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[0, 100],
    params_labels=PARAM_NAMES,
    plot_title=f'HPD {int(CONFIDENCE_LEVEL*100)}% Coverage',
    save_fig_path=_hpd_cov_path,
)


# %% [markdown]
# ---
# # Setting 2: Selection Bias + Weighted CRPS

# %% [markdown]
# ### Settings

# %%
NPE_CKPT       = '../data/runs/selection_bias_v3/selection_bias_v3_npe.pkl'
CALIB_CKPT     = '../data/runs/selection_bias_v3/selection_bias_v3_calib.pkl'
INFERENCE_CKPT = '../data/runs/selection_bias_v3/selection_bias_v3_inference.pkl'
DIAG_CKPT      = '../data/runs/selection_bias_v3/selection_bias_v3_diag.pkl'
FIG_DIR        = '../results/figures/selection_bias_v3/results_update'

# %% [markdown]
# ### Load Pipeline Checkpoints

# %%
os.makedirs(FIG_DIR, exist_ok=True)

inf_ckpt  = load_ckpt(INFERENCE_CKPT)
diag_ckpt = load_ckpt(DIAG_CKPT)
cal_ckpt  = load_ckpt(CALIB_CKPT)
npe_ckpt  = load_ckpt(NPE_CKPT)

confidence_regions = inf_ckpt['confidence_regions']
hpd_regions        = inf_ckpt['hpd_regions']
theta_diag_10      = torch.tensor(inf_ckpt['theta_diag_10'], dtype=torch.float32)
x_diag_10          = torch.tensor(inf_ckpt['x_diag_10'],     dtype=torch.float32)
eval_grid          = torch.tensor(inf_ckpt['eval_grid'],      dtype=torch.float32)
diag_sample_idx    = inf_ckpt['diag_sample_idx']
N_STARS            = len(confidence_regions)

diag_params     = diag_ckpt['diag_params']
mean_cov        = diag_ckpt['mean_cov']
upper_cov       = diag_ckpt['upper_cov']
lower_cov       = diag_ckpt['lower_cov']
theta_diag_eval = diag_ckpt['theta_diag_eval']
x_diag_eval     = diag_ckpt['x_diag_eval']

calib_estimator = cal_ckpt['calib_estimator']
theta_calib     = torch.tensor(cal_ckpt['theta_calib'], dtype=torch.float32)
x_calib         = torch.tensor(cal_ckpt['x_calib'],     dtype=torch.float32)
ts_calib        = cal_ckpt['ts_calib']

_dev = torch.device(DEVICE)
if calib_estimator.beta_net_ is not None:
    calib_estimator.beta_net_.to(_dev)
calib_estimator.device = _dev

posterior   = npe_ckpt['posterior']
theta_train = npe_ckpt['theta_train']

ts = Posterior(poi_dim=PARAM_DIM, estimator=npe_ckpt['inference'], n_jobs=1)
ts.estimator = posterior
ts._estimator_trained['posterior'] = True

lf2i_model = LF2I(test_statistic=ts)
calib_key  = f'{CONFIDENCE_LEVEL:.2f}'
lf2i_model.calibration_model[calib_key] = calib_estimator
lf2i_model.parameters_calib      = theta_calib
lf2i_model.samples_calib         = x_calib
lf2i_model.test_statistics_calib = ts_calib
lf2i_model.recalibrate_p_values  = False

# %% [markdown]
# ### Selected Star

# %%
if USE_GAIA_TARGET:
    _ridx      = int(np.where(raw['GAIAEDR3_SOURCE_ID'] == TARGET_GAIA_ID)[0][0])
    _srow      = raw[_ridx]
    x_obs      = torch.tensor(np.array(_srow['coeffs'], dtype=np.float32)).unsqueeze(0)
    true_theta = np.array([float(_srow[f]) for f in FEATURES], dtype=np.float32)
    star_label = f'gaia{TARGET_GAIA_ID}'
else:
    si         = STAR_IDX
    x_obs      = x_diag_10[si:si+1]
    true_theta = theta_diag_10[si].numpy()
    star_label = f'star_{si+1:02d}'

print('Selected star:')
for name, val in zip(PARAM_NAMES, true_theta):
    print(f'  {name}: {val:.4f}')

print('\nComputing focal point ...')
cr_list, fp = lf2i_model.inference(
    x=x_obs, evaluation_grid=eval_grid, confidence_level=CONFIDENCE_LEVEL,
    calibration_method='p-values', calibration_model=lf2i_model.calibration_model,
    return_point_estimate=True, verbose=False,
)
confidence_region = cr_list[0]
focal_point       = fp[0]
posterior_mode    = focal_point.copy()

print('Computing HPD region (posterior samples) ...')
N_POST_SAMPLES = 10_000
with torch.no_grad():
    _samp = posterior.sample((N_POST_SAMPLES,), x=x_obs[0])
    _lp   = posterior.log_prob(_samp, x=x_obs[0])
_k         = int(CONFIDENCE_LEVEL * N_POST_SAMPLES)
_threshold = torch.topk(_lp, _k).values.min()
hpd_pts    = _samp[_lp >= _threshold].numpy()
print(f'  HPD pts: {len(hpd_pts):,}')

print(f'Computing OAT intervals (grid_size={OAT_GRID_SIZE}) ...')
oat_ivs, oat_pvals, oat_grid = lf2i_model.oat_intervals(
    x=x_obs, point_estimates=fp, confidence_level=CONFIDENCE_LEVEL,
    grid_size=OAT_GRID_SIZE, return_confidence_curve=True,
    grid_bounds=oat_grid_bounds,
)

print(f'Computing OAT 2D slices (grid_size={OAT_GRID_SIZE_2D}) ...')
oat_2d_cache = {}
for r, c in itertools.combinations(range(PARAM_DIM), 2):
    _acc, _, _ = lf2i_model.oat_intervals(
        x=x_obs, point_estimates=fp, confidence_level=CONFIDENCE_LEVEL,
        grid_size=OAT_GRID_SIZE_2D, slice_dims=[r, c], return_confidence_curve=True,
        grid_bounds=oat_grid_bounds,
    )
    oat_2d_cache[(r, c)] = _acc[0]
    print(f'  ({PARAM_NAMES[r]}, {PARAM_NAMES[c]}): {_acc[0].shape[0]} pts')

print(f'\nFocal : {focal_point}')
print(f'True  : {true_theta}')

# %% [markdown]
# ### Figure 1: Distribution of Training Data

# %%
if TRAIN_PLOT_SUBSAMPLE and len(y_train_all) > TRAIN_PLOT_SUBSAMPLE:
    _rng  = np.random.default_rng(SEED)
    _idx  = _rng.choice(len(y_train_all), TRAIN_PLOT_SUBSAMPLE, replace=False)
    y_plot = y_train_all[_idx]
else:
    y_plot = y_train_all
df_train = pd.DataFrame(y_plot, columns=PARAM_NAMES)

g = sns.PairGrid(df_train, diag_sharey=False)
g.map_diag(sns.kdeplot, fill=True, color='steelblue', alpha=0.6)
g.map_upper(sns.kdeplot, fill=True, cmap='Blues', thresh=0.05, levels=8, alpha=0.8)
g.map_lower(sns.kdeplot, fill=True, cmap='Blues', thresh=0.05, levels=8, alpha=0.8)

for i, ax_row in enumerate(g.axes):
    for j, ax in enumerate(ax_row):
        ax.set_xlim(PARAM_LO[j], PARAM_HI[j])
        if i != j:
            ax.set_ylim(PARAM_LO[i], PARAM_HI[i])
        if i == j:
            ax.axvline(true_theta[i], color='red', lw=1.5, ls='--', alpha=0.8)
        else:
            ax.scatter(true_theta[j], true_theta[i], marker='*', s=300, color='red',
                       edgecolors='black', zorder=10, linewidths=0.6)

g.figure.suptitle(
    rf'{star_label}:  log $g$={true_theta[0]:.2f},  $T_{{\rm eff}}$={true_theta[1]:.0f} K,'
    rf'  [Fe/H]={true_theta[2]:.2f},  [$\alpha$/M]={true_theta[3]:.2f}',
    y=1.01, fontsize=11,
)
plt.tight_layout()
savefig(f'{star_label}_training_pairplot.png')
plt.show()

# %% [markdown]
# ### Figure 2: XP Spectrum

# %%
_coeffs = x_obs[0].numpy()
_bprp   = {'bp': _coeffs[:55], 'rp': _coeffs[55:]}
_flux   = (_bprp['bp'].dot(xp_design_matrices['bp']) * xp_merge['bp']
         + _bprp['rp'].dot(xp_design_matrices['rp']) * xp_merge['rp'])

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(xp_sampling_grid, _flux / 1e-16, color='steelblue', lw=2)
ax.set_xlabel('Wavelength (nm)', fontsize=12)
ax.set_ylabel(r'Flux ($10^{-16}$ W nm$^{-1}$ m$^{-2}$)', fontsize=12)
ax.set_title(
    rf'{star_label}:  log $g$={true_theta[0]:.2f},  $T_{{\rm eff}}$={true_theta[1]:.0f} K,'
    rf'  [Fe/H]={true_theta[2]:.2f},  [$\alpha$/M]={true_theta[3]:.2f}',
    fontsize=11,
)
plt.tight_layout()
savefig(f'{star_label}_spectrum.png')
plt.show()

# %% [markdown]
# ### Figure 3: 1D Confidence Distributions

# %%
for d in range(PARAM_DIM):
    _pname = FEATURES[d].lower()
    if INTERVAL_TYPE == 'oat':
        plot_confidence_distributions_1D(
            all_pvalues=oat_pvals[:, d:d+1, :],
            grid_values=oat_grid[d],
            confidence_levels=[CONFIDENCE_LEVEL],
            point_estimates=[focal_point[d:d+1]],
            true_theta=true_theta[d] * np.ones((1, 1)),
            param_names=[PARAM_NAMES[d]],
            xlim=(float(PARAM_LO[d]), float(PARAM_HI[d])),
        )
    else:
        _lo_d = float(confidence_region[:, d].min())
        _hi_d = float(confidence_region[:, d].max())
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.barh(0, _hi_d - _lo_d, left=_lo_d, height=0.4, color='steelblue', alpha=0.6,
                label=f'{int(CONFIDENCE_LEVEL*100)}% projection')
        ax.scatter(focal_point[d], 0, marker='*', s=200, color='blue',
                   edgecolors='white', zorder=5, label='Focal point')
        ax.scatter(true_theta[d], 0, marker='*', s=200, color='red',
                   edgecolors='white', zorder=5, label='Truth')
        ax.set_xlabel(PARAM_NAMES[d], fontsize=12);  ax.set_yticks([])
        ax.legend(fontsize=10)
        ax.set_xlim(float(PARAM_LO[d]), float(PARAM_HI[d]))
        ax.set_title(f'Projection interval — {PARAM_NAMES[d]}', fontsize=12)
        plt.tight_layout()
    savefig(f'{star_label}_1d_confidence_{_pname}.png')
    plt.show()

# %% [markdown]
# ### Figure 4: 1D Confidence Intervals Summary

# %%
hpd_ivs = np.stack([hpd_pts.min(axis=0), hpd_pts.max(axis=0)], axis=1)  # (PARAM_DIM, 2)

if INTERVAL_TYPE == 'oat':
    _lf2i_ivs = oat_ivs[0]
else:
    _lf2i_ivs = np.stack([confidence_region.min(axis=0), confidence_region.max(axis=0)], axis=1)

plot_parameter_intervals(
    param_dim=PARAM_DIM,
    point_estimates=[focal_point, posterior_mode],
    true_parameters=[true_theta, true_theta],
    interval_type='oat',
    oat_intervals=[_lf2i_ivs, hpd_ivs],
    param_names=PARAM_NAMES,
    region_names=[f'LF2I {INTERVAL_TYPE.upper()}', 'HPD'],
    colors=['steelblue', 'coral'],
    title=f'{star_label}: {int(CONFIDENCE_LEVEL*100)}% intervals',
    parameter_space_bounds=PARAM_BOUNDS,
)
savefig(f'{star_label}_intervals_combined.png')
plt.show()

# %% [markdown]
# ### Figure 5: OAT Confidence Region Pairplot

# %%
fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low'];  col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low'];  row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']
    if row == col:
        ax.plot(oat_grid[row], oat_pvals[0, row], color='steelblue')
        ax.axhline(1 - CONFIDENCE_LEVEL, color='k', linestyle='--', lw=1)
        ax.axvline(true_theta[row],  color='red',  linestyle='--', lw=1.5)
        ax.axvline(focal_point[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi)
    else:
        _pts = oat_2d_cache[(min(row, col), max(row, col))]
        ax.scatter(_pts[:, col], _pts[:, row], s=2, alpha=0.3, color='steelblue')
        ax.scatter(true_theta[col],  true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(focal_point[col], focal_point[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi);  ax.set_ylim(row_lo, row_hi)
    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

axes[0, PARAM_DIM - 1].legend(handles=[
    Line2D([0], [0], marker='*', color='w', markerfacecolor='red',  markersize=10,
           markeredgecolor='black', label='Truth'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', markersize=10,
           markeredgecolor='black', label='Focal point'),
], fontsize=9, loc='upper right')
plt.tight_layout()
savefig(f'{star_label}_oat_pairplot_2d.png')
plt.show()

# %% [markdown]
# ### Figure 6: 1D Posterior Distributions

# %%
for d in range(PARAM_DIM):
    _pname = FEATURES[d].lower()
    plot_posterior_distributions_1D(
        posterior_estimator=posterior, observations=[x_obs[0]],
        credibility_levels=[CONFIDENCE_LEVEL], param_dim=d,
        point_estimates=[posterior_mode], true_theta=true_theta.reshape(1, -1),
        param_names=[PARAM_NAMES[d]], xlim=(float(PARAM_LO[d]), float(PARAM_HI[d])),
    )
    savefig(f'{star_label}_1d_hpd_{_pname}.png')
    plt.show()

# %% [markdown]
# ### Figure 7: HPD Posterior Pairplot

# %%
fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low'];  col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low'];  row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']
    if row == col:
        _xr = np.linspace(row_lo, row_hi, 500)
        _d  = gaussian_kde(hpd_pts[:, row])(_xr);  _d /= _d.max()
        ax.fill_between(_xr, _d, alpha=0.3, color='coral')
        ax.plot(_xr, _d, color='coral', lw=1.5)
        ax.axvline(true_theta[row],     color='red',  linestyle='--', lw=1.5)
        ax.axvline(posterior_mode[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi);  ax.set_ylim(0, 1.1)
    else:
        ax.scatter(hpd_pts[:, col], hpd_pts[:, row], s=2, alpha=0.3, color='coral')
        ax.scatter(true_theta[col],     true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(posterior_mode[col], posterior_mode[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi);  ax.set_ylim(row_lo, row_hi)
    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

plt.tight_layout()
savefig(f'{star_label}_posterior_pairplot_hpd.png')
plt.show()

# %% [markdown]
# ### Figure 8: Combined Pairplot

# %%
_rng_bg = np.random.default_rng(SEED)
if TRAIN_BG_SUBSAMPLE and len(y_train_all) > TRAIN_BG_SUBSAMPLE:
    y_train_bg = y_train_all[_rng_bg.choice(len(y_train_all), size=TRAIN_BG_SUBSAMPLE, replace=False)]
else:
    y_train_bg = y_train_all

fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low'];  col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low'];  row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']
    if row == col:
        _xr = np.linspace(row_lo, row_hi, 500)
        _td = gaussian_kde(y_train_bg[:, row])(_xr);  _td /= _td.max()
        ax.fill_between(_xr, _td, alpha=0.2, color='grey')
        ax.plot(_xr, _td, color='grey', lw=1.0, alpha=0.6)
        _pd = gaussian_kde(hpd_pts[:, row])(_xr);     _pd /= _pd.max()
        ax.fill_between(_xr, _pd, alpha=0.3, color='coral')
        ax.plot(_xr, _pd, color='coral', lw=1.5)
        _on = oat_pvals[0, row] / oat_pvals[0, row].max()
        ax.plot(oat_grid[row], _on, color='steelblue', lw=1.5)
        ax.axvline(true_theta[row],     color='red',  linestyle='--', lw=1.5)
        ax.axvline(posterior_mode[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi);  ax.set_ylim(0, 1.1)
    else:
        sns.kdeplot(x=y_train_bg[:, col], y=y_train_bg[:, row], ax=ax,
                    fill=True, cmap='Greys', thresh=0.01, levels=2, alpha=0.15)
        _pts = oat_2d_cache[(min(row, col), max(row, col))]
        ax.scatter(_pts[:, col],    _pts[:, row],    s=2, alpha=0.4, color='steelblue')
        ax.scatter(hpd_pts[:, col], hpd_pts[:, row], s=2, alpha=0.4, color='coral')
        ax.scatter(true_theta[col],     true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(posterior_mode[col], posterior_mode[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi);  ax.set_ylim(row_lo, row_hi)
    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

axes[0, 0].legend(handles=[
    Line2D([0], [0], color='grey',      lw=2, label='Training data'),
    Line2D([0], [0], color='steelblue', lw=2, label='Confidence Region (Slice)'),
    Line2D([0], [0], color='coral',     lw=2, label='Posterior (Marginal)'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
           markersize=10, markeredgecolor='black', label='Truth'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='blue',
           markersize=10, markeredgecolor='black', label='Point Estimate (Mode)'),
], fontsize=8, loc='upper right')
savefig(f'{star_label}_combined_oat_posterior_train_pairplot.png')
plt.show()

# %% [markdown]
# ### Diagnostics: HPD Coverage Indicators

# %%
print('Computing HPD coverage indicators ...')
N_HPD_DIAG = 1_000   # diagnostic stars for HPD coverage (per setting)
N_HPD_SAMP = 2_000   # posterior samples per star

_rng_hpd = np.random.default_rng(SEED + 10)
_n_avail  = len(theta_diag_eval)
_hidx     = _rng_hpd.choice(_n_avail, size=min(N_HPD_DIAG, _n_avail), replace=False)
_th_hpd   = torch.tensor(theta_diag_eval[_hidx], dtype=torch.float32)
_x_hpd    = torch.tensor(x_diag_eval[_hidx],     dtype=torch.float32)

hpd_indicators = np.zeros(len(_hidx))
for _i in range(len(_hidx)):
    with torch.no_grad():
        _samp    = posterior.sample((N_HPD_SAMP,), x=_x_hpd[_i])
        _lp      = posterior.log_prob(_samp, x=_x_hpd[_i])
        _lp_true = posterior.log_prob(_th_hpd[_i:_i+1], x=_x_hpd[_i])
    _thresh = torch.topk(_lp, int(CONFIDENCE_LEVEL * N_HPD_SAMP)).values.min()
    hpd_indicators[_i] = 1 if float(_lp_true) >= float(_thresh) else 0

print(f'  HPD empirical coverage: {hpd_indicators.mean():.3f}  (nominal {CONFIDENCE_LEVEL:.2f})')

_, hpd_diag_params, hpd_mean_cov, _, _ = estimate_coverage_proba(
    indicators=hpd_indicators,
    parameters=_th_hpd.numpy(),
    estimator='cat-gb',
    estimator_kwargs={'iterations': 300, 'depth': 4},
    param_dim=PARAM_DIM,
)
print(f'  Coverage estimator fitted on {len(hpd_indicators)} stars')

# %% [markdown]
# ### Figure 9: Coverage per Parameter — LF2I vs HPD

# %%
fig, axes = plt.subplots(1, PARAM_DIM, figsize=(4 * PARAM_DIM, 4), sharey=True)
for d in range(PARAM_DIM):
    ax = axes[d]
    _si_l = np.argsort(diag_params[:, d])
    _si_h = np.argsort(hpd_diag_params[:, d])
    _ns_l = max(1, len(_si_l) // 60)
    _ns_h = max(1, len(_si_h) // 60)
    ax.plot(
        diag_params[_si_l, d],
        uniform_filter1d(mean_cov[_si_l], _ns_l),
        color='steelblue', lw=2, label='LF2I',
    )
    ax.plot(
        hpd_diag_params[_si_h, d],
        uniform_filter1d(hpd_mean_cov[_si_h], _ns_h),
        color='coral', lw=2, label='HPD',
    )
    ax.axhline(CONFIDENCE_LEVEL, color='k', ls='--', lw=1.5, label='Nominal')
    ax.set_xlim(float(PARAM_LO[d]), float(PARAM_HI[d]))
    ax.set_ylim(0, 1)
    ax.set_xlabel(PARAM_NAMES[d], fontsize=12)
    if d == 0:
        ax.set_ylabel('Coverage', fontsize=12)
        ax.legend(fontsize=9)
plt.suptitle(
    f'{int(CONFIDENCE_LEVEL*100)}% Coverage Diagnostics: LF2I vs HPD', fontsize=13
)
plt.tight_layout()
savefig('coverage_1d_lf2i_vs_hpd.png')
plt.show()

# %% [markdown]
# ### Figure 10: LF2I 2D Coverage Pairplot

# %%
_proba_lf2i = {
    f'{r}{c}': {'mean_proba': mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
_lf2i_cov_path = os.path.join(FIG_DIR, 'coverage_2d_pairplot_lf2i.png') if SAVE_FIGS else None
if _lf2i_cov_path:
    os.makedirs(os.path.dirname(_lf2i_cov_path), exist_ok=True)
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=diag_params,
    probabilities=_proba_lf2i,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[0, 100],
    params_labels=PARAM_NAMES,
    plot_title=f'LF2I {int(CONFIDENCE_LEVEL*100)}% Coverage',
    save_fig_path=_lf2i_cov_path,
)

# %% [markdown]
# ### Figure 11: HPD 2D Coverage Pairplot

# %%
_proba_hpd = {
    f'{r}{c}': {'mean_proba': hpd_mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
_hpd_cov_path = os.path.join(FIG_DIR, 'coverage_2d_pairplot_hpd.png') if SAVE_FIGS else None
if _hpd_cov_path:
    os.makedirs(os.path.dirname(_hpd_cov_path), exist_ok=True)
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=hpd_diag_params,
    probabilities=_proba_hpd,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[0, 100],
    params_labels=PARAM_NAMES,
    plot_title=f'HPD {int(CONFIDENCE_LEVEL*100)}% Coverage',
    save_fig_path=_hpd_cov_path,
)


# %% [markdown]
# ---
# # Setting 3: No Selection Bias + Brier Score

# %% [markdown]
# ### Settings

# %%
NPE_CKPT       = '../data/runs/no_selection_bias_v4/no_selection_bias_v4_npe.pkl'
CALIB_CKPT     = '../data/runs/no_selection_bias_v4/no_selection_bias_v4_calib.pkl'
INFERENCE_CKPT = '../data/runs/no_selection_bias_v4/no_selection_bias_v4_inference.pkl'
DIAG_CKPT      = '../data/runs/no_selection_bias_v4/no_selection_bias_v4_diag.pkl'
FIG_DIR        = '../results/figures/no_selection_bias_v4/results_update'

# %% [markdown]
# ### Load Pipeline Checkpoints

# %%
os.makedirs(FIG_DIR, exist_ok=True)

inf_ckpt  = load_ckpt(INFERENCE_CKPT)
diag_ckpt = load_ckpt(DIAG_CKPT)
cal_ckpt  = load_ckpt(CALIB_CKPT)
npe_ckpt  = load_ckpt(NPE_CKPT)

confidence_regions = inf_ckpt['confidence_regions']
hpd_regions        = inf_ckpt['hpd_regions']
theta_diag_10      = torch.tensor(inf_ckpt['theta_diag_10'], dtype=torch.float32)
x_diag_10          = torch.tensor(inf_ckpt['x_diag_10'],     dtype=torch.float32)
eval_grid          = torch.tensor(inf_ckpt['eval_grid'],      dtype=torch.float32)
diag_sample_idx    = inf_ckpt['diag_sample_idx']
N_STARS            = len(confidence_regions)

diag_params     = diag_ckpt['diag_params']
mean_cov        = diag_ckpt['mean_cov']
upper_cov       = diag_ckpt['upper_cov']
lower_cov       = diag_ckpt['lower_cov']
theta_diag_eval = diag_ckpt['theta_diag_eval']
x_diag_eval     = diag_ckpt['x_diag_eval']

calib_estimator = cal_ckpt['calib_estimator']
theta_calib     = torch.tensor(cal_ckpt['theta_calib'], dtype=torch.float32)
x_calib         = torch.tensor(cal_ckpt['x_calib'],     dtype=torch.float32)
ts_calib        = cal_ckpt['ts_calib']

_dev = torch.device(DEVICE)
if calib_estimator.beta_net_ is not None:
    calib_estimator.beta_net_.to(_dev)
calib_estimator.device = _dev

posterior   = npe_ckpt['posterior']
theta_train = npe_ckpt['theta_train']

ts = Posterior(poi_dim=PARAM_DIM, estimator=npe_ckpt['inference'], n_jobs=1)
ts.estimator = posterior
ts._estimator_trained['posterior'] = True

lf2i_model = LF2I(test_statistic=ts)
calib_key  = f'{CONFIDENCE_LEVEL:.2f}'
lf2i_model.calibration_model[calib_key] = calib_estimator
lf2i_model.parameters_calib      = theta_calib
lf2i_model.samples_calib         = x_calib
lf2i_model.test_statistics_calib = ts_calib
lf2i_model.recalibrate_p_values  = False

# %% [markdown]
# ### Selected Star

# %%
if USE_GAIA_TARGET:
    _ridx      = int(np.where(raw['GAIAEDR3_SOURCE_ID'] == TARGET_GAIA_ID)[0][0])
    _srow      = raw[_ridx]
    x_obs      = torch.tensor(np.array(_srow['coeffs'], dtype=np.float32)).unsqueeze(0)
    true_theta = np.array([float(_srow[f]) for f in FEATURES], dtype=np.float32)
    star_label = f'gaia{TARGET_GAIA_ID}'
else:
    si         = STAR_IDX
    x_obs      = x_diag_10[si:si+1]
    true_theta = theta_diag_10[si].numpy()
    star_label = f'star_{si+1:02d}'

print('Selected star:')
for name, val in zip(PARAM_NAMES, true_theta):
    print(f'  {name}: {val:.4f}')

print('\nComputing focal point ...')
cr_list, fp = lf2i_model.inference(
    x=x_obs, evaluation_grid=eval_grid, confidence_level=CONFIDENCE_LEVEL,
    calibration_method='p-values', calibration_model=lf2i_model.calibration_model,
    return_point_estimate=True, verbose=False,
)
confidence_region = cr_list[0]
focal_point       = fp[0]
posterior_mode    = focal_point.copy()

print('Computing HPD region (posterior samples) ...')
N_POST_SAMPLES = 10_000
with torch.no_grad():
    _samp = posterior.sample((N_POST_SAMPLES,), x=x_obs[0])
    _lp   = posterior.log_prob(_samp, x=x_obs[0])
_k         = int(CONFIDENCE_LEVEL * N_POST_SAMPLES)
_threshold = torch.topk(_lp, _k).values.min()
hpd_pts    = _samp[_lp >= _threshold].numpy()
print(f'  HPD pts: {len(hpd_pts):,}')

print(f'Computing OAT intervals (grid_size={OAT_GRID_SIZE}) ...')
oat_ivs, oat_pvals, oat_grid = lf2i_model.oat_intervals(
    x=x_obs, point_estimates=fp, confidence_level=CONFIDENCE_LEVEL,
    grid_size=OAT_GRID_SIZE, return_confidence_curve=True,
    grid_bounds=oat_grid_bounds,
)

print(f'Computing OAT 2D slices (grid_size={OAT_GRID_SIZE_2D}) ...')
oat_2d_cache = {}
for r, c in itertools.combinations(range(PARAM_DIM), 2):
    _acc, _, _ = lf2i_model.oat_intervals(
        x=x_obs, point_estimates=fp, confidence_level=CONFIDENCE_LEVEL,
        grid_size=OAT_GRID_SIZE_2D, slice_dims=[r, c], return_confidence_curve=True,
        grid_bounds=oat_grid_bounds,
    )
    oat_2d_cache[(r, c)] = _acc[0]
    print(f'  ({PARAM_NAMES[r]}, {PARAM_NAMES[c]}): {_acc[0].shape[0]} pts')

print(f'\nFocal : {focal_point}')
print(f'True  : {true_theta}')

# %% [markdown]
# ### Figure 1: Distribution of Training Data

# %%
if TRAIN_PLOT_SUBSAMPLE and len(y_train_all) > TRAIN_PLOT_SUBSAMPLE:
    _rng  = np.random.default_rng(SEED)
    _idx  = _rng.choice(len(y_train_all), TRAIN_PLOT_SUBSAMPLE, replace=False)
    y_plot = y_train_all[_idx]
else:
    y_plot = y_train_all
df_train = pd.DataFrame(y_plot, columns=PARAM_NAMES)

g = sns.PairGrid(df_train, diag_sharey=False)
g.map_diag(sns.kdeplot, fill=True, color='steelblue', alpha=0.6)
g.map_upper(sns.kdeplot, fill=True, cmap='Blues', thresh=0.05, levels=8, alpha=0.8)
g.map_lower(sns.kdeplot, fill=True, cmap='Blues', thresh=0.05, levels=8, alpha=0.8)

for i, ax_row in enumerate(g.axes):
    for j, ax in enumerate(ax_row):
        ax.set_xlim(PARAM_LO[j], PARAM_HI[j])
        if i != j:
            ax.set_ylim(PARAM_LO[i], PARAM_HI[i])
        if i == j:
            ax.axvline(true_theta[i], color='red', lw=1.5, ls='--', alpha=0.8)
        else:
            ax.scatter(true_theta[j], true_theta[i], marker='*', s=300, color='red',
                       edgecolors='black', zorder=10, linewidths=0.6)

g.figure.suptitle(
    rf'{star_label}:  log $g$={true_theta[0]:.2f},  $T_{{\rm eff}}$={true_theta[1]:.0f} K,'
    rf'  [Fe/H]={true_theta[2]:.2f},  [$\alpha$/M]={true_theta[3]:.2f}',
    y=1.01, fontsize=11,
)
plt.tight_layout()
savefig(f'{star_label}_training_pairplot.png')
plt.show()

# %% [markdown]
# ### Figure 2: XP Spectrum

# %%
_coeffs = x_obs[0].numpy()
_bprp   = {'bp': _coeffs[:55], 'rp': _coeffs[55:]}
_flux   = (_bprp['bp'].dot(xp_design_matrices['bp']) * xp_merge['bp']
         + _bprp['rp'].dot(xp_design_matrices['rp']) * xp_merge['rp'])

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(xp_sampling_grid, _flux / 1e-16, color='steelblue', lw=2)
ax.set_xlabel('Wavelength (nm)', fontsize=12)
ax.set_ylabel(r'Flux ($10^{-16}$ W nm$^{-1}$ m$^{-2}$)', fontsize=12)
ax.set_title(
    rf'{star_label}:  log $g$={true_theta[0]:.2f},  $T_{{\rm eff}}$={true_theta[1]:.0f} K,'
    rf'  [Fe/H]={true_theta[2]:.2f},  [$\alpha$/M]={true_theta[3]:.2f}',
    fontsize=11,
)
plt.tight_layout()
savefig(f'{star_label}_spectrum.png')
plt.show()

# %% [markdown]
# ### Figure 3: 1D Confidence Distributions

# %%
for d in range(PARAM_DIM):
    _pname = FEATURES[d].lower()
    if INTERVAL_TYPE == 'oat':
        plot_confidence_distributions_1D(
            all_pvalues=oat_pvals[:, d:d+1, :], grid_values=oat_grid[d],
            confidence_levels=[CONFIDENCE_LEVEL], point_estimates=[focal_point[d:d+1]],
            true_theta=true_theta[d] * np.ones((1, 1)), param_names=[PARAM_NAMES[d]],
            xlim=(float(PARAM_LO[d]), float(PARAM_HI[d])),
        )
    else:
        _lo_d = float(confidence_region[:, d].min())
        _hi_d = float(confidence_region[:, d].max())
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.barh(0, _hi_d - _lo_d, left=_lo_d, height=0.4, color='steelblue', alpha=0.6,
                label=f'{int(CONFIDENCE_LEVEL*100)}% projection')
        ax.scatter(focal_point[d], 0, marker='*', s=200, color='blue',
                   edgecolors='white', zorder=5, label='Focal point')
        ax.scatter(true_theta[d], 0, marker='*', s=200, color='red',
                   edgecolors='white', zorder=5, label='Truth')
        ax.set_xlabel(PARAM_NAMES[d], fontsize=12);  ax.set_yticks([])
        ax.legend(fontsize=10)
        ax.set_xlim(float(PARAM_LO[d]), float(PARAM_HI[d]))
        ax.set_title(f'Projection interval — {PARAM_NAMES[d]}', fontsize=12)
        plt.tight_layout()
    savefig(f'{star_label}_1d_confidence_{_pname}.png')
    plt.show()

# %% [markdown]
# ### Figure 4: 1D Confidence Intervals Summary

# %%
hpd_ivs = np.stack([hpd_pts.min(axis=0), hpd_pts.max(axis=0)], axis=1)  # (PARAM_DIM, 2)

if INTERVAL_TYPE == 'oat':
    _lf2i_ivs = oat_ivs[0]
else:
    _lf2i_ivs = np.stack([confidence_region.min(axis=0), confidence_region.max(axis=0)], axis=1)

plot_parameter_intervals(
    param_dim=PARAM_DIM,
    point_estimates=[focal_point, posterior_mode],
    true_parameters=[true_theta, true_theta],
    interval_type='oat',
    oat_intervals=[_lf2i_ivs, hpd_ivs],
    param_names=PARAM_NAMES,
    region_names=[f'LF2I {INTERVAL_TYPE.upper()}', 'HPD'],
    colors=['steelblue', 'coral'],
    title=f'{star_label}: {int(CONFIDENCE_LEVEL*100)}% intervals',
    parameter_space_bounds=PARAM_BOUNDS,
)
savefig(f'{star_label}_intervals_combined.png')
plt.show()

# %% [markdown]
# ### Figure 5: OAT Confidence Region Pairplot

# %%
fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low'];  col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low'];  row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']
    if row == col:
        ax.plot(oat_grid[row], oat_pvals[0, row], color='steelblue')
        ax.axhline(1 - CONFIDENCE_LEVEL, color='k', linestyle='--', lw=1)
        ax.axvline(true_theta[row],  color='red',  linestyle='--', lw=1.5)
        ax.axvline(focal_point[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi)
    else:
        _pts = oat_2d_cache[(min(row, col), max(row, col))]
        ax.scatter(_pts[:, col], _pts[:, row], s=2, alpha=0.3, color='steelblue')
        ax.scatter(true_theta[col],  true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(focal_point[col], focal_point[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi);  ax.set_ylim(row_lo, row_hi)
    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

axes[0, PARAM_DIM - 1].legend(handles=[
    Line2D([0], [0], marker='*', color='w', markerfacecolor='red',  markersize=10,
           markeredgecolor='black', label='Truth'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', markersize=10,
           markeredgecolor='black', label='Focal point'),
], fontsize=9, loc='upper right')
plt.tight_layout()
savefig(f'{star_label}_oat_pairplot_2d.png')
plt.show()

# %% [markdown]
# ### Figure 6: 1D Posterior Distributions

# %%
for d in range(PARAM_DIM):
    _pname = FEATURES[d].lower()
    plot_posterior_distributions_1D(
        posterior_estimator=posterior, observations=[x_obs[0]],
        credibility_levels=[CONFIDENCE_LEVEL], param_dim=d,
        point_estimates=[posterior_mode], true_theta=true_theta.reshape(1, -1),
        param_names=[PARAM_NAMES[d]], xlim=(float(PARAM_LO[d]), float(PARAM_HI[d])),
    )
    savefig(f'{star_label}_1d_hpd_{_pname}.png')
    plt.show()

# %% [markdown]
# ### Figure 7: HPD Posterior Pairplot

# %%
fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low'];  col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low'];  row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']
    if row == col:
        _xr = np.linspace(row_lo, row_hi, 500)
        _d  = gaussian_kde(hpd_pts[:, row])(_xr);  _d /= _d.max()
        ax.fill_between(_xr, _d, alpha=0.3, color='coral')
        ax.plot(_xr, _d, color='coral', lw=1.5)
        ax.axvline(true_theta[row],     color='red',  linestyle='--', lw=1.5)
        ax.axvline(posterior_mode[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi);  ax.set_ylim(0, 1.1)
    else:
        ax.scatter(hpd_pts[:, col], hpd_pts[:, row], s=2, alpha=0.3, color='coral')
        ax.scatter(true_theta[col],     true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(posterior_mode[col], posterior_mode[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi);  ax.set_ylim(row_lo, row_hi)
    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

plt.tight_layout()
savefig(f'{star_label}_posterior_pairplot_hpd.png')
plt.show()

# %% [markdown]
# ### Figure 8: Combined Pairplot

# %%
_rng_bg = np.random.default_rng(SEED)
if TRAIN_BG_SUBSAMPLE and len(y_train_all) > TRAIN_BG_SUBSAMPLE:
    y_train_bg = y_train_all[_rng_bg.choice(len(y_train_all), size=TRAIN_BG_SUBSAMPLE, replace=False)]
else:
    y_train_bg = y_train_all

fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low'];  col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low'];  row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']
    if row == col:
        _xr = np.linspace(row_lo, row_hi, 500)
        _td = gaussian_kde(y_train_bg[:, row])(_xr);  _td /= _td.max()
        ax.fill_between(_xr, _td, alpha=0.2, color='grey')
        ax.plot(_xr, _td, color='grey', lw=1.0, alpha=0.6)
        _pd = gaussian_kde(hpd_pts[:, row])(_xr);     _pd /= _pd.max()
        ax.fill_between(_xr, _pd, alpha=0.3, color='coral')
        ax.plot(_xr, _pd, color='coral', lw=1.5)
        _on = oat_pvals[0, row] / oat_pvals[0, row].max()
        ax.plot(oat_grid[row], _on, color='steelblue', lw=1.5)
        ax.axvline(true_theta[row],     color='red',  linestyle='--', lw=1.5)
        ax.axvline(posterior_mode[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi);  ax.set_ylim(0, 1.1)
    else:
        sns.kdeplot(x=y_train_bg[:, col], y=y_train_bg[:, row], ax=ax,
                    fill=True, cmap='Greys', thresh=0.01, levels=2, alpha=0.15)
        _pts = oat_2d_cache[(min(row, col), max(row, col))]
        ax.scatter(_pts[:, col],    _pts[:, row],    s=2, alpha=0.4, color='steelblue')
        ax.scatter(hpd_pts[:, col], hpd_pts[:, row], s=2, alpha=0.4, color='coral')
        ax.scatter(true_theta[col],     true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(posterior_mode[col], posterior_mode[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi);  ax.set_ylim(row_lo, row_hi)
    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

axes[0, 0].legend(handles=[
    Line2D([0], [0], color='grey',      lw=2, label='Training data'),
    Line2D([0], [0], color='steelblue', lw=2, label='Confidence Region (Slice)'),
    Line2D([0], [0], color='coral',     lw=2, label='Posterior (Marginal)'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
           markersize=10, markeredgecolor='black', label='Truth'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='blue',
           markersize=10, markeredgecolor='black', label='Point Estimate (Mode)'),
], fontsize=8, loc='upper right')
savefig(f'{star_label}_combined_oat_posterior_train_pairplot.png')
plt.show()

# %% [markdown]
# ### Diagnostics: HPD Coverage Indicators

# %%
print('Computing HPD coverage indicators ...')
N_HPD_DIAG = 1_000   # diagnostic stars for HPD coverage (per setting)
N_HPD_SAMP = 2_000   # posterior samples per star

_rng_hpd = np.random.default_rng(SEED + 10)
_n_avail  = len(theta_diag_eval)
_hidx     = _rng_hpd.choice(_n_avail, size=min(N_HPD_DIAG, _n_avail), replace=False)
_th_hpd   = torch.tensor(theta_diag_eval[_hidx], dtype=torch.float32)
_x_hpd    = torch.tensor(x_diag_eval[_hidx],     dtype=torch.float32)

hpd_indicators = np.zeros(len(_hidx))
for _i in range(len(_hidx)):
    with torch.no_grad():
        _samp    = posterior.sample((N_HPD_SAMP,), x=_x_hpd[_i])
        _lp      = posterior.log_prob(_samp, x=_x_hpd[_i])
        _lp_true = posterior.log_prob(_th_hpd[_i:_i+1], x=_x_hpd[_i])
    _thresh = torch.topk(_lp, int(CONFIDENCE_LEVEL * N_HPD_SAMP)).values.min()
    hpd_indicators[_i] = 1 if float(_lp_true) >= float(_thresh) else 0

print(f'  HPD empirical coverage: {hpd_indicators.mean():.3f}  (nominal {CONFIDENCE_LEVEL:.2f})')

_, hpd_diag_params, hpd_mean_cov, _, _ = estimate_coverage_proba(
    indicators=hpd_indicators,
    parameters=_th_hpd.numpy(),
    estimator='cat-gb',
    estimator_kwargs={'iterations': 300, 'depth': 4},
    param_dim=PARAM_DIM,
)
print(f'  Coverage estimator fitted on {len(hpd_indicators)} stars')

# %% [markdown]
# ### Figure 9: Coverage per Parameter — LF2I vs HPD

# %%
fig, axes = plt.subplots(1, PARAM_DIM, figsize=(4 * PARAM_DIM, 4), sharey=True)
for d in range(PARAM_DIM):
    ax = axes[d]
    _si_l = np.argsort(diag_params[:, d])
    _si_h = np.argsort(hpd_diag_params[:, d])
    _ns_l = max(1, len(_si_l) // 60)
    _ns_h = max(1, len(_si_h) // 60)
    ax.plot(
        diag_params[_si_l, d],
        uniform_filter1d(mean_cov[_si_l], _ns_l),
        color='steelblue', lw=2, label='LF2I',
    )
    ax.plot(
        hpd_diag_params[_si_h, d],
        uniform_filter1d(hpd_mean_cov[_si_h], _ns_h),
        color='coral', lw=2, label='HPD',
    )
    ax.axhline(CONFIDENCE_LEVEL, color='k', ls='--', lw=1.5, label='Nominal')
    ax.set_xlim(float(PARAM_LO[d]), float(PARAM_HI[d]))
    ax.set_ylim(0, 1)
    ax.set_xlabel(PARAM_NAMES[d], fontsize=12)
    if d == 0:
        ax.set_ylabel('Coverage', fontsize=12)
        ax.legend(fontsize=9)
plt.suptitle(
    f'{int(CONFIDENCE_LEVEL*100)}% Coverage Diagnostics: LF2I vs HPD', fontsize=13
)
plt.tight_layout()
savefig('coverage_1d_lf2i_vs_hpd.png')
plt.show()

# %% [markdown]
# ### Figure 10: LF2I 2D Coverage Pairplot

# %%
_proba_lf2i = {
    f'{r}{c}': {'mean_proba': mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
_lf2i_cov_path = os.path.join(FIG_DIR, 'coverage_2d_pairplot_lf2i.png') if SAVE_FIGS else None
if _lf2i_cov_path:
    os.makedirs(os.path.dirname(_lf2i_cov_path), exist_ok=True)
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=diag_params,
    probabilities=_proba_lf2i,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[0, 100],
    params_labels=PARAM_NAMES,
    plot_title=f'LF2I {int(CONFIDENCE_LEVEL*100)}% Coverage',
    save_fig_path=_lf2i_cov_path,
)

# %% [markdown]
# ### Figure 11: HPD 2D Coverage Pairplot

# %%
_proba_hpd = {
    f'{r}{c}': {'mean_proba': hpd_mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
_hpd_cov_path = os.path.join(FIG_DIR, 'coverage_2d_pairplot_hpd.png') if SAVE_FIGS else None
if _hpd_cov_path:
    os.makedirs(os.path.dirname(_hpd_cov_path), exist_ok=True)
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=hpd_diag_params,
    probabilities=_proba_hpd,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[0, 100],
    params_labels=PARAM_NAMES,
    plot_title=f'HPD {int(CONFIDENCE_LEVEL*100)}% Coverage',
    save_fig_path=_hpd_cov_path,
)


# %% [markdown]
# ---
# # Setting 4: Selection Bias + Brier Score

# %% [markdown]
# ### Settings

# %%
NPE_CKPT       = '../data/runs/selection_bias_v4/selection_bias_v4_npe.pkl'
CALIB_CKPT     = '../data/runs/selection_bias_v4/selection_bias_v4_calib.pkl'
INFERENCE_CKPT = '../data/runs/selection_bias_v4/selection_bias_v4_inference.pkl'
DIAG_CKPT      = '../data/runs/selection_bias_v4/selection_bias_v4_diag.pkl'
FIG_DIR        = '../results/figures/selection_bias_v4/results_update'

# %% [markdown]
# ### Load Pipeline Checkpoints

# %%
os.makedirs(FIG_DIR, exist_ok=True)

inf_ckpt  = load_ckpt(INFERENCE_CKPT)
diag_ckpt = load_ckpt(DIAG_CKPT)
cal_ckpt  = load_ckpt(CALIB_CKPT)
npe_ckpt  = load_ckpt(NPE_CKPT)

confidence_regions = inf_ckpt['confidence_regions']
hpd_regions        = inf_ckpt['hpd_regions']
theta_diag_10      = torch.tensor(inf_ckpt['theta_diag_10'], dtype=torch.float32)
x_diag_10          = torch.tensor(inf_ckpt['x_diag_10'],     dtype=torch.float32)
eval_grid          = torch.tensor(inf_ckpt['eval_grid'],      dtype=torch.float32)
diag_sample_idx    = inf_ckpt['diag_sample_idx']
N_STARS            = len(confidence_regions)

diag_params     = diag_ckpt['diag_params']
mean_cov        = diag_ckpt['mean_cov']
upper_cov       = diag_ckpt['upper_cov']
lower_cov       = diag_ckpt['lower_cov']
theta_diag_eval = diag_ckpt['theta_diag_eval']
x_diag_eval     = diag_ckpt['x_diag_eval']

calib_estimator = cal_ckpt['calib_estimator']
theta_calib     = torch.tensor(cal_ckpt['theta_calib'], dtype=torch.float32)
x_calib         = torch.tensor(cal_ckpt['x_calib'],     dtype=torch.float32)
ts_calib        = cal_ckpt['ts_calib']

_dev = torch.device(DEVICE)
if calib_estimator.beta_net_ is not None:
    calib_estimator.beta_net_.to(_dev)
calib_estimator.device = _dev

posterior   = npe_ckpt['posterior']
theta_train = npe_ckpt['theta_train']

ts = Posterior(poi_dim=PARAM_DIM, estimator=npe_ckpt['inference'], n_jobs=1)
ts.estimator = posterior
ts._estimator_trained['posterior'] = True

lf2i_model = LF2I(test_statistic=ts)
calib_key  = f'{CONFIDENCE_LEVEL:.2f}'
lf2i_model.calibration_model[calib_key] = calib_estimator
lf2i_model.parameters_calib      = theta_calib
lf2i_model.samples_calib         = x_calib
lf2i_model.test_statistics_calib = ts_calib
lf2i_model.recalibrate_p_values  = False

# %% [markdown]
# ### Selected Star

# %%
if USE_GAIA_TARGET:
    _ridx      = int(np.where(raw['GAIAEDR3_SOURCE_ID'] == TARGET_GAIA_ID)[0][0])
    _srow      = raw[_ridx]
    x_obs      = torch.tensor(np.array(_srow['coeffs'], dtype=np.float32)).unsqueeze(0)
    true_theta = np.array([float(_srow[f]) for f in FEATURES], dtype=np.float32)
    star_label = f'gaia{TARGET_GAIA_ID}'
else:
    si         = STAR_IDX
    x_obs      = x_diag_10[si:si+1]
    true_theta = theta_diag_10[si].numpy()
    star_label = f'star_{si+1:02d}'

print('Selected star:')
for name, val in zip(PARAM_NAMES, true_theta):
    print(f'  {name}: {val:.4f}')

print('\nComputing focal point ...')
cr_list, fp = lf2i_model.inference(
    x=x_obs, evaluation_grid=eval_grid, confidence_level=CONFIDENCE_LEVEL,
    calibration_method='p-values', calibration_model=lf2i_model.calibration_model,
    return_point_estimate=True, verbose=False,
)
confidence_region = cr_list[0]
focal_point       = fp[0]
posterior_mode    = focal_point.copy()

print('Computing HPD region (posterior samples) ...')
N_POST_SAMPLES = 10_000
with torch.no_grad():
    _samp = posterior.sample((N_POST_SAMPLES,), x=x_obs[0])
    _lp   = posterior.log_prob(_samp, x=x_obs[0])
_k         = int(CONFIDENCE_LEVEL * N_POST_SAMPLES)
_threshold = torch.topk(_lp, _k).values.min()
hpd_pts    = _samp[_lp >= _threshold].numpy()
print(f'  HPD pts: {len(hpd_pts):,}')

print(f'Computing OAT intervals (grid_size={OAT_GRID_SIZE}) ...')
oat_ivs, oat_pvals, oat_grid = lf2i_model.oat_intervals(
    x=x_obs, point_estimates=fp, confidence_level=CONFIDENCE_LEVEL,
    grid_size=OAT_GRID_SIZE, return_confidence_curve=True,
    grid_bounds=oat_grid_bounds,
)

print(f'Computing OAT 2D slices (grid_size={OAT_GRID_SIZE_2D}) ...')
oat_2d_cache = {}
for r, c in itertools.combinations(range(PARAM_DIM), 2):
    _acc, _, _ = lf2i_model.oat_intervals(
        x=x_obs, point_estimates=fp, confidence_level=CONFIDENCE_LEVEL,
        grid_size=OAT_GRID_SIZE_2D, slice_dims=[r, c], return_confidence_curve=True,
        grid_bounds=oat_grid_bounds,
    )
    oat_2d_cache[(r, c)] = _acc[0]
    print(f'  ({PARAM_NAMES[r]}, {PARAM_NAMES[c]}): {_acc[0].shape[0]} pts')

print(f'\nFocal : {focal_point}')
print(f'True  : {true_theta}')

# %% [markdown]
# ### Figure 1: Distribution of Training Data

# %%
if TRAIN_PLOT_SUBSAMPLE and len(y_train_all) > TRAIN_PLOT_SUBSAMPLE:
    _rng  = np.random.default_rng(SEED)
    _idx  = _rng.choice(len(y_train_all), TRAIN_PLOT_SUBSAMPLE, replace=False)
    y_plot = y_train_all[_idx]
else:
    y_plot = y_train_all
df_train = pd.DataFrame(y_plot, columns=PARAM_NAMES)

g = sns.PairGrid(df_train, diag_sharey=False)
g.map_diag(sns.kdeplot, fill=True, color='steelblue', alpha=0.6)
g.map_upper(sns.kdeplot, fill=True, cmap='Blues', thresh=0.05, levels=8, alpha=0.8)
g.map_lower(sns.kdeplot, fill=True, cmap='Blues', thresh=0.05, levels=8, alpha=0.8)

for i, ax_row in enumerate(g.axes):
    for j, ax in enumerate(ax_row):
        ax.set_xlim(PARAM_LO[j], PARAM_HI[j])
        if i != j:
            ax.set_ylim(PARAM_LO[i], PARAM_HI[i])
        if i == j:
            ax.axvline(true_theta[i], color='red', lw=1.5, ls='--', alpha=0.8)
        else:
            ax.scatter(true_theta[j], true_theta[i], marker='*', s=300, color='red',
                       edgecolors='black', zorder=10, linewidths=0.6)

g.figure.suptitle(
    rf'{star_label}:  log $g$={true_theta[0]:.2f},  $T_{{\rm eff}}$={true_theta[1]:.0f} K,'
    rf'  [Fe/H]={true_theta[2]:.2f},  [$\alpha$/M]={true_theta[3]:.2f}',
    y=1.01, fontsize=11,
)
plt.tight_layout()
savefig(f'{star_label}_training_pairplot.png')
plt.show()

# %% [markdown]
# ### Figure 2: XP Spectrum

# %%
_coeffs = x_obs[0].numpy()
_bprp   = {'bp': _coeffs[:55], 'rp': _coeffs[55:]}
_flux   = (_bprp['bp'].dot(xp_design_matrices['bp']) * xp_merge['bp']
         + _bprp['rp'].dot(xp_design_matrices['rp']) * xp_merge['rp'])

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(xp_sampling_grid, _flux / 1e-16, color='steelblue', lw=2)
ax.set_xlabel('Wavelength (nm)', fontsize=12)
ax.set_ylabel(r'Flux ($10^{-16}$ W nm$^{-1}$ m$^{-2}$)', fontsize=12)
ax.set_title(
    rf'{star_label}:  log $g$={true_theta[0]:.2f},  $T_{{\rm eff}}$={true_theta[1]:.0f} K,'
    rf'  [Fe/H]={true_theta[2]:.2f},  [$\alpha$/M]={true_theta[3]:.2f}',
    fontsize=11,
)
plt.tight_layout()
savefig(f'{star_label}_spectrum.png')
plt.show()

# %% [markdown]
# ### Figure 3: 1D Confidence Distributions

# %%
for d in range(PARAM_DIM):
    _pname = FEATURES[d].lower()
    if INTERVAL_TYPE == 'oat':
        plot_confidence_distributions_1D(
            all_pvalues=oat_pvals[:, d:d+1, :], grid_values=oat_grid[d],
            confidence_levels=[CONFIDENCE_LEVEL], point_estimates=[focal_point[d:d+1]],
            true_theta=true_theta[d] * np.ones((1, 1)), param_names=[PARAM_NAMES[d]],
            xlim=(float(PARAM_LO[d]), float(PARAM_HI[d])),
        )
    else:
        _lo_d = float(confidence_region[:, d].min())
        _hi_d = float(confidence_region[:, d].max())
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.barh(0, _hi_d - _lo_d, left=_lo_d, height=0.4, color='steelblue', alpha=0.6,
                label=f'{int(CONFIDENCE_LEVEL*100)}% projection')
        ax.scatter(focal_point[d], 0, marker='*', s=200, color='blue',
                   edgecolors='white', zorder=5, label='Focal point')
        ax.scatter(true_theta[d], 0, marker='*', s=200, color='red',
                   edgecolors='white', zorder=5, label='Truth')
        ax.set_xlabel(PARAM_NAMES[d], fontsize=12);  ax.set_yticks([])
        ax.legend(fontsize=10)
        ax.set_xlim(float(PARAM_LO[d]), float(PARAM_HI[d]))
        ax.set_title(f'Projection interval — {PARAM_NAMES[d]}', fontsize=12)
        plt.tight_layout()
    savefig(f'{star_label}_1d_confidence_{_pname}.png')
    plt.show()

# %% [markdown]
# ### Figure 4: 1D Confidence Intervals Summary

# %%
hpd_ivs = np.stack([hpd_pts.min(axis=0), hpd_pts.max(axis=0)], axis=1)  # (PARAM_DIM, 2)

if INTERVAL_TYPE == 'oat':
    _lf2i_ivs = oat_ivs[0]
else:
    _lf2i_ivs = np.stack([confidence_region.min(axis=0), confidence_region.max(axis=0)], axis=1)

plot_parameter_intervals(
    param_dim=PARAM_DIM,
    point_estimates=[focal_point, posterior_mode],
    true_parameters=[true_theta, true_theta],
    interval_type='oat',
    oat_intervals=[_lf2i_ivs, hpd_ivs],
    param_names=PARAM_NAMES,
    region_names=[f'LF2I {INTERVAL_TYPE.upper()}', 'HPD'],
    colors=['steelblue', 'coral'],
    title=f'{star_label}: {int(CONFIDENCE_LEVEL*100)}% intervals',
    parameter_space_bounds=PARAM_BOUNDS,
)
savefig(f'{star_label}_intervals_combined.png')
plt.show()

# %% [markdown]
# ### Figure 5: OAT Confidence Region Pairplot

# %%
fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low'];  col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low'];  row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']
    if row == col:
        ax.plot(oat_grid[row], oat_pvals[0, row], color='steelblue')
        ax.axhline(1 - CONFIDENCE_LEVEL, color='k', linestyle='--', lw=1)
        ax.axvline(true_theta[row],  color='red',  linestyle='--', lw=1.5)
        ax.axvline(focal_point[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi)
    else:
        _pts = oat_2d_cache[(min(row, col), max(row, col))]
        ax.scatter(_pts[:, col], _pts[:, row], s=2, alpha=0.3, color='steelblue')
        ax.scatter(true_theta[col],  true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(focal_point[col], focal_point[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi);  ax.set_ylim(row_lo, row_hi)
    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

axes[0, PARAM_DIM - 1].legend(handles=[
    Line2D([0], [0], marker='*', color='w', markerfacecolor='red',  markersize=10,
           markeredgecolor='black', label='Truth'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', markersize=10,
           markeredgecolor='black', label='Focal point'),
], fontsize=9, loc='upper right')
plt.tight_layout()
savefig(f'{star_label}_oat_pairplot_2d.png')
plt.show()

# %% [markdown]
# ### Figure 6: 1D Posterior Distributions

# %%
for d in range(PARAM_DIM):
    _pname = FEATURES[d].lower()
    plot_posterior_distributions_1D(
        posterior_estimator=posterior, observations=[x_obs[0]],
        credibility_levels=[CONFIDENCE_LEVEL], param_dim=d,
        point_estimates=[posterior_mode], true_theta=true_theta.reshape(1, -1),
        param_names=[PARAM_NAMES[d]], xlim=(float(PARAM_LO[d]), float(PARAM_HI[d])),
    )
    savefig(f'{star_label}_1d_hpd_{_pname}.png')
    plt.show()

# %% [markdown]
# ### Figure 7: HPD Posterior Pairplot

# %%
fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low'];  col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low'];  row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']
    if row == col:
        _xr = np.linspace(row_lo, row_hi, 500)
        _d  = gaussian_kde(hpd_pts[:, row])(_xr);  _d /= _d.max()
        ax.fill_between(_xr, _d, alpha=0.3, color='coral')
        ax.plot(_xr, _d, color='coral', lw=1.5)
        ax.axvline(true_theta[row],     color='red',  linestyle='--', lw=1.5)
        ax.axvline(posterior_mode[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi);  ax.set_ylim(0, 1.1)
    else:
        ax.scatter(hpd_pts[:, col], hpd_pts[:, row], s=2, alpha=0.3, color='coral')
        ax.scatter(true_theta[col],     true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(posterior_mode[col], posterior_mode[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi);  ax.set_ylim(row_lo, row_hi)
    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

plt.tight_layout()
savefig(f'{star_label}_posterior_pairplot_hpd.png')
plt.show()

# %% [markdown]
# ### Figure 8: Combined Pairplot

# %%
_rng_bg = np.random.default_rng(SEED)
if TRAIN_BG_SUBSAMPLE and len(y_train_all) > TRAIN_BG_SUBSAMPLE:
    y_train_bg = y_train_all[_rng_bg.choice(len(y_train_all), size=TRAIN_BG_SUBSAMPLE, replace=False)]
else:
    y_train_bg = y_train_all

fig, axes = plt.subplots(PARAM_DIM, PARAM_DIM, figsize=(12, 12))

for row, col in itertools.product(range(PARAM_DIM), range(PARAM_DIM)):
    ax = axes[row, col]
    col_lo = PARAM_BOUNDS[PARAM_NAMES[col]]['low'];  col_hi = PARAM_BOUNDS[PARAM_NAMES[col]]['high']
    row_lo = PARAM_BOUNDS[PARAM_NAMES[row]]['low'];  row_hi = PARAM_BOUNDS[PARAM_NAMES[row]]['high']
    if row == col:
        _xr = np.linspace(row_lo, row_hi, 500)
        _td = gaussian_kde(y_train_bg[:, row])(_xr);  _td /= _td.max()
        ax.fill_between(_xr, _td, alpha=0.2, color='grey')
        ax.plot(_xr, _td, color='grey', lw=1.0, alpha=0.6)
        _pd = gaussian_kde(hpd_pts[:, row])(_xr);     _pd /= _pd.max()
        ax.fill_between(_xr, _pd, alpha=0.3, color='coral')
        ax.plot(_xr, _pd, color='coral', lw=1.5)
        _on = oat_pvals[0, row] / oat_pvals[0, row].max()
        ax.plot(oat_grid[row], _on, color='steelblue', lw=1.5)
        ax.axvline(true_theta[row],     color='red',  linestyle='--', lw=1.5)
        ax.axvline(posterior_mode[row], color='blue', linestyle='--', lw=1.5)
        ax.set_xlim(row_lo, row_hi);  ax.set_ylim(0, 1.1)
    else:
        sns.kdeplot(x=y_train_bg[:, col], y=y_train_bg[:, row], ax=ax,
                    fill=True, cmap='Greys', thresh=0.01, levels=2, alpha=0.15)
        _pts = oat_2d_cache[(min(row, col), max(row, col))]
        ax.scatter(_pts[:, col],    _pts[:, row],    s=2, alpha=0.4, color='steelblue')
        ax.scatter(hpd_pts[:, col], hpd_pts[:, row], s=2, alpha=0.4, color='coral')
        ax.scatter(true_theta[col],     true_theta[row],
                   marker='*', s=200, color='red',  edgecolors='black', linewidths=0.5, zorder=5)
        ax.scatter(posterior_mode[col], posterior_mode[row],
                   marker='*', s=200, color='blue', edgecolors='black', linewidths=0.5, zorder=5)
        ax.set_xlim(col_lo, col_hi);  ax.set_ylim(row_lo, row_hi)
    if row == PARAM_DIM - 1: ax.set_xlabel(PARAM_NAMES[col])
    if col == 0:              ax.set_ylabel(PARAM_NAMES[row])

axes[0, 0].legend(handles=[
    Line2D([0], [0], color='grey',      lw=2, label='Training data'),
    Line2D([0], [0], color='steelblue', lw=2, label='Confidence Region (Slice)'),
    Line2D([0], [0], color='coral',     lw=2, label='Posterior (Marginal)'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
           markersize=10, markeredgecolor='black', label='Truth'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor='blue',
           markersize=10, markeredgecolor='black', label='Point Estimate (Mode)'),
], fontsize=8, loc='upper right')
savefig(f'{star_label}_combined_oat_posterior_train_pairplot.png')
plt.show()

# %% [markdown]
# ### Diagnostics: HPD Coverage Indicators

# %%
print('Computing HPD coverage indicators ...')
N_HPD_DIAG = 1_000   # diagnostic stars for HPD coverage (per setting)
N_HPD_SAMP = 2_000   # posterior samples per star

_rng_hpd = np.random.default_rng(SEED + 10)
_n_avail  = len(theta_diag_eval)
_hidx     = _rng_hpd.choice(_n_avail, size=min(N_HPD_DIAG, _n_avail), replace=False)
_th_hpd   = torch.tensor(theta_diag_eval[_hidx], dtype=torch.float32)
_x_hpd    = torch.tensor(x_diag_eval[_hidx],     dtype=torch.float32)

hpd_indicators = np.zeros(len(_hidx))
for _i in range(len(_hidx)):
    with torch.no_grad():
        _samp    = posterior.sample((N_HPD_SAMP,), x=_x_hpd[_i])
        _lp      = posterior.log_prob(_samp, x=_x_hpd[_i])
        _lp_true = posterior.log_prob(_th_hpd[_i:_i+1], x=_x_hpd[_i])
    _thresh = torch.topk(_lp, int(CONFIDENCE_LEVEL * N_HPD_SAMP)).values.min()
    hpd_indicators[_i] = 1 if float(_lp_true) >= float(_thresh) else 0

print(f'  HPD empirical coverage: {hpd_indicators.mean():.3f}  (nominal {CONFIDENCE_LEVEL:.2f})')

_, hpd_diag_params, hpd_mean_cov, _, _ = estimate_coverage_proba(
    indicators=hpd_indicators,
    parameters=_th_hpd.numpy(),
    estimator='cat-gb',
    estimator_kwargs={'iterations': 300, 'depth': 4},
    param_dim=PARAM_DIM,
)
print(f'  Coverage estimator fitted on {len(hpd_indicators)} stars')

# %% [markdown]
# ### Figure 9: Coverage per Parameter — LF2I vs HPD

# %%
fig, axes = plt.subplots(1, PARAM_DIM, figsize=(4 * PARAM_DIM, 4), sharey=True)
for d in range(PARAM_DIM):
    ax = axes[d]
    _si_l = np.argsort(diag_params[:, d])
    _si_h = np.argsort(hpd_diag_params[:, d])
    _ns_l = max(1, len(_si_l) // 60)
    _ns_h = max(1, len(_si_h) // 60)
    ax.plot(
        diag_params[_si_l, d],
        uniform_filter1d(mean_cov[_si_l], _ns_l),
        color='steelblue', lw=2, label='LF2I',
    )
    ax.plot(
        hpd_diag_params[_si_h, d],
        uniform_filter1d(hpd_mean_cov[_si_h], _ns_h),
        color='coral', lw=2, label='HPD',
    )
    ax.axhline(CONFIDENCE_LEVEL, color='k', ls='--', lw=1.5, label='Nominal')
    ax.set_xlim(float(PARAM_LO[d]), float(PARAM_HI[d]))
    ax.set_ylim(0, 1)
    ax.set_xlabel(PARAM_NAMES[d], fontsize=12)
    if d == 0:
        ax.set_ylabel('Coverage', fontsize=12)
        ax.legend(fontsize=9)
plt.suptitle(
    f'{int(CONFIDENCE_LEVEL*100)}% Coverage Diagnostics: LF2I vs HPD', fontsize=13
)
plt.tight_layout()
savefig('coverage_1d_lf2i_vs_hpd.png')
plt.show()

# %% [markdown]
# ### Figure 10: LF2I 2D Coverage Pairplot

# %%
_proba_lf2i = {
    f'{r}{c}': {'mean_proba': mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
_lf2i_cov_path = os.path.join(FIG_DIR, 'coverage_2d_pairplot_lf2i.png') if SAVE_FIGS else None
if _lf2i_cov_path:
    os.makedirs(os.path.dirname(_lf2i_cov_path), exist_ok=True)
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=diag_params,
    probabilities=_proba_lf2i,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[0, 100],
    params_labels=PARAM_NAMES,
    plot_title=f'LF2I {int(CONFIDENCE_LEVEL*100)}% Coverage',
    save_fig_path=_lf2i_cov_path,
)

# %% [markdown]
# ### Figure 11: HPD 2D Coverage Pairplot

# %%
_proba_hpd = {
    f'{r}{c}': {'mean_proba': hpd_mean_cov}
    for r in range(PARAM_DIM) for c in range(PARAM_DIM) if c > r
}
_hpd_cov_path = os.path.join(FIG_DIR, 'coverage_2d_pairplot_hpd.png') if SAVE_FIGS else None
if _hpd_cov_path:
    os.makedirs(os.path.dirname(_hpd_cov_path), exist_ok=True)
coverage_pairplot(
    plot_type='proba_partial_dependence_mean',
    parameters=hpd_diag_params,
    probabilities=_proba_hpd,
    confidence_level=CONFIDENCE_LEVEL,
    vmin_vmax=[0, 100],
    params_labels=PARAM_NAMES,
    plot_title=f'HPD {int(CONFIDENCE_LEVEL*100)}% Coverage',
    save_fig_path=_hpd_cov_path,
)
