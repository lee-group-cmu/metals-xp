#!/usr/bin/env python3
"""
XP Spectra → Stellar Labels: Full NPE + LF2I Pipeline

Usage (recommended — survives terminal disconnect):
    screen -dmS xp_run python scripts/run_pipeline.py
    screen -r xp_run                                       # reattach
    tail -f data/runs/<RUN_NAME>/<RUN_NAME>.log            # follow log

Checkpoint files are saved under RUN_DIR at each completed step.
To resume, point LOAD_*_FROM at the relevant .pkl file — that step and all
earlier ones are skipped. Steps still require *data* to be re-loaded
from HDF5 (fast), so set SUBSAMPLE/SUB_PROP consistently with the original run.
"""

# ═══════════════════════════════════════════════════════════════════════════════
# SETTINGS — only section that needs to be edited before running
# ═══════════════════════════════════════════════════════════════════════════════

# ── Run identity (determines output directory and all file names) ──────────────
RUN_NAME = 'v3'
RUN_DIR  = 'data/runs/v3'       # checkpoints and log land here

# ── Data ───────────────────────────────────────────────────────────────────────
DATA_PATH = 'data/xp_apogee_cat.h5'

# ── Split fractions (must sum to 1) ───────────────────────────────────────────
TRAIN_FRAC = 0.65
CALIB_FRAC = 0.325
DIAG_FRAC  = 0.025

# ── Quick-test subsampling ────────────────────────────────────────────────────
# Set SUBSAMPLE=True and SUB_PROP to a fraction (e.g. 0.10) to work on a
# random subset of each split — useful for rapid iteration before a full run.
# Keep these settings consistent when resuming from a checkpoint.
SUBSAMPLE = False
SUB_PROP  = 0.10

# ── NPE — Masked Autoregressive Flow via sbi SNPE ─────────────────────────────
DENSITY_ESTIMATOR = 'maf'
MAX_EPOCHS        = 500
TRAIN_BATCH_SIZE  = 1024
STOP_AFTER_EPOCHS = 50

MAF_NUM_TRANSFORMS = 8
MAF_HIDDEN_FEATURES = 128

# ── Calibration — sigmoid CDF + Gaussian-weighted pinball loss ────────────────
CONFIDENCE_LEVEL = 0.90    # target level; pinball center = 1 - CONFIDENCE_LEVEL
CALIB_BANDWIDTH  = 0.10     # Gaussian weight σ around α = 0.32
CALIB_HIDDEN_DIM = 128
CALIB_N_HIDDEN   = 3
CALIB_ACTIVATION = 'tanh'
CALIB_N_ALPHA    = 2000
CALIB_EPOCHS     = 2000
CALIB_LR         = 5e-4
CALIB_BATCH_SIZE = 1024

# ── Inference (held-out stars) ────────────────────────────────────────────────
N_INFERENCE_STARS = 10
N_EVAL_GRID       = 1_250_000   # grid points for Neyman inversion

# ── Coverage diagnostics ──────────────────────────────────────────────────────
N_DIAG_EVAL = 5_000          # stars used for the coverage estimator

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── Checkpoint loading — set a path (str) to skip the corresponding step ──────
# Example:
#   LOAD_NPE_FROM   = '../data/runs/v1/v1_npe.pkl'
#   LOAD_CALIB_FROM = '../data/runs/v1/v1_calib.pkl'
LOAD_NPE_FROM       = None   # skips NPE training
LOAD_CALIB_FROM     = None   # skips calibration  (still needs LOAD_NPE_FROM or a fresh NPE)
LOAD_INFERENCE_FROM = None   # skips inference computation
LOAD_DIAG_FROM      = None   # skips coverage diagnostics

# ═══════════════════════════════════════════════════════════════════════════════
# END SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════

import os
import sys
import pickle
import logging
import time

import numpy as np
import torch
from astropy import table
from sklearn.model_selection import train_test_split

try:
    from sbi.inference import SNPE
except ImportError:
    from sbi.inference import SNPE_C as SNPE
from sbi.utils import BoxUniform
from sbi.neural_nets import posterior_nn

from lf2i.inference import LF2I
from lf2i.test_statistics.posterior import Posterior
from lf2i.calibration.parametric_cd import ParametricCDFEstimator
from lf2i.utils.other_methods import hpd_region

# ── Constants ──────────────────────────────────────────────────────────────────
SPECTRA_COL = 'coeffs'
FEATURES    = ['LOGG', 'TEFF', 'FE_H', 'ALPHA_M']
PARAM_DIM   = 4

RUN_META = dict(
    run_name=RUN_NAME,
    seed=SEED,
    confidence_level=CONFIDENCE_LEVEL,
    subsample=SUBSAMPLE,
    sub_prop=SUB_PROP if SUBSAMPLE else None,
    features=FEATURES,
    param_dim=PARAM_DIM,
    n_eval_grid=N_EVAL_GRID,
    n_inference_stars=N_INFERENCE_STARS,
)

# ── Logging ────────────────────────────────────────────────────────────────────
os.makedirs(RUN_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(RUN_DIR, f'{RUN_NAME}.log'), mode='a'),
    ],
    force=True,
)
log = logging.getLogger(__name__)

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

log.info('=' * 64)
log.info(f'  XP NPE+LF2I pipeline   run={RUN_NAME}   device={DEVICE}')
log.info('=' * 64)


# ── Checkpoint helpers ─────────────────────────────────────────────────────────

def _ckpt_path(tag: str) -> str:
    return os.path.join(RUN_DIR, f'{RUN_NAME}_{tag}.pkl')

def save_ckpt(obj: dict, tag: str) -> str:
    obj['_meta'] = RUN_META
    path = _ckpt_path(tag)
    t0 = time.time()
    with open(path, 'wb') as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f'  Checkpoint saved → {path}  ({time.time() - t0:.1f}s)')
    return path

def load_ckpt(path: str) -> dict:
    log.info(f'  Loading checkpoint: {path}')
    with open(path, 'rb') as fh:
        return pickle.load(fh)


# ── Quality-cut helpers ────────────────────────────────────────────────────────

def bitmask_boolean(bitmask, target_bit):
    target_bit = np.sum(2 ** np.array(target_bit))
    bitmask = np.atleast_2d(bitmask)
    out = np.zeros(bitmask.shape, dtype=bool)
    out[(bitmask & target_bit) != 0] = True
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load and filter catalog
# ═══════════════════════════════════════════════════════════════════════════════
log.info('─' * 64)
log.info('STEP 1  Load and filter catalog')

raw = table.Table.read(DATA_PATH, format='hdf5')

sn_teff      = raw['TEFF'] / raw['TEFF_ERR'] > 20
logg_err_cut = raw['LOGG_ERR'] < 0.4
mh_err_cut   = raw['M_H_ERR'] < 0.2
bp_rp        = raw['GAIAEDR3_PHOT_BP_MEAN_MAG'] - raw['GAIAEDR3_PHOT_RP_MEAN_MAG']
color_cut    = (bp_rp > 0) & (bp_rp < 4)
g_mag_cut    = (
    (raw['GAIAEDR3_PHOT_G_MEAN_MAG'] > 6)
    & (raw['GAIAEDR3_PHOT_G_MEAN_MAG'] < 17.5)
)
starflag_cut = raw['STARFLAG'] == 0
aspflag_cut  = ~bitmask_boolean(raw['ASPCAPFLAG'], [2, 3])[0]

good_mask = (
    sn_teff & logg_err_cut & mh_err_cut
    & color_cut & g_mag_cut
    & starflag_cut & aspflag_cut
)
catalog = raw[good_mask]
log.info(f'  Raw: {len(raw):,}   after "good" cuts: {len(catalog):,}')

X_all = np.vstack(catalog[SPECTRA_COL].data).astype(np.float32)   # (N, 110)
y_all = np.column_stack(
    [catalog[f].data.astype(np.float32) for f in FEATURES]
)                                                                   # (N, 4)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Split + optional subsampling
# ═══════════════════════════════════════════════════════════════════════════════
log.info('─' * 64)
log.info('STEP 2  Split data')

N = len(X_all)
indices = np.arange(N)

idx_rest, idx_diag = train_test_split(
    indices, test_size=DIAG_FRAC, random_state=SEED
)
idx_train, idx_calib = train_test_split(
    idx_rest,
    test_size=CALIB_FRAC / (TRAIN_FRAC + CALIB_FRAC),
    random_state=SEED,
)
log.info(
    f'  Train: {len(idx_train):,}  '
    f'Calib: {len(idx_calib):,}  '
    f'Diag: {len(idx_diag):,}'
)

# Normalise XP coefficients using training statistics only
X_mean = X_all[idx_train].mean(axis=0)
X_std  = X_all[idx_train].std(axis=0) + 1e-8

X_train_np = (X_all[idx_train] - X_mean) / X_std
X_calib_np = (X_all[idx_calib] - X_mean) / X_std
X_diag_np  = (X_all[idx_diag]  - X_mean) / X_std

y_train_np = y_all[idx_train]
y_calib_np = y_all[idx_calib]
y_diag_np  = y_all[idx_diag]

if SUBSAMPLE:
    _rng = np.random.default_rng(SEED + 1)

    def _sub(arr: np.ndarray) -> np.ndarray:
        k = max(1, int(len(arr) * SUB_PROP))
        return arr[_rng.choice(len(arr), size=k, replace=False)]

    X_train_np, y_train_np = _sub(X_train_np), _sub(y_train_np)
    X_calib_np, y_calib_np = _sub(X_calib_np), _sub(y_calib_np)
    X_diag_np,  y_diag_np  = _sub(X_diag_np),  _sub(y_diag_np)
    log.info(
        f'  Subsampled {SUB_PROP:.0%}: '
        f'train={len(y_train_np):,}  '
        f'calib={len(y_calib_np):,}  '
        f'diag={len(y_diag_np):,}'
    )

theta_train = torch.tensor(y_train_np, dtype=torch.float32)
theta_calib = torch.tensor(y_calib_np, dtype=torch.float32)
theta_diag  = torch.tensor(y_diag_np,  dtype=torch.float32)
x_train     = torch.tensor(X_train_np, dtype=torch.float32)
x_calib     = torch.tensor(X_calib_np, dtype=torch.float32)
x_diag      = torch.tensor(X_diag_np,  dtype=torch.float32)

# Prior: box uniform with 5 % padding beyond training data range
param_min = torch.tensor(y_train_np.min(axis=0), dtype=torch.float32)
param_max = torch.tensor(y_train_np.max(axis=0), dtype=torch.float32)
padding   = 0.05 * (param_max - param_min)
prior = BoxUniform(low=param_min - padding, high=param_max + padding)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — NPE training (or load from checkpoint)
# ═══════════════════════════════════════════════════════════════════════════════
log.info('─' * 64)

if LOAD_NPE_FROM:
    log.info(f'STEP 3  Loading NPE checkpoint')
    npe_ckpt  = load_ckpt(LOAD_NPE_FROM)
    inference = npe_ckpt['inference']
    posterior = npe_ckpt['posterior']
else:
    log.info(
        f'STEP 3  Training NPE  '
        f'estimator={DENSITY_ESTIMATOR}  n={len(theta_train):,}'
    )
    t0 = time.time()
    density_estimator = posterior_nn(
        model=DENSITY_ESTIMATOR,
        hidden_features=MAF_HIDDEN_FEATURES,
        num_transforms=MAF_NUM_TRANSFORMS,
    )
    inference = SNPE(prior=prior, density_estimator=density_estimator)
    inference.append_simulations(theta_train, x_train)
    _ = inference.train(
        max_num_epochs=MAX_EPOCHS,
        training_batch_size=TRAIN_BATCH_SIZE,
        stop_after_epochs=STOP_AFTER_EPOCHS,
        show_train_summary=True,
    )
    posterior = inference.build_posterior()
    log.info(f'  Done  ({time.time() - t0:.0f}s)')
    save_ckpt(
        {
            'inference':  inference,
            'posterior':  posterior,
            'X_mean':     X_mean,
            'X_std':      X_std,
            'idx_train':  idx_train,
            'idx_calib':  idx_calib,
            'idx_diag':   idx_diag,
            'prior_low':  prior.low.numpy(),
            'prior_high': prior.high.numpy(),
            'theta_train': theta_train.numpy(),
        },
        'npe',
    )

# Wire trained posterior into the LF2I Posterior test statistic
ts = Posterior(poi_dim=PARAM_DIM, estimator=inference)
ts.estimator = posterior
ts._estimator_trained['posterior'] = True
lf2i_model = LF2I(test_statistic=ts)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Calibration (or load from checkpoint)
# ═══════════════════════════════════════════════════════════════════════════════
log.info('─' * 64)

if LOAD_CALIB_FROM:
    log.info(f'STEP 4  Loading calibration checkpoint')
    calib_ckpt      = load_ckpt(LOAD_CALIB_FROM)
    calib_estimator = calib_ckpt['calib_estimator']
    ts_calib        = calib_ckpt['ts_calib']
    theta_calib     = torch.tensor(calib_ckpt['theta_calib'], dtype=torch.float32)
    x_calib         = torch.tensor(calib_ckpt['x_calib'],     dtype=torch.float32)
    # Ensure model runs on the current device
    _dev = torch.device(DEVICE)
    if calib_estimator.beta_net_ is not None:
        calib_estimator.beta_net_.to(_dev)
    if calib_estimator.cdf_model_ is not None:
        calib_estimator.cdf_model_.to(_dev)
    calib_estimator.device = _dev
else:
    log.info(f'STEP 4  Calibrating  n={len(theta_calib):,}')

    log.info('  Evaluating calibration test statistics...')
    t0       = time.time()
    ts_calib = ts.evaluate(
        parameters=theta_calib, samples=x_calib, mode='critical_values'
    )
    log.info(
        f'  ts_calib: min={ts_calib.min():.2f}  '
        f'max={ts_calib.max():.2f}  ({time.time() - t0:.0f}s)'
    )

    log.info('  Fitting ParametricCDFEstimator (sigmoid + weighted pinball)...')
    t0 = time.time()
    calib_estimator = ParametricCDFEstimator(
        acceptance_region='right',
        cdf_model='sigmoid',
        loss='pinball',
        weight_fn='gaussian',
        center=1.0 - CONFIDENCE_LEVEL,
        bandwidth=CALIB_BANDWIDTH,
        hidden_dim=CALIB_HIDDEN_DIM,
        n_hidden=CALIB_N_HIDDEN,
        activation=CALIB_ACTIVATION,
        n_alpha=CALIB_N_ALPHA,
        epochs=CALIB_EPOCHS,
        lr=CALIB_LR,
        batch_size=CALIB_BATCH_SIZE,
        device=DEVICE,
        verbose=True,
    )
    calib_estimator.fit(test_statistics=ts_calib, poi=theta_calib.numpy())
    log.info(f'  Done  ({time.time() - t0:.0f}s)')
    save_ckpt(
        {
            'calib_estimator': calib_estimator,
            'ts_calib':        ts_calib,
            'theta_calib':     theta_calib.numpy(),
            'x_calib':         x_calib.numpy(),
        },
        'calib',
    )

calib_key = f'{CONFIDENCE_LEVEL:.2f}'
lf2i_model.calibration_model[calib_key] = calib_estimator
lf2i_model.parameters_calib             = theta_calib
lf2i_model.samples_calib                = x_calib
lf2i_model.test_statistics_calib        = ts_calib


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Inference on held-out stars (or load from checkpoint)
# ═══════════════════════════════════════════════════════════════════════════════
log.info('─' * 64)

if LOAD_INFERENCE_FROM:
    log.info(f'STEP 5  Loading inference checkpoint')
    inf_ckpt           = load_ckpt(LOAD_INFERENCE_FROM)
    confidence_regions = inf_ckpt['confidence_regions']
    hpd_regions        = inf_ckpt['hpd_regions']
    theta_diag_10      = torch.tensor(inf_ckpt['theta_diag_10'], dtype=torch.float32)
    x_diag_10          = torch.tensor(inf_ckpt['x_diag_10'],     dtype=torch.float32)
    ts_diag_10         = inf_ckpt['ts_diag_10']
    eval_grid          = torch.tensor(inf_ckpt['eval_grid'],      dtype=torch.float32)
    diag_sample_idx    = inf_ckpt['diag_sample_idx']
else:
    log.info(f'STEP 5  Inference on {N_INFERENCE_STARS} held-out stars')
    rng             = np.random.default_rng(SEED)
    diag_sample_idx = rng.choice(len(theta_diag), size=N_INFERENCE_STARS, replace=False)
    theta_diag_10   = theta_diag[diag_sample_idx]
    x_diag_10       = x_diag[diag_sample_idx]

    torch.manual_seed(SEED)
    eval_grid = prior.sample((N_EVAL_GRID,))
    log.info(f'  Evaluation grid: {tuple(eval_grid.shape)}')

    log.info('  Computing LF2I confidence regions...')
    t0 = time.time()
    confidence_regions = lf2i_model.inference(
        x=x_diag_10,
        evaluation_grid=eval_grid,
        confidence_level=CONFIDENCE_LEVEL,
        calibration_method='p-values',
        calibration_model=lf2i_model.calibration_model,
        verbose=True,
    )
    log.info(f'  LF2I done  ({time.time() - t0:.0f}s)')
    for i, cr in enumerate(confidence_regions):
        log.info(f'    Star {i + 1:2d}: {len(cr):,} / {N_EVAL_GRID:,} accepted')

    log.info('  Computing HPD credible regions...')
    t0 = time.time()
    hpd_regions = []
    for i in range(N_INFERENCE_STARS):
        achieved, hpd_set = hpd_region(
            posterior=posterior,
            param_grid=eval_grid,
            x=x_diag_10[i],
            credible_level=CONFIDENCE_LEVEL,
            num_level_sets=100_000,
        )
        hpd_regions.append(hpd_set.numpy())
        log.info(
            f'    Star {i + 1:2d}: size={len(hpd_set):,}  '
            f'achieved={achieved:.3f}'
        )
    log.info(f'  HPD done  ({time.time() - t0:.0f}s)')

    log.info('  Evaluating test statistics at true labels...')
    ts_diag_10 = ts.evaluate(
        parameters=theta_diag_10, samples=x_diag_10, mode='critical_values'
    )

    save_ckpt(
        {
            'confidence_regions': confidence_regions,
            'hpd_regions':        hpd_regions,
            'theta_diag_10':      theta_diag_10.numpy(),
            'x_diag_10':          x_diag_10.numpy(),
            'ts_diag_10':         ts_diag_10,
            'diag_sample_idx':    diag_sample_idx,
            'eval_grid':          eval_grid.numpy(),
        },
        'inference',
    )


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Coverage diagnostics (or load from checkpoint)
# ═══════════════════════════════════════════════════════════════════════════════
log.info('─' * 64)

if LOAD_DIAG_FROM:
    log.info(f'STEP 6  Loading diagnostics checkpoint')
    diag_ckpt       = load_ckpt(LOAD_DIAG_FROM)
    diag_params     = diag_ckpt['diag_params']
    mean_cov        = diag_ckpt['mean_cov']
    upper_cov       = diag_ckpt['upper_cov']
    lower_cov       = diag_ckpt['lower_cov']
else:
    log.info(f'STEP 6  Coverage diagnostics  n_eval={N_DIAG_EVAL:,}')
    rng2 = np.random.default_rng(SEED + 2)
    if len(theta_diag) > N_DIAG_EVAL:
        _idx            = rng2.choice(len(theta_diag), size=N_DIAG_EVAL, replace=False)
        theta_diag_eval = theta_diag[_idx]
        x_diag_eval     = x_diag[_idx]
    else:
        theta_diag_eval = theta_diag
        x_diag_eval     = x_diag

    t0 = time.time()
    _, diag_params, mean_cov, upper_cov, lower_cov = lf2i_model.diagnostics(
        region_type='lf2i',
        confidence_level=CONFIDENCE_LEVEL,
        calibration_method='p-values',
        T_double_prime=(theta_diag_eval, x_diag_eval),
        coverage_estimator='cat-gb',
        verbose=True,
    )
    log.info(
        f'  Mean coverage: {mean_cov.mean():.3f}  '
        f'(nominal: {CONFIDENCE_LEVEL:.3f})  ({time.time() - t0:.0f}s)'
    )
    save_ckpt(
        {
            'diag_params':      diag_params,
            'mean_cov':         mean_cov,
            'upper_cov':        upper_cov,
            'lower_cov':        lower_cov,
            'theta_diag_eval':  theta_diag_eval.numpy(),
            'x_diag_eval':      x_diag_eval.numpy(),
        },
        'diag',
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Done
# ═══════════════════════════════════════════════════════════════════════════════
log.info('─' * 64)
log.info('Pipeline complete.')
log.info(f'  Run directory : {os.path.abspath(RUN_DIR)}')
log.info(f'  npe           : {_ckpt_path("npe")}')
log.info(f'  calib         : {_ckpt_path("calib")}')
log.info(f'  inference     : {_ckpt_path("inference")}')
log.info(f'  diag          : {_ckpt_path("diag")}')
log.info('=' * 64)
