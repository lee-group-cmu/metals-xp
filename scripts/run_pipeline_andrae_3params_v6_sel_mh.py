#==================================================
# v6 PIPELINE — SELECTION-EFFECT RUN: METALLICITY-DEPENDENT TRAINING SELECTION
#
# Full pipeline (new NPE + new calibration). The TRAINING SET ONLY is
# thinned with a metallicity-dependent logistic selection function
#     P(keep | M_H) = 1 / (1 + exp(-(M_H - SEL_MH_M0) / SEL_MH_SCALE)),
# which removes low-metallicity stars from training almost entirely
# (P(keep) ~ 0.03 at [M/H] = -1) while calibration, diagnostic, and the
# 21 target stars remain IDENTICAL to the v5 baseline (same seed, same
# split). This emulates a realistic selection effect: the NPE (and its
# empirical KDE prior) inherit the biased training distribution, and
# the amortized calibration corrects the confidence sets against the
# unbiased calibration population.
#
# Companion runs:
#   - andrae_split_v5_3PARAMS_0.68_weight : no-selection reference (same split)
#   - andrae_v6_3p_sel_rand               : size-matched RANDOM-thinning control
# Calibration uses the MULTIMODAL 1/2/3-sigma weight, matching the v6
# flagship calibration variant (andrae_v6_3p_calib_mm3s) so that
# selection-effect comparisons are apples-to-apples.
#
# NOTE ON lf2i VERSION: written against the lf2i *dev* branch as
# installed on wright (pre-2026-06-05 refactor, e.g. commit 278bab5),
# which is the version the completed v5 run used. Do NOT upgrade the
# `parametric-cd` env to current dev HEAD before running: the refactor
# moved ParametricCDFEstimator and broke loss='pinball'.
#==================================================

#==================================================
# Settings
#==================================================

# ── Run identity ──────────────────────────────────────────────────────────────
RUN_NAME = 'andrae_v6_3p_sel_mh'
RUN_DIR  = 'data/runs/andrae_v6_3p_sel_mh'

# ── No base run: this variant trains its own NPE on the SELECTED training set ─
BASE_RUN_NAME = 'andrae_split_v5_3PARAMS_0.68_weight'   # no-selection reference
LOAD_NPE_FROM      = None
LOAD_TS_CALIB_FROM = None

# ── Training-set selection ─────────────────────────────────────────────────────
#   'mh_logistic'  : keep star with prob 1/(1+exp(-(M_H - m0)/s)) — removes
#                    low-metallicity stars from TRAINING ONLY
#   'random_match' : random thinning to the same size as 'mh_logistic' would
#                    produce (control isolating selection *shape* from n_train)
SELECTION_MODE = 'mh_logistic'
SEL_MH_M0      = -0.5     # logistic midpoint in [M/H]
SEL_MH_SCALE   = 0.15     # logistic width in [M/H]
SEL_SEED       = 49       # SEED + 7: keep-mask seed (shared by both sel runs)
SEL_RAND_SEED  = 50       # SEED + 8: subsample seed for 'random_match'

# ── Split setting ─────────────────────────────────────────────────────────────
SPLIT_SETTING = 'split'   # 'split' | 'no_split'

# ── Data ───────────────────────────────────────────────────────────────────────
DATA_PATH = 'data/training_set_complete.parquet'

# ── Parameters to infer & input features ──────────────────────────────────────
PARAMS    = ['LOGG', 'TEFF', 'M_H']     # labels (theta)
PARAM_DIM = 3

# ── Target hold-out (inference examples) ──────────────────────────────────────
SUNLIKE_SOURCE_ID = 4660210013529490176   # index 0 of the target set
N_TARGET_STARS    = 20                     # additional random targets

# ── Split fractions — applied to the non-target pool ─────────────────────────
TRAIN_FRAC = 0.65
CALIB_FRAC = 0.25
DIAG_FRAC  = 0.1

# ── Feature standardization (z-score the 153 features) ───────────────────────
STANDARDIZE_FEATURES = True

# ── Prior (only used if training a new NPE; base run used KDE) ────────────────
USE_EMPIRICAL_PRIOR       = True
EMPIRICAL_PRIOR_BANDWIDTH = 'scott'

# ── NPE — Masked Autoregressive Flow via sbi SNPE (only if not loading) ──────
DENSITY_ESTIMATOR = 'maf'
MAX_EPOCHS        = 1_000
TRAIN_BATCH_SIZE  = 256
STOP_AFTER_EPOCHS = 20
MAF_NUM_TRANSFORMS  = 5
MAF_HIDDEN_FEATURES = 50

# ── Confidence levels: 1, 2, 3 sigma ──────────────────────────────────────────
CONFIDENCE_LEVELS = [0.683, 0.955, 0.997]

# ── Calibration — sigmoid CDF + MULTIMODAL-weighted pinball loss ──────────────
LOSS_FUNCTION    = 'pinball'
WEIGHT_FUNCTION  = 'multimodal'   # 'gaussian' | 'uniform' | 'multimodal'
MM_BANDWIDTH     = 0.01           # per-mode Gaussian bandwidth in alpha-space
CALIB_BANDWIDTH  = 0.01           # (used only for WEIGHT_FUNCTION='gaussian')
CALIB_HIDDEN_DIM = 128
CALIB_N_HIDDEN   = 2
CALIB_ACTIVATION = 'tanh'
CALIB_N_ALPHA    = 8_000
CALIB_EPOCHS     = 1_000
CALIB_LR         = 5e-4
CALIB_BATCH_SIZE = 512
CALIB_SMOOTH_REG = 0.0005
CALIB_NORMALIZE_TS    = 'percentiles'
CALIB_NORMALIZE_THETA = 'mean-std'

# ── Post-calibration — not run for the selection experiments ──────────────────
RECALIBRATE      = False
N_RECAL_HOLDOUT  = 1_000   # must equal min(1000, n_calib // 10) for lf2i parity

# ── Inference (held-out target stars) ─────────────────────────────────────────
N_EVAL_GRID      = 250_000
EVAL_GRID_BUFFER = 0.01
EVAL_GRID_METHOD = 'box_uniform'  # 'box_uniform' | 'delaunay' | 'alpha_shape'

DELAUNAY_HULL_SIZE  = 10_000
DELAUNAY_OVERSAMPLE = 15
ALPHA_SHAPE_ALPHA     = 0.01
ALPHA_SHAPE_HULL_SIZE = 5_000
ALPHA_SHAPE_MAX_TRIES = 100

# ── Coverage diagnostics ──────────────────────────────────────────────────────
N_DIAG_EVAL       = 40_000                              # diagnostic stars
DIAG_CATGB_KWARGS = {'iterations': 300, 'depth': 4}     # cat-gb coverage estimator
                                                        # (fixed for CD & HPD parity)

# ── HPD coverage diagnostics (multi-level; reference for all calib variants) ──
RUN_HPD_COV = True
N_HPD_DIAG  = 40_000        # diagnostic stars for HPD coverage
N_HPD_SAMP  = 2_000         # posterior samples per diagnostic star

# ── Point estimates & set sizes (STEP 7) ──────────────────────────────────────
RUN_PE     = True
N_PE_EVAL  = 4_000          # diagnostic stars for point-estimate comparison
PE_CHUNK   = 20             # stars per grid-evaluation chunk (memory control)
N_PE_SAMP  = 2_000          # posterior samples per star (mean/median estimates)

# Restrict the focal/mode argmax and set-size normalization to the empirical
# label support (alpha-shape of the population labels) — the box-uniform grid
# extends far outside it, where the amortized calibration extrapolates and its
# argmax is meaningless. Mirrors the support masking of the paper figures.
PE_SUPPORT_MASK  = True
PE_SUPPORT_ALPHA = 1.9      # alphashape concavity (as in andrae_figures_3params)
PE_SUPPORT_SUB   = 10_000   # label subsample used to build the support hull

# Resume: default every LOAD_*_FROM (except STEP 7) to this run's own existing
# checkpoints, so a resubmission recomputes only what is missing/stale.
RESUME_FROM_OWN_CKPTS = True

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── Checkpoint loading — set a path (str) to skip the corresponding step ──────
LOAD_CALIB_FROM     = None
LOAD_INFERENCE_FROM = None
LOAD_DIAG_FROM      = None
LOAD_HPD_COV_FROM   = None
LOAD_PE_FROM        = None

#==================================================
# Imports
#==================================================

import os
import sys
import pickle
import logging
import time

import alphashape
import numpy as np
import pandas as pd
import torch
from scipy.spatial import Delaunay
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings('ignore', message='No prior bounds were passed')
warnings.filterwarnings('ignore', message='Prior is lacking mean attribute')
warnings.filterwarnings('ignore', message='Prior is lacking variance attribute')

try:
    from sbi.inference import SNPE
except ImportError:
    from sbi.inference import SNPE_C as SNPE
from sbi.utils import BoxUniform, get_kde, process_prior
from sbi.neural_nets import posterior_nn

from lf2i.inference import LF2I
from lf2i.test_statistics.posterior import Posterior
from lf2i.utils.other_methods import hpd_region
from lf2i.diagnostics.coverage_probability import (
    estimate_coverage_proba,
    compute_indicators_lf2i,
)
try:
    # lf2i dev branch as installed on wright (pre-2026-06-05 refactor)
    from lf2i.calibration.parametric_cd import ParametricCDFEstimator
except ImportError:
    # post-refactor dev HEAD layout. WARNING: at commit a670b15 the refactor
    # renamed WeightedPinballLoss -> QuantileWeightedCRPSLoss without updating
    # the reference, so loss='pinball' raises NameError there. Do not upgrade
    # the env until that is fixed upstream.
    from lf2i.estimators import ParametricCDFEstimator

#==================================================
# Pipeline
#==================================================

RUN_META = dict(
    run_name=RUN_NAME,
    base_run_name=BASE_RUN_NAME,
    split_setting=SPLIT_SETTING,
    seed=SEED,
    confidence_levels=CONFIDENCE_LEVELS,
    weight_function=WEIGHT_FUNCTION,
    loss_function=LOSS_FUNCTION,
    calibration_method='p-values',
    recalibrate=RECALIBRATE,
    n_recal_holdout=N_RECAL_HOLDOUT if RECALIBRATE else None,
    selection_mode=SELECTION_MODE,
    sel_mh_m0=SEL_MH_M0,
    sel_mh_scale=SEL_MH_SCALE,
    params=PARAMS,
    param_dim=PARAM_DIM,
    n_eval_grid=N_EVAL_GRID,
    sunlike_source_id=SUNLIKE_SOURCE_ID,
    n_target_stars=N_TARGET_STARS,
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
log.info(f'  v6 NPE+LF2I  run={RUN_NAME}  selection={SELECTION_MODE}  '
         f'weight={WEIGHT_FUNCTION}  levels={CONFIDENCE_LEVELS}  device={DEVICE}')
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
    log.info(f'  Checkpoint saved -> {path}  ({time.time() - t0:.1f}s)')
    return path

def load_ckpt(path: str) -> dict:
    log.info(f'  Loading checkpoint: {path}')
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def _own_ckpt(tag: str):
    p = _ckpt_path(tag)
    return p if os.path.exists(p) else None

if RESUME_FROM_OWN_CKPTS:
    LOAD_NPE_FROM       = LOAD_NPE_FROM       or _own_ckpt('npe')
    LOAD_CALIB_FROM     = LOAD_CALIB_FROM     or _own_ckpt('calib')
    LOAD_INFERENCE_FROM = LOAD_INFERENCE_FROM or _own_ckpt('inference')
    LOAD_DIAG_FROM      = LOAD_DIAG_FROM      or _own_ckpt('diag_multi')
    LOAD_HPD_COV_FROM   = LOAD_HPD_COV_FROM   or _own_ckpt('hpd_cov_multi')
    # STEP 7 (pe) is intentionally NOT auto-resumed: it recomputes unless
    # LOAD_PE_FROM is set explicitly.
    log.info('  Resume-from-own-checkpoints enabled; steps with existing '
             'checkpoints will be loaded, STEP 7 will recompute.')


# ── Level helpers ──────────────────────────────────────────────────────────────
# lf2i keys its calibration-model dict by f'{level:.2f}' (scalar) or
# 'multiple_levels' (sequence). p-value models are amortized over levels,
# so one fitted estimator is aliased under every key.

def level_key(lvl: float) -> str:
    return f'{lvl:.2f}'

def level_tag(lvl: float) -> str:
    """Unambiguous tag for saving results, e.g. 0.683 -> '683'."""
    return f'{lvl:.3f}'.split('.')[1]


# ── Multimodal weight function (alpha-space) ───────────────────────────────────
# Mixture of Gaussians centered at the miscoverage levels alpha_k = 1 - gamma_k
# for gamma_k in CONFIDENCE_LEVELS. Passed as a callable to the pinball loss:
# the installed ParametricCDFEstimator accepts weight_fn as
# 'uniform' | 'gaussian' | 'beta' | callable(alpha_grid) -> weights.

MM_CENTERS = [1.0 - lvl for lvl in CONFIDENCE_LEVELS]

def multimodal_weight(alpha_grid: torch.Tensor) -> torch.Tensor:
    w = torch.zeros_like(alpha_grid)
    for c in MM_CENTERS:
        w = w + torch.exp(-0.5 * ((alpha_grid - c) / MM_BANDWIDTH) ** 2)
    return w


# ── HPD coverage helper (multi-level) ──────────────────────────────────────────

def compute_hpd_coverage_multi(posterior, theta_eval, x_eval, levels):
    """Per-star indicators: does the level-gamma HPD set contain the truth?

    Computes indicators for ALL levels in one pass (same posterior samples,
    one top-k threshold per level). Returns (indicators (n, n_levels), theta (n, d)).
    """
    theta_eval = np.asarray(theta_eval)
    x_eval     = np.asarray(x_eval)
    _rng  = np.random.default_rng(SEED + 10)
    _hidx = _rng.choice(len(theta_eval), size=min(N_HPD_DIAG, len(theta_eval)),
                        replace=False)
    th = torch.tensor(theta_eval[_hidx], dtype=torch.float32)
    xh = torch.tensor(x_eval[_hidx],     dtype=torch.float32)
    indic = np.zeros((len(_hidx), len(levels)))
    for i in range(len(_hidx)):
        with torch.no_grad():
            _s  = posterior.sample((N_HPD_SAMP,), x=xh[i], show_progress_bars=False)
            _lp = posterior.log_prob(_s, x=xh[i])
            _lt = posterior.log_prob(th[i:i+1], x=xh[i])
        for j, lvl in enumerate(levels):
            _t = torch.topk(_lp, int(lvl * N_HPD_SAMP)).values.min()
            indic[i, j] = 1 if float(_lt) >= float(_t) else 0
        if (i + 1) % 500 == 0:
            log.info(f'    HPD coverage: {i + 1}/{len(_hidx)} stars')
    return indic, th.numpy()


#==================================================
# Data Setup
#==================================================

log.info('─' * 64)
log.info('STEP 1  Load Andrae training set')

df = pd.read_parquet(DATA_PATH)
log.info(f'  Loaded {len(df):,} rows from {DATA_PATH}')

# 153 input features = everything starting with xp_, f_plx_, or c_
FEATURE_COLS = [c for c in df.columns if c.startswith(('xp_', 'f_plx_', 'c_'))]
log.info(f'  Input features: {len(FEATURE_COLS)}')
log.info(f'  Parameters    : {PARAMS}')

need = FEATURE_COLS + PARAMS + ['source_id']
df = df.dropna(subset=need).reset_index(drop=True)
log.info(f'  After dropna: {len(df):,} rows')

X_all = df[FEATURE_COLS].to_numpy(dtype=np.float32)        # (N, 153)
y_all = df[PARAMS].to_numpy(dtype=np.float32)              # (N, PARAM_DIM)
sids  = df['source_id'].to_numpy(dtype=np.int64)
N     = len(df)


#==================================================
# Data Splitting  (identical to v5 — same seed, same fractions)
#==================================================

log.info('─' * 64)
log.info(f'STEP 2  Split  (split_setting={SPLIT_SETTING})')

sun_pos = np.where(sids == SUNLIKE_SOURCE_ID)[0]
if len(sun_pos) == 0:
    raise ValueError(f'Sun-like source_id {SUNLIKE_SOURCE_ID} not found in dataset.')
sun_idx = int(sun_pos[0])

rng        = np.random.default_rng(SEED)
pool       = np.setdiff1d(np.arange(N), [sun_idx])
others     = rng.choice(pool, size=N_TARGET_STARS, replace=False)
target_idx = np.concatenate([[sun_idx], others])           # 21 stars, [0] = Sun
log.info(f'  Target stars held out: {len(target_idx)} (index 0 = Sun-like '
         f'{SUNLIKE_SOURCE_ID})')

remain = np.setdiff1d(np.arange(N), target_idx)
rest_idx, diag_idx = train_test_split(remain, test_size=DIAG_FRAC, random_state=SEED)

if SPLIT_SETTING == 'split':
    train_idx, calib_idx = train_test_split(
        rest_idx, test_size=CALIB_FRAC / (TRAIN_FRAC + CALIB_FRAC), random_state=SEED
    )
elif SPLIT_SETTING == 'no_split':
    train_idx = rest_idx
    calib_idx = rest_idx          # SAME data for train + calib
else:
    raise ValueError(f"SPLIT_SETTING must be 'split' or 'no_split', got '{SPLIT_SETTING}'.")

log.info(f'  Train: {len(train_idx):,}  Calib: {len(calib_idx):,}  '
         f'Diag: {len(diag_idx):,}  Targets: {len(target_idx)}')

# ── Training-set selection (TRAIN ONLY; calib/diag/targets untouched) ─────────
log.info(f'STEP 2b Training-set selection  mode={SELECTION_MODE!r}')
_mh_col   = PARAMS.index('M_H')
_mh_train = y_all[train_idx][:, _mh_col]

def _mh_summary(mh, label):
    qs = np.percentile(mh, [1, 5, 25, 50, 75])
    log.info(f'    {label}: n={len(mh):,}  M_H percentiles '
             f'[1,5,25,50,75]%=[{qs[0]:.2f}, {qs[1]:.2f}, {qs[2]:.2f}, '
             f'{qs[3]:.2f}, {qs[4]:.2f}]  '
             f'frac(M_H<-0.5)={np.mean(mh < -0.5):.3f}  '
             f'frac(M_H<-1.0)={np.mean(mh < -1.0):.4f}')

_mh_summary(_mh_train, 'before selection')

# Keep mask is drawn with the SHARED SEL_SEED in both sel runs, so that
# 'random_match' can reproduce the exact selected-sample size.
_keep_p    = 1.0 / (1.0 + np.exp(-(_mh_train - SEL_MH_M0) / SEL_MH_SCALE))
_rng_sel   = np.random.default_rng(SEL_SEED)
_keep_mask = _rng_sel.uniform(size=len(train_idx)) < _keep_p
n_selected = int(_keep_mask.sum())

if SELECTION_MODE == 'mh_logistic':
    train_idx = train_idx[_keep_mask]
elif SELECTION_MODE == 'random_match':
    _rng_rand = np.random.default_rng(SEL_RAND_SEED)
    train_idx = _rng_rand.choice(train_idx, size=n_selected, replace=False)
else:
    raise ValueError(f"SELECTION_MODE must be 'mh_logistic' or 'random_match', "
                     f"got '{SELECTION_MODE}'.")

_mh_summary(y_all[train_idx][:, _mh_col], 'after  selection')
log.info(f'  Training set: {len(train_idx):,} stars retained '
         f'({len(train_idx) / len(_mh_train):.1%} of the unselected pool)')

if STANDARDIZE_FEATURES:
    feat_mean = X_all[train_idx].mean(axis=0)
    feat_std  = X_all[train_idx].std(axis=0) + 1e-8
    X_std = (X_all - feat_mean) / feat_std
    log.info('  Features z-scored using train-set mean/std')
else:
    feat_mean = np.zeros(X_all.shape[1], dtype=np.float32)
    feat_std  = np.ones(X_all.shape[1], dtype=np.float32)
    X_std = X_all

theta_train = torch.tensor(y_all[train_idx], dtype=torch.float32)
theta_calib = torch.tensor(y_all[calib_idx], dtype=torch.float32)
theta_diag  = torch.tensor(y_all[diag_idx],  dtype=torch.float32)
x_train     = torch.tensor(X_std[train_idx], dtype=torch.float32)
x_calib     = torch.tensor(X_std[calib_idx], dtype=torch.float32)
x_diag      = torch.tensor(X_std[diag_idx],  dtype=torch.float32)

if USE_EMPIRICAL_PRIOR:
    log.info(f'  Prior: KDE (bandwidth={EMPIRICAL_PRIOR_BANDWIDTH!r}) on theta_train')
    _kde  = get_kde(samples=theta_train, bandwidth=EMPIRICAL_PRIOR_BANDWIDTH)
    prior, *_ = process_prior(_kde)
else:
    log.info('  Prior: BoxUniform (5% padding beyond training range)')
    pmin = torch.tensor(y_all[train_idx].min(axis=0), dtype=torch.float32)
    pmax = torch.tensor(y_all[train_idx].max(axis=0), dtype=torch.float32)
    pad  = 0.05 * (pmax - pmin)
    prior = BoxUniform(low=pmin - pad, high=pmax + pad)


#==================================================
# NPE  (loaded from the v5 base run)
#==================================================
log.info('─' * 64)

if LOAD_NPE_FROM:
    log.info(f'STEP 3  Loading NPE checkpoint from base run {BASE_RUN_NAME}')
    npe_ckpt  = load_ckpt(LOAD_NPE_FROM)
    inference = npe_ckpt['inference']
    posterior = npe_ckpt['posterior']
    # Consistency check: the base run must have used the same features/split
    if 'feat_mean' in npe_ckpt:
        _dm = np.max(np.abs(np.asarray(npe_ckpt['feat_mean']) - feat_mean))
        _ds = np.max(np.abs(np.asarray(npe_ckpt['feat_std'])  - feat_std))
        if _dm > 1e-4 or _ds > 1e-4:
            log.warning(f'  Feature standardization mismatch vs base run! '
                        f'max|d_mean|={_dm:.2e}  max|d_std|={_ds:.2e}')
        else:
            log.info('  Feature standardization matches base run.')
else:
    log.info(f'STEP 3  Training NPE  estimator={DENSITY_ESTIMATOR}  '
             f'n={len(theta_train):,}  (split={SPLIT_SETTING})')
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
            'inference':     inference,
            'posterior':     posterior,
            'split_setting': SPLIT_SETTING,
            'theta_train':   theta_train.numpy(),
            'feature_cols':  FEATURE_COLS,
            'feat_mean':     feat_mean,
            'feat_std':      feat_std,
            'prior_type':    'kde' if USE_EMPIRICAL_PRIOR else 'uniform',
        },
        'npe',
    )

ts = Posterior(poi_dim=PARAM_DIM, estimator=inference)
ts.estimator = posterior
ts._estimator_trained['posterior'] = True
lf2i_model = LF2I(test_statistic=ts)


#==================================================
# Calibration  (fresh ts_calib under the selection-trained NPE;
#               multimodal-weight CDF model, matching calib_mm3s)
#==================================================
log.info('─' * 64)

if LOAD_CALIB_FROM:
    log.info('STEP 4  Loading calibration checkpoint')
    calib_ckpt      = load_ckpt(LOAD_CALIB_FROM)
    calib_estimator = calib_ckpt['calib_estimator']
    ts_calib        = calib_ckpt['ts_calib']
    theta_calib     = torch.tensor(calib_ckpt['theta_calib'], dtype=torch.float32)
    x_calib         = torch.tensor(calib_ckpt['x_calib'],     dtype=torch.float32)
    _dev = torch.device(DEVICE)
    if calib_estimator.beta_net_ is not None:
        calib_estimator.beta_net_.to(_dev)
    if calib_estimator.cdf_model_ is not None:
        calib_estimator.cdf_model_.to(_dev)
    calib_estimator.device = _dev
else:
    if LOAD_TS_CALIB_FROM:
        log.info(f'STEP 4  Reusing calibration test statistics from base run '
                 f'{BASE_RUN_NAME}')
        base_calib  = load_ckpt(LOAD_TS_CALIB_FROM)
        ts_calib    = np.asarray(base_calib['ts_calib'])
        theta_calib = torch.tensor(base_calib['theta_calib'], dtype=torch.float32)
        x_calib     = torch.tensor(base_calib['x_calib'],     dtype=torch.float32)
        log.info(f'  ts_calib: n={len(ts_calib):,}  min={ts_calib.min():.2f}  '
                 f'max={ts_calib.max():.2f}')
    else:
        log.info(f'STEP 4  Calibrating  n={len(theta_calib):,}')
        log.info('  Evaluating calibration test statistics...')
        t0       = time.time()
        ts_calib = ts.evaluate(parameters=theta_calib, samples=x_calib,
                               mode='critical_values')
        log.info(f'  ts_calib: min={ts_calib.min():.2f}  max={ts_calib.max():.2f}  '
                 f'({time.time() - t0:.0f}s)')

    # Post-calibration holdout: fit on all but the LAST N_RECAL_HOLDOUT stars so
    # the holdout-quantile alpha adjustment is honest (lf2i takes the holdout
    # from the tail of the calibration arrays).
    if RECALIBRATE:
        _expected = min(1000, len(ts_calib) // 10)
        if N_RECAL_HOLDOUT != _expected:
            raise ValueError(f'N_RECAL_HOLDOUT={N_RECAL_HOLDOUT} but lf2i will hold '
                             f'out {_expected}; set them equal.')
        fit_end = len(ts_calib) - N_RECAL_HOLDOUT
        log.info(f'  Post-calibration: fitting on {fit_end:,} stars, '
                 f'holding out last {N_RECAL_HOLDOUT:,}')
    else:
        fit_end = len(ts_calib)

    if WEIGHT_FUNCTION == 'multimodal':
        weight_fn_arg = multimodal_weight
        log.info(f'  Weight function: multimodal, centers={MM_CENTERS} '
                 f'bandwidth={MM_BANDWIDTH}')
    else:
        weight_fn_arg = WEIGHT_FUNCTION
        log.info(f'  Weight function: {WEIGHT_FUNCTION!r}')

    log.info(f'  Fitting ParametricCDFEstimator...  '
             f'normalize_ts={CALIB_NORMALIZE_TS!r}, normalize_theta={CALIB_NORMALIZE_THETA!r}')
    t0 = time.time()
    calib_estimator = ParametricCDFEstimator(
        acceptance_region='right',
        cdf_model='sigmoid',
        loss=LOSS_FUNCTION,
        weight_fn=weight_fn_arg,
        center=1.0 - CONFIDENCE_LEVELS[0],   # only used by 'gaussian' weight
        bandwidth=CALIB_BANDWIDTH,
        hidden_dim=CALIB_HIDDEN_DIM,
        n_hidden=CALIB_N_HIDDEN,
        activation=CALIB_ACTIVATION,
        n_alpha=CALIB_N_ALPHA,
        epochs=CALIB_EPOCHS,
        lr=CALIB_LR,
        batch_size=CALIB_BATCH_SIZE,
        normalize_ts=CALIB_NORMALIZE_TS,
        normalize_theta=CALIB_NORMALIZE_THETA,
        device=DEVICE,
        verbose=True,
        smooth_reg=CALIB_SMOOTH_REG,
    )
    calib_estimator.fit(test_statistics=ts_calib[:fit_end],
                        poi=theta_calib.numpy()[:fit_end])
    log.info(f'  Done  ({time.time() - t0:.0f}s)')

    # The fitted estimator no longer needs the weight callable; replace it with
    # a string so the checkpoint unpickles anywhere (a function defined in this
    # __main__ script would not be importable from notebooks).
    if callable(calib_estimator.weight_fn):
        calib_estimator.weight_fn = f'callable:{WEIGHT_FUNCTION}'

    save_ckpt(
        {
            'calib_estimator': calib_estimator,
            'ts_calib':        ts_calib,                  # FULL array (incl. holdout)
            'theta_calib':     theta_calib.numpy(),
            'x_calib':         x_calib.numpy(),
            'fit_end':         fit_end,                   # fit used [:fit_end]
            'weight_function': WEIGHT_FUNCTION,
            'mm_centers':      MM_CENTERS if WEIGHT_FUNCTION == 'multimodal' else None,
            'mm_bandwidth':    MM_BANDWIDTH if WEIGHT_FUNCTION == 'multimodal' else None,
            'calib_normalize_ts': CALIB_NORMALIZE_TS,
            'calib_normalize_theta': CALIB_NORMALIZE_THETA,
        },
        'calib',
    )

# Wire the fitted (amortized, level-independent) model into lf2i under every
# level key AND 'multiple_levels' (the key lf2i uses for a sequence of levels).
for lvl in CONFIDENCE_LEVELS:
    lf2i_model.calibration_model[level_key(lvl)] = calib_estimator
lf2i_model.calibration_model['multiple_levels'] = calib_estimator
lf2i_model.parameters_calib      = theta_calib
lf2i_model.samples_calib         = x_calib
lf2i_model.test_statistics_calib = ts_calib

# ── Post-calibration cutoffs: alpha' = Quantile_{holdout p-values}(1 - gamma) ─
if RECALIBRATE:
    _hold = np.hstack([
        np.asarray(ts_calib[-N_RECAL_HOLDOUT:]).reshape(-1, 1),
        theta_calib.numpy()[-N_RECAL_HOLDOUT:],
    ])
    holdout_p_values = calib_estimator.predict_proba(X=_hold)[:, 1]
    alpha_recal = {lvl: float(np.quantile(holdout_p_values, 1.0 - lvl))
                   for lvl in CONFIDENCE_LEVELS}
    for lvl in CONFIDENCE_LEVELS:
        log.info(f'  Post-calibration  level={lvl}: nominal alpha={1-lvl:.4f}  '
                 f'recalibrated alpha={alpha_recal[lvl]:.4f}')
else:
    holdout_p_values = None
    alpha_recal      = None


#==================================================
# Inference (on the 21 held-out target stars, all levels)
#==================================================
log.info('─' * 64)

if LOAD_INFERENCE_FROM:
    log.info('STEP 5  Loading inference checkpoint')
    inf_ckpt = load_ckpt(LOAD_INFERENCE_FROM)
    confidence_regions = inf_ckpt['confidence_regions']
    hpd_regions        = inf_ckpt['hpd_regions']
    focal_points       = inf_ckpt['focal_points']
    theta_diag_10      = torch.tensor(inf_ckpt['theta_diag_10'], dtype=torch.float32)
    x_diag_10          = torch.tensor(inf_ckpt['x_diag_10'],     dtype=torch.float32)
    ts_diag_10         = inf_ckpt['ts_diag_10']
    eval_grid          = torch.tensor(inf_ckpt['eval_grid'],      dtype=torch.float32)
else:
    N_INFERENCE_STARS = len(target_idx)
    log.info(f'STEP 5  Inference on {N_INFERENCE_STARS} target stars '
             f'(index 0 = Sun-like)  levels={CONFIDENCE_LEVELS}')
    theta_diag_10 = torch.tensor(y_all[target_idx], dtype=torch.float32)
    x_diag_10     = torch.tensor(X_std[target_idx], dtype=torch.float32)

    log.info(f'  Building evaluation grid  method={EVAL_GRID_METHOD!r}  n={N_EVAL_GRID:,}')
    _lo = y_all.min(axis=0); _hi = y_all.max(axis=0); _span = _hi - _lo

    if EVAL_GRID_METHOD == 'box_uniform':
        _grid_np = np.random.default_rng(SEED).uniform(
            low=_lo - EVAL_GRID_BUFFER * _span,
            high=_hi + EVAL_GRID_BUFFER * _span,
            size=(N_EVAL_GRID, PARAM_DIM),
        ).astype(np.float32)

    elif EVAL_GRID_METHOD == 'delaunay':
        _rng_grid = np.random.default_rng(SEED)
        _n_hull   = min(N, DELAUNAY_HULL_SIZE)
        _hull_pts = y_all[_rng_grid.choice(N, size=_n_hull, replace=False)]
        _tri      = Delaunay(_hull_pts)
        _cand = _rng_grid.uniform(
            low=_lo - EVAL_GRID_BUFFER * _span, high=_hi + EVAL_GRID_BUFFER * _span,
            size=(N_EVAL_GRID * DELAUNAY_OVERSAMPLE, PARAM_DIM),
        ).astype(np.float32)
        _acc = _cand[_tri.find_simplex(_cand) >= 0]
        _grid_np = (_acc[_rng_grid.choice(len(_acc), size=N_EVAL_GRID, replace=False)]
                    if len(_acc) >= N_EVAL_GRID else _acc)

    elif EVAL_GRID_METHOD == 'alpha_shape':
        np.random.seed(SEED)
        _hull_pts = y_all[np.random.choice(N, size=min(N, ALPHA_SHAPE_HULL_SIZE),
                                           replace=False)]
        _shape = alphashape.alphashape(_hull_pts, ALPHA_SHAPE_ALPHA)
        _use   = not isinstance(_shape, set)
        _pts, _att = [], 0
        _maxt = N_EVAL_GRID * ALPHA_SHAPE_MAX_TRIES
        while len(_pts) < N_EVAL_GRID and _att < _maxt:
            _pt = np.array([np.random.uniform(_lo[d], _hi[d]) for d in range(PARAM_DIM)])
            if (not _use) or _shape.contains(_pt.reshape(1, -1)):
                _pts.append(_pt.tolist())
            _att += 1
        _grid_np = np.array(_pts, dtype=np.float32)
    else:
        raise ValueError(f"Bad EVAL_GRID_METHOD: {EVAL_GRID_METHOD!r}")

    eval_grid = torch.tensor(_grid_np, dtype=torch.float32)
    log.info(f'  Evaluation grid: {tuple(eval_grid.shape)}')
    for _d, _f in enumerate(PARAMS):
        log.info(f'    {_f}: [{eval_grid[:, _d].min():.3f}, {eval_grid[:, _d].max():.3f}]')

    log.info('  Computing LF2I confidence regions (all levels, one p-value pass)...')
    t0 = time.time()
    # confidence_level as a Sequence -> one amortized p-value evaluation,
    # one list of regions per level; also returns the focal point estimates
    # theta^Focal = argmax_theta p_hat(theta | x)  (level-independent).
    regions_by_level_list, focal_points = lf2i_model.inference(
        x=x_diag_10, evaluation_grid=eval_grid,
        confidence_level=list(CONFIDENCE_LEVELS), calibration_method='p-values',
        calibration_model=lf2i_model.calibration_model,
        return_point_estimate=True, verbose=True,
    )
    confidence_regions = {level_key(lvl): regions_by_level_list[j]
                          for j, lvl in enumerate(CONFIDENCE_LEVELS)}
    log.info(f'  LF2I done  ({time.time() - t0:.0f}s)')
    for lvl in CONFIDENCE_LEVELS:
        for i, cr in enumerate(confidence_regions[level_key(lvl)]):
            tag = 'Sun ' if i == 0 else f'St{i:2d}'
            log.info(f'    [{lvl}] {tag}: {len(cr):,} / {N_EVAL_GRID:,} accepted')

    # Post-calibrated regions: same p-values, holdout-adjusted cutoff. Uses
    # lf2i's recalibrate_p_values (holdout = tail of the calibration arrays,
    # which was excluded from the fit above). NOTE: this call trims
    # lf2i_model.parameters_calib etc. in place — do not rely on them below.
    if RECALIBRATE:
        log.info('  Computing POST-CALIBRATED confidence regions...')
        regions_recal_list = lf2i_model.inference(
            x=x_diag_10, evaluation_grid=eval_grid,
            confidence_level=list(CONFIDENCE_LEVELS), calibration_method='p-values',
            calibration_model=lf2i_model.calibration_model,
            recalibrate_p_values=True, verbose=True,
        )
        confidence_regions_recal = {level_key(lvl): regions_recal_list[j]
                                    for j, lvl in enumerate(CONFIDENCE_LEVELS)}
        # sanity: lf2i's holdout quantiles should match ours
        _lf2i_alpha = {lvl: float(np.quantile(lf2i_model.holdout_p_values, 1.0 - lvl))
                       for lvl in CONFIDENCE_LEVELS}
        for lvl in CONFIDENCE_LEVELS:
            if abs(_lf2i_alpha[lvl] - alpha_recal[lvl]) > 1e-8:
                log.warning(f'  recal alpha mismatch at {lvl}: '
                            f'{_lf2i_alpha[lvl]:.6f} vs {alpha_recal[lvl]:.6f}')
    else:
        confidence_regions_recal = None

    log.info('  Computing HPD credible regions (per target star, per level)...')
    t0 = time.time()
    hpd_regions = {}
    for lvl in CONFIDENCE_LEVELS:
        hpd_regions[level_key(lvl)] = []
        for i in range(N_INFERENCE_STARS):
            achieved, hpd_set = hpd_region(
                posterior=posterior, param_grid=eval_grid, x=x_diag_10[i],
                credible_level=lvl, num_level_sets=100_000,
            )
            hpd_regions[level_key(lvl)].append(hpd_set.numpy())
    log.info(f'  HPD regions done  ({time.time() - t0:.0f}s)')

    log.info('  Evaluating test statistics at true labels...')
    ts_diag_10 = ts.evaluate(parameters=theta_diag_10, samples=x_diag_10,
                             mode='critical_values')

    save_ckpt(
        {
            'confidence_regions':       confidence_regions,        # {lvl_key: [arr]*21}
            'confidence_regions_recal': confidence_regions_recal,  # same, post-calibrated
            'hpd_regions':              hpd_regions,               # {lvl_key: [arr]*21}
            'focal_points':             focal_points,              # (21, PARAM_DIM)
            'theta_diag_10':            theta_diag_10.numpy(),
            'x_diag_10':                x_diag_10.numpy(),
            'ts_diag_10':               ts_diag_10,
            'target_source_ids':        sids[target_idx],
            'eval_grid':                eval_grid.numpy(),
            'confidence_levels':        CONFIDENCE_LEVELS,
            'alpha_recal':              alpha_recal,
            'holdout_p_values':         holdout_p_values,
        },
        'inference',
    )


#==================================================
# Diagnostics — LF2I (CD) coverage, all levels (+ post-calibrated)
#==================================================
log.info('─' * 64)

if LOAD_DIAG_FROM:
    log.info('STEP 6  Loading diagnostics checkpoint')
    diag_ckpt = load_ckpt(LOAD_DIAG_FROM)
    theta_diag_eval = torch.tensor(diag_ckpt['theta_diag_eval'], dtype=torch.float32)
    x_diag_eval     = torch.tensor(diag_ckpt['x_diag_eval'],     dtype=torch.float32)
    cd_diag         = diag_ckpt['cd_diag']
else:
    log.info(f'STEP 6  LF2I (CD) coverage diagnostics  n_eval={N_DIAG_EVAL:,}  '
             f'levels={CONFIDENCE_LEVELS}')
    rng2 = np.random.default_rng(SEED + 2)
    if len(theta_diag) > N_DIAG_EVAL:
        _idx            = rng2.choice(len(theta_diag), size=N_DIAG_EVAL, replace=False)
        theta_diag_eval = theta_diag[_idx]
        x_diag_eval     = x_diag[_idx]
    else:
        theta_diag_eval = theta_diag
        x_diag_eval     = x_diag

    # One paired test-statistic evaluation serves every level and both the
    # nominal and post-calibrated cutoffs (p-values are level-amortized).
    log.info('  Evaluating test statistics on diagnostic stars...')
    t0 = time.time()
    ts_diag_eval = ts.evaluate(parameters=theta_diag_eval, samples=x_diag_eval,
                               mode='diagnostics')
    log.info(f'  ts_diag_eval done  ({time.time() - t0:.0f}s)')

    log.info('  Computing p-values on diagnostic stars...')
    p_diag = calib_estimator.predict_proba(
        X=np.hstack([np.asarray(ts_diag_eval).reshape(-1, 1),
                     theta_diag_eval.numpy()])
    )[:, 1]

    cd_diag = {}
    for lvl in CONFIDENCE_LEVELS:
        for recal in ([False, True] if RECALIBRATE else [False]):
            alpha = alpha_recal[lvl] if recal else 1.0 - lvl
            indicators = compute_indicators_lf2i(
                calibration_method='p-values',
                test_statistics=np.asarray(ts_diag_eval),
                parameters=theta_diag_eval.numpy(),
                critical_values=None,
                p_values=p_diag,
                alpha=alpha,
                acceptance_region='right',
                param_dim=PARAM_DIM,
            )
            t0 = time.time()
            _, diag_params, mean_cov, upper_cov, lower_cov = estimate_coverage_proba(
                indicators=indicators,
                parameters=theta_diag_eval.numpy(),
                estimator='cat-gb',
                estimator_kwargs=DIAG_CATGB_KWARGS,
                param_dim=PARAM_DIM,
            )
            key = level_tag(lvl) + ('_recal' if recal else '')
            cd_diag[key] = {
                'level':       lvl,
                'alpha':       alpha,
                'recal':       recal,
                'indicators':  indicators,
                'diag_params': diag_params,
                'mean_cov':    mean_cov,
                'upper_cov':   upper_cov,
                'lower_cov':   lower_cov,
            }
            log.info(f'  CD coverage [{key}]: global={indicators.mean():.3f}  '
                     f'cat-gb mean={mean_cov.mean():.3f}  (nominal: {lvl:.3f})  '
                     f'({time.time() - t0:.0f}s)')

    save_ckpt(
        {
            'cd_diag':          cd_diag,          # {'683': {...}, '683_recal': {...}, ...}
            'ts_diag_eval':     np.asarray(ts_diag_eval),
            'p_diag':           p_diag,
            'theta_diag_eval':  theta_diag_eval.numpy(),
            'x_diag_eval':      x_diag_eval.numpy(),
            'alpha_recal':      alpha_recal,
            'diag_catgb_kwargs': DIAG_CATGB_KWARGS,
        },
        'diag_multi',
    )


#==================================================
# Diagnostics — HPD (credible-region) coverage, all levels
#   This run has its own NPE (selection-trained), so HPD coverage is
#   computed here rather than loaded from the mm3s reference.
#==================================================
log.info('─' * 64)

if LOAD_HPD_COV_FROM:
    log.info('STEP 6b  Loading HPD coverage checkpoint')
    hpd_ckpt = load_ckpt(LOAD_HPD_COV_FROM)
    hpd_cov  = hpd_ckpt['hpd_cov']
elif RUN_HPD_COV:
    log.info(f'STEP 6b  HPD coverage diagnostics  n_diag={N_HPD_DIAG:,}  '
             f'n_samp={N_HPD_SAMP:,}  levels={CONFIDENCE_LEVELS}')
    t0 = time.time()
    hpd_indic_multi, hpd_params = compute_hpd_coverage_multi(
        posterior,
        theta_diag_eval.numpy() if torch.is_tensor(theta_diag_eval) else theta_diag_eval,
        x_diag_eval.numpy() if torch.is_tensor(x_diag_eval) else x_diag_eval,
        CONFIDENCE_LEVELS,
    )
    log.info(f'  HPD sampling done  ({time.time() - t0:.0f}s)')

    hpd_cov = {}
    for j, lvl in enumerate(CONFIDENCE_LEVELS):
        log.info(f'  Fitting HPD coverage estimator (cat-gb) at level {lvl} ...')
        _, hpd_diag_params, hpd_indic_r, _, _ = estimate_coverage_proba(
            indicators=hpd_indic_multi[:, j], parameters=hpd_params,
            estimator='cat-gb', estimator_kwargs=DIAG_CATGB_KWARGS,
            param_dim=PARAM_DIM,
        )
        hpd_cov[level_tag(lvl)] = {
            'level':           lvl,
            'indicators':      hpd_indic_multi[:, j],
            'diag_params':     hpd_diag_params,
            'mean_cov':        hpd_indic_r,
        }
        log.info(f'  HPD coverage [{lvl}]: global={hpd_indic_multi[:, j].mean():.3f}  '
                 f'cat-gb mean={hpd_indic_r.mean():.3f}')

    save_ckpt(
        {
            'hpd_cov':    hpd_cov,           # {'683': {...}, '955': {...}, '997': {...}}
            'hpd_params': hpd_params,
            'n_hpd_samp': N_HPD_SAMP,
            'diag_catgb_kwargs': DIAG_CATGB_KWARGS,
        },
        'hpd_cov_multi',
    )
else:
    log.info('STEP 6b  Skipped (RUN_HPD_COV=False; load from the mm3s reference run)')


#==================================================
# STEP 7 — Point estimates & set sizes (CD vs posterior)
#   CD focal point  : argmax_theta p_hat(theta; x) over the eval grid
#   Posterior mode  : argmax_theta log p_hat(theta | x) over the SAME grid
#   Posterior mean/median : from N_PE_SAMP posterior draws
#   Set sizes       : accepted-grid fraction per level, CD (nominal + recal) & HPD
#==================================================
log.info('─' * 64)

if LOAD_PE_FROM:
    log.info('STEP 7  Loading point-estimate checkpoint')
    pe_ckpt = load_ckpt(LOAD_PE_FROM)
elif RUN_PE:
    log.info(f'STEP 7  Point estimates & set sizes  n_stars={N_PE_EVAL:,}  '
             f'chunk={PE_CHUNK}')
    rng3    = np.random.default_rng(SEED + 3)
    _pe_idx = rng3.choice(len(theta_diag), size=min(N_PE_EVAL, len(theta_diag)),
                          replace=False)
    theta_pe = theta_diag[_pe_idx]                    # truths (n_pe, d)
    x_pe     = x_diag[_pe_idx]
    sids_pe  = sids[diag_idx][_pe_idx]
    n_pe     = len(_pe_idx)
    grid_np  = eval_grid.numpy()
    n_grid   = len(grid_np)

    # Label-support mask over the evaluation grid (see settings). Built from a
    # subsample of the FULL population labels (y_all), so it is identical
    # across all runs regardless of training-set selection.
    if PE_SUPPORT_MASK:
        log.info(f'  Building label-support mask  alpha={PE_SUPPORT_ALPHA}  '
                 f'sub={PE_SUPPORT_SUB:,}')
        t0 = time.time()
        _rng_sup = np.random.default_rng(SEED + 4)
        _sub_sup = y_all[_rng_sup.choice(N, size=min(PE_SUPPORT_SUB, N),
                                         replace=False)].astype(np.float64)
        _hull = None
        try:
            _hull = alphashape.alphashape(_sub_sup, PE_SUPPORT_ALPHA)
            # VALIDATE: trimesh.contains() silently returns garbage (often
            # all-False) on a non-watertight 3D mesh — the label sample itself
            # must be classified inside, else the hull is unusable.
            _frac_in = float(np.mean(np.asarray(
                _hull.contains(_sub_sup[:2000]), dtype=bool)))
            if _frac_in < 0.90:
                log.warning(f'  alpha-shape hull rejected (classifies only '
                            f'{_frac_in:.0%} of its own label sample as inside)')
                _hull = None
        except Exception as _e:
            log.warning(f'  alphashape failed ({_e})')
            _hull = None
        if _hull is not None:
            support_mask = np.asarray(_hull.contains(grid_np.astype(np.float64)),
                                      dtype=bool)
        else:
            log.warning('  Falling back to Delaunay (convex) hull for the '
                        'support mask')
            support_mask = Delaunay(_sub_sup).find_simplex(grid_np) >= 0
        if support_mask.sum() < 1_000:
            log.warning('  Support mask nearly empty even after fallback; '
                        'disabling masking')
            support_mask = np.ones(n_grid, dtype=bool)
        log.info(f'  Support mask: {support_mask.sum():,}/{n_grid:,} grid points '
                 f'in support  ({time.time() - t0:.0f}s)')
    else:
        support_mask = np.ones(n_grid, dtype=bool)
    sup_idx = np.where(support_mask)[0]
    n_sup   = len(sup_idx)

    pe_focal    = np.zeros((n_pe, PARAM_DIM), dtype=np.float64)   # CD point estimate
    pe_focal_raw = np.zeros((n_pe, PARAM_DIM), dtype=np.float64)  # unmasked (diagnostic)
    pe_mode     = np.zeros((n_pe, PARAM_DIM), dtype=np.float64)   # posterior grid-mode
    pe_mean     = np.zeros((n_pe, PARAM_DIM), dtype=np.float64)   # posterior mean
    pe_median   = np.zeros((n_pe, PARAM_DIM), dtype=np.float64)   # posterior median
    cd_sizes    = {level_tag(l): np.zeros(n_pe) for l in CONFIDENCE_LEVELS}
    cd_sizes_rc = ({level_tag(l): np.zeros(n_pe) for l in CONFIDENCE_LEVELS}
                   if RECALIBRATE else None)
    hpd_sizes   = {level_tag(l): np.zeros(n_pe) for l in CONFIDENCE_LEVELS}

    t0 = time.time()
    for c0 in range(0, n_pe, PE_CHUNK):
        c1 = min(c0 + PE_CHUNK, n_pe)
        xc = x_pe[c0:c1]

        # log-posterior of every grid point for each star in the chunk
        ts_grid = ts.evaluate(parameters=eval_grid, samples=xc,
                              mode='confidence_sets')               # (chunk, n_grid)
        ts_grid = np.asarray(ts_grid)

        # amortized p-values on the same grid (input = [lambda | theta])
        _X = np.hstack([ts_grid.reshape(-1, 1),
                        np.tile(grid_np, (c1 - c0, 1))])
        p_grid = calib_estimator.predict_proba(X=_X)[:, 1].reshape(c1 - c0, n_grid)

        # point estimates from the two surfaces — argmax restricted to the
        # label support (raw, unrestricted argmax kept for diagnostics)
        _p_sup, _t_sup  = p_grid[:, sup_idx], ts_grid[:, sup_idx]
        pe_focal[c0:c1]     = grid_np[sup_idx[np.argmax(_p_sup, axis=1)]]
        pe_mode[c0:c1]      = grid_np[sup_idx[np.argmax(_t_sup, axis=1)]]
        pe_focal_raw[c0:c1] = grid_np[np.argmax(p_grid, axis=1)]

        # CD set sizes: fraction of IN-SUPPORT grid points with p >= alpha
        for lvl in CONFIDENCE_LEVELS:
            cd_sizes[level_tag(lvl)][c0:c1] = (_p_sup >= 1.0 - lvl).mean(axis=1)
            if RECALIBRATE:
                cd_sizes_rc[level_tag(lvl)][c0:c1] = \
                    (_p_sup >= alpha_recal[lvl]).mean(axis=1)

        # HPD set sizes on the same in-support grid: smallest set of grid
        # points whose normalized posterior mass reaches the credible level
        # (same definition as lf2i's hpd_region, computed directly)
        for r in range(c1 - c0):
            lp   = _t_sup[r] - _t_sup[r].max()
            w    = np.exp(lp); w /= w.sum()
            cums = np.cumsum(np.sort(w)[::-1])
            for lvl in CONFIDENCE_LEVELS:
                hpd_sizes[level_tag(lvl)][c0 + r] = \
                    (np.searchsorted(cums, lvl) + 1) / n_sup

        # posterior mean/median from samples
        for r in range(c1 - c0):
            with torch.no_grad():
                _s = posterior.sample((N_PE_SAMP,), x=xc[r],
                                      show_progress_bars=False).numpy()
            pe_mean[c0 + r]   = _s.mean(axis=0)
            pe_median[c0 + r] = np.median(_s, axis=0)

        if (c1 // PE_CHUNK) % 10 == 0 or c1 == n_pe:
            _el = time.time() - t0
            log.info(f'    PE: {c1}/{n_pe} stars  ({_el:.0f}s elapsed, '
                     f'{_el / c1 * (n_pe - c1):.0f}s remaining)')

    pe_ckpt = {
        'theta_pe':     theta_pe.numpy(),      # truths
        'source_ids':   sids_pe,
        'pe_focal':     pe_focal,              # CD point estimates (support-masked)
        'pe_focal_raw': pe_focal_raw,          # unmasked argmax (diagnostic only)
        'pe_mode':      pe_mode,               # posterior grid-mode (support-masked)
        'pe_mean':      pe_mean,
        'pe_median':    pe_median,
        'cd_sizes':     cd_sizes,              # in-support accepted fraction per level
        'cd_sizes_recal': cd_sizes_rc,
        'hpd_sizes':    hpd_sizes,
        'confidence_levels': CONFIDENCE_LEVELS,
        'n_eval_grid':  n_grid,
        'support_masked': bool(PE_SUPPORT_MASK),
        'n_support':    int(n_sup),
        'pe_support_alpha': PE_SUPPORT_ALPHA if PE_SUPPORT_MASK else None,
        'pe_index_seed': SEED + 3,
    }
    save_ckpt(pe_ckpt, 'pe')

    for _d, _f in enumerate(PARAMS):
        _ef = np.abs(pe_focal[:, _d] - theta_pe.numpy()[:, _d])
        _em = np.abs(pe_mode[:, _d]  - theta_pe.numpy()[:, _d])
        log.info(f'  MAE {_f}:  CD focal={_ef.mean():.4f}  post. mode={_em.mean():.4f}  '
                 f'(CD lower: {np.mean(_ef < _em):.1%})')
else:
    log.info('STEP 7  Skipped (RUN_PE=False)')


log.info('─' * 64)
log.info('Pipeline complete.')
log.info(f'  Run directory : {os.path.abspath(RUN_DIR)}')
log.info(f'  base NPE      : {LOAD_NPE_FROM}')
log.info(f'  calib         : {_ckpt_path("calib")}')
log.info(f'  inference     : {_ckpt_path("inference")}')
log.info(f'  diag_multi    : {_ckpt_path("diag_multi")}')
log.info(f'  hpd_cov_multi : {_ckpt_path("hpd_cov_multi")}')
log.info(f'  pe            : {_ckpt_path("pe")}')
log.info('=' * 64)
