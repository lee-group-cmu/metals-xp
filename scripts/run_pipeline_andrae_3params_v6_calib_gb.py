#==================================================
# v6 PIPELINE — CALIBRATION VARIANT: CRITICAL VALUES via GRADIENT BOOSTING
#
# Reuses the v5 NPE and calibration test statistics
# (andrae_split_v5_3PARAMS_0.68_weight) and calibrates via NONPARAMETRIC
# QUANTILE REGRESSION of the test statistic on theta (lf2i
# `calibration_method='critical-values'`) using CatBoost gradient
# boosting: one quantile regressor per sigma level, estimating the
# alpha = 1 - gamma conditional quantile c_alpha(theta) of
# lambda(X; theta) (acceptance region is on the RIGHT of the cutoff).
# Confidence set: C(x) = { theta : lambda(x; theta) >= c_alpha(theta) }.
#
# No focal-point estimate exists for critical-values calibration
# (p-values only), so STEP 7 computes CD set sizes only; point
# estimates and HPD quantities are owned by the p-value variants
# (mm3s / unif) which share the same NPE.
#
# NOTE ON lf2i VERSION: written against the lf2i *dev* branch as
# installed on wright (pre-2026-06-05 refactor). Do NOT upgrade the
# `parametric-cd` env before running.
#==================================================

#==================================================
# Settings
#==================================================

# ── Run identity ──────────────────────────────────────────────────────────────
RUN_NAME = 'andrae_v6_3p_calib_gb'
RUN_DIR  = 'data/runs/andrae_v6_3p_calib_gb'

# ── Base run to reuse (NPE + calibration test statistics) ─────────────────────
BASE_RUN_NAME = 'andrae_split_v5_3PARAMS_0.68_weight'
BASE_RUN_DIR  = 'data/runs/andrae_split_v5_3PARAMS_0.68_weight'
LOAD_NPE_FROM      = f'{BASE_RUN_DIR}/{BASE_RUN_NAME}_npe.pkl'
LOAD_TS_CALIB_FROM = f'{BASE_RUN_DIR}/{BASE_RUN_NAME}_calib.pkl'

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

# ── Confidence levels: 1, 2, 3 sigma ──────────────────────────────────────────
CONFIDENCE_LEVELS = [0.683, 0.955, 0.997]

# ── Calibration — quantile regression (critical values) ───────────────────────
QR_ALGORITHM = 'cat-gb'
# Explicit hyperparameters (no CV search) for predictable runtime; capacity in
# the range favored by lf2i's default randomized search.
QR_KWARGS    = {'iterations': 700, 'depth': 7, 'learning_rate': 0.1}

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

# ── Set sizes (STEP 7; CD only — see header) ──────────────────────────────────
RUN_PE     = True
N_PE_EVAL  = 4_000          # diagnostic stars for set-size evaluation
PE_CHUNK   = 20             # stars per grid-evaluation chunk (memory control)

# Restrict set-size normalization to the empirical label support (alpha-shape
# of the population labels) — the box-uniform grid extends far outside it.
# Mirrors the support masking of the paper figures.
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

from lf2i.inference import LF2I
from lf2i.test_statistics.posterior import Posterior
from lf2i.calibration.critical_values import train_qr_algorithm
from lf2i.utils.calibration_diagnostics_inputs import preprocess_predict_quantile_regression
from lf2i.utils.other_methods import hpd_region
from lf2i.diagnostics.coverage_probability import (
    estimate_coverage_proba,
    compute_indicators_lf2i,
)

#==================================================
# Pipeline
#==================================================

RUN_META = dict(
    run_name=RUN_NAME,
    base_run_name=BASE_RUN_NAME,
    split_setting=SPLIT_SETTING,
    seed=SEED,
    confidence_levels=CONFIDENCE_LEVELS,
    calibration_method='critical-values',
    qr_algorithm=QR_ALGORITHM,
    qr_kwargs=QR_KWARGS,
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
log.info(f'  v6 NPE+LF2I  run={RUN_NAME}  calib=critical-values/{QR_ALGORITHM}  '
         f'levels={CONFIDENCE_LEVELS}  device={DEVICE}')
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
    LOAD_CALIB_FROM     = LOAD_CALIB_FROM     or _own_ckpt('calib')
    LOAD_INFERENCE_FROM = LOAD_INFERENCE_FROM or _own_ckpt('inference')
    LOAD_DIAG_FROM      = LOAD_DIAG_FROM      or _own_ckpt('diag_multi')
    # STEP 7 (pe) is intentionally NOT auto-resumed: it recomputes unless
    # LOAD_PE_FROM is set explicitly.
    log.info('  Resume-from-own-checkpoints enabled; steps with existing '
             'checkpoints will be loaded, STEP 7 will recompute.')


# ── Level helpers ──────────────────────────────────────────────────────────────

def level_key(lvl: float) -> str:
    return f'{lvl:.2f}'          # lf2i's calibration-model dict key

def level_tag(lvl: float) -> str:
    return f'{lvl:.3f}'.split('.')[1]   # unambiguous tag, e.g. 0.683 -> '683'


def predict_critical_values(qr_model, theta_np: np.ndarray) -> np.ndarray:
    """Level-alpha conditional quantile c_alpha(theta) from a fitted regressor."""
    out = qr_model.predict(
        preprocess_predict_quantile_regression(theta_np, qr_model, PARAM_DIM)
    )
    return np.asarray(out).reshape(len(theta_np), -1)[:, 0]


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
    calib_idx = rest_idx
else:
    raise ValueError(f"SPLIT_SETTING must be 'split' or 'no_split', got '{SPLIT_SETTING}'.")

log.info(f'  Train: {len(train_idx):,}  Calib: {len(calib_idx):,}  '
         f'Diag: {len(diag_idx):,}  Targets: {len(target_idx)}')

if STANDARDIZE_FEATURES:
    feat_mean = X_all[train_idx].mean(axis=0)
    feat_std  = X_all[train_idx].std(axis=0) + 1e-8
    X_std = (X_all - feat_mean) / feat_std
    log.info('  Features z-scored using train-set mean/std')
else:
    feat_mean = np.zeros(X_all.shape[1], dtype=np.float32)
    feat_std  = np.ones(X_all.shape[1], dtype=np.float32)
    X_std = X_all

theta_calib = torch.tensor(y_all[calib_idx], dtype=torch.float32)
theta_diag  = torch.tensor(y_all[diag_idx],  dtype=torch.float32)
x_calib     = torch.tensor(X_std[calib_idx], dtype=torch.float32)
x_diag      = torch.tensor(X_std[diag_idx],  dtype=torch.float32)


#==================================================
# NPE  (loaded from the v5 base run)
#==================================================
log.info('─' * 64)

log.info(f'STEP 3  Loading NPE checkpoint from base run {BASE_RUN_NAME}')
npe_ckpt  = load_ckpt(LOAD_NPE_FROM)
inference = npe_ckpt['inference']
posterior = npe_ckpt['posterior']
if 'feat_mean' in npe_ckpt:
    _dm = np.max(np.abs(np.asarray(npe_ckpt['feat_mean']) - feat_mean))
    _ds = np.max(np.abs(np.asarray(npe_ckpt['feat_std'])  - feat_std))
    if _dm > 1e-4 or _ds > 1e-4:
        log.warning(f'  Feature standardization mismatch vs base run! '
                    f'max|d_mean|={_dm:.2e}  max|d_std|={_ds:.2e}')
    else:
        log.info('  Feature standardization matches base run.')

ts = Posterior(poi_dim=PARAM_DIM, estimator=inference)
ts.estimator = posterior
ts._estimator_trained['posterior'] = True
lf2i_model = LF2I(test_statistic=ts)


#==================================================
# Calibration — quantile regression of ts on theta (one model per level)
#==================================================
log.info('─' * 64)

if LOAD_CALIB_FROM:
    log.info('STEP 4  Loading calibration checkpoint')
    calib_ckpt  = load_ckpt(LOAD_CALIB_FROM)
    qr_models   = calib_ckpt['qr_models']
    ts_calib    = calib_ckpt['ts_calib']
    theta_calib = torch.tensor(calib_ckpt['theta_calib'], dtype=torch.float32)
    x_calib     = torch.tensor(calib_ckpt['x_calib'],     dtype=torch.float32)
else:
    log.info(f'STEP 4  Reusing calibration test statistics from base run '
             f'{BASE_RUN_NAME}')
    base_calib  = load_ckpt(LOAD_TS_CALIB_FROM)
    ts_calib    = np.asarray(base_calib['ts_calib'])
    theta_calib = torch.tensor(base_calib['theta_calib'], dtype=torch.float32)
    x_calib     = torch.tensor(base_calib['x_calib'],     dtype=torch.float32)
    log.info(f'  ts_calib: n={len(ts_calib):,}  min={ts_calib.min():.2f}  '
             f'max={ts_calib.max():.2f}')

    # Acceptance region is on the RIGHT of the cutoff (Posterior test statistic:
    # accept when the log-posterior is large), so the level-gamma critical value
    # is the alpha = 1 - gamma conditional quantile of lambda | theta.
    qr_models = {}
    for lvl in CONFIDENCE_LEVELS:
        alpha = 1.0 - lvl
        log.info(f'  Fitting {QR_ALGORITHM} quantile regressor  level={lvl}  '
                 f'alpha={alpha:.4f}  kwargs={QR_KWARGS}')
        t0 = time.time()
        qr_models[level_key(lvl)] = train_qr_algorithm(
            test_statistics=ts_calib,
            parameters=theta_calib.numpy(),
            algorithm=QR_ALGORITHM,
            algorithm_kwargs=dict(QR_KWARGS),
            alpha=alpha,
            param_dim=PARAM_DIM,
            verbose=True,
            n_jobs=-2,
        )
        log.info(f'  Done  ({time.time() - t0:.0f}s)')

    save_ckpt(
        {
            'qr_models':    qr_models,            # {lvl_key: fitted regressor}
            'ts_calib':     ts_calib,
            'theta_calib':  theta_calib.numpy(),
            'x_calib':      x_calib.numpy(),
            'qr_algorithm': QR_ALGORITHM,
            'qr_kwargs':    QR_KWARGS,
        },
        'calib',
    )

# Wire the per-level quantile regressors into lf2i (scalar-level keys only —
# no 'multiple_levels' entry, so diagnostics resolves the per-level models).
for lvl in CONFIDENCE_LEVELS:
    lf2i_model.calibration_model[level_key(lvl)] = qr_models[level_key(lvl)]
lf2i_model.parameters_calib      = theta_calib
lf2i_model.samples_calib         = x_calib
lf2i_model.test_statistics_calib = ts_calib


#==================================================
# Inference (on the 21 held-out target stars, per level)
#==================================================
log.info('─' * 64)

if LOAD_INFERENCE_FROM:
    log.info('STEP 5  Loading inference checkpoint')
    inf_ckpt = load_ckpt(LOAD_INFERENCE_FROM)
    confidence_regions = inf_ckpt['confidence_regions']
    hpd_regions        = inf_ckpt['hpd_regions']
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

    log.info('  Computing LF2I confidence regions (critical values, per level)...')
    confidence_regions = {}
    for lvl in CONFIDENCE_LEVELS:
        t0 = time.time()
        confidence_regions[level_key(lvl)] = lf2i_model.inference(
            x=x_diag_10, evaluation_grid=eval_grid,
            confidence_level=lvl, calibration_method='critical-values',
            calibration_model=lf2i_model.calibration_model, verbose=True,
        )
        log.info(f'  LF2I level {lvl} done  ({time.time() - t0:.0f}s)')
        for i, cr in enumerate(confidence_regions[level_key(lvl)]):
            tag = 'Sun ' if i == 0 else f'St{i:2d}'
            log.info(f'    [{lvl}] {tag}: {len(cr):,} / {N_EVAL_GRID:,} accepted')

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
            'confidence_regions': confidence_regions,   # {lvl_key: [arr]*21}
            'hpd_regions':        hpd_regions,          # {lvl_key: [arr]*21}
            'theta_diag_10':      theta_diag_10.numpy(),
            'x_diag_10':          x_diag_10.numpy(),
            'ts_diag_10':         ts_diag_10,
            'target_source_ids':  sids[target_idx],
            'eval_grid':          eval_grid.numpy(),
            'confidence_levels':  CONFIDENCE_LEVELS,
        },
        'inference',
    )


#==================================================
# Diagnostics — LF2I (CD) coverage via critical values, all levels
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

    # One paired test-statistic evaluation serves every level.
    log.info('  Evaluating test statistics on diagnostic stars...')
    t0 = time.time()
    ts_diag_eval = ts.evaluate(parameters=theta_diag_eval, samples=x_diag_eval,
                               mode='diagnostics')
    log.info(f'  ts_diag_eval done  ({time.time() - t0:.0f}s)')

    cd_diag = {}
    for lvl in CONFIDENCE_LEVELS:
        cv_diag = predict_critical_values(qr_models[level_key(lvl)],
                                          theta_diag_eval.numpy())
        indicators = compute_indicators_lf2i(
            calibration_method='critical-values',
            test_statistics=np.asarray(ts_diag_eval),
            parameters=theta_diag_eval.numpy(),
            critical_values=cv_diag,
            p_values=None,
            alpha=None,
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
        cd_diag[level_tag(lvl)] = {
            'level':       lvl,
            'recal':       False,
            'indicators':  indicators,
            'diag_params': diag_params,
            'mean_cov':    mean_cov,
            'upper_cov':   upper_cov,
            'lower_cov':   lower_cov,
        }
        log.info(f'  CD coverage [{level_tag(lvl)}]: global={indicators.mean():.3f}  '
                 f'cat-gb mean={mean_cov.mean():.3f}  (nominal: {lvl:.3f})  '
                 f'({time.time() - t0:.0f}s)')

    save_ckpt(
        {
            'cd_diag':          cd_diag,          # {'683': {...}, '955': {...}, '997': {...}}
            'ts_diag_eval':     np.asarray(ts_diag_eval),
            'theta_diag_eval':  theta_diag_eval.numpy(),
            'x_diag_eval':      x_diag_eval.numpy(),
            'diag_catgb_kwargs': DIAG_CATGB_KWARGS,
        },
        'diag_multi',
    )


#==================================================
# STEP 7 — CD set sizes (accepted-grid fraction per level)
#   Point estimates and HPD quantities are owned by the p-value variants
#   (same NPE): see andrae_v6_3p_calib_mm3s.
#==================================================
log.info('─' * 64)

if LOAD_PE_FROM:
    log.info('STEP 7  Loading set-size checkpoint')
    pe_ckpt = load_ckpt(LOAD_PE_FROM)
elif RUN_PE:
    log.info(f'STEP 7  CD set sizes  n_stars={N_PE_EVAL:,}  chunk={PE_CHUNK}')
    rng3    = np.random.default_rng(SEED + 3)   # same stars as the p-value variants
    _pe_idx = rng3.choice(len(theta_diag), size=min(N_PE_EVAL, len(theta_diag)),
                          replace=False)
    theta_pe = theta_diag[_pe_idx]
    x_pe     = x_diag[_pe_idx]
    sids_pe  = sids[diag_idx][_pe_idx]
    n_pe     = len(_pe_idx)
    grid_np  = eval_grid.numpy()
    n_grid   = len(grid_np)

    # Label-support mask over the evaluation grid (see settings). Built from a
    # subsample of the FULL population labels, identical across all runs.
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

    # Critical values on the grid: one prediction pass per level.
    cv_grid = {}
    for lvl in CONFIDENCE_LEVELS:
        cv_grid[level_tag(lvl)] = predict_critical_values(
            qr_models[level_key(lvl)], grid_np)

    cd_sizes = {level_tag(l): np.zeros(n_pe) for l in CONFIDENCE_LEVELS}

    t0 = time.time()
    for c0 in range(0, n_pe, PE_CHUNK):
        c1 = min(c0 + PE_CHUNK, n_pe)
        xc = x_pe[c0:c1]
        ts_grid = np.asarray(ts.evaluate(parameters=eval_grid, samples=xc,
                                         mode='confidence_sets'))   # (chunk, n_grid)
        for lvl in CONFIDENCE_LEVELS:
            cd_sizes[level_tag(lvl)][c0:c1] = \
                (ts_grid[:, sup_idx] >=
                 cv_grid[level_tag(lvl)][sup_idx][None, :]).mean(axis=1)
        if (c1 // PE_CHUNK) % 10 == 0 or c1 == n_pe:
            _el = time.time() - t0
            log.info(f'    sizes: {c1}/{n_pe} stars  ({_el:.0f}s elapsed, '
                     f'{_el / c1 * (n_pe - c1):.0f}s remaining)')

    pe_ckpt = {
        'theta_pe':          theta_pe.numpy(),
        'source_ids':        sids_pe,
        'cd_sizes':          cd_sizes,          # in-support accepted fraction
        'confidence_levels': CONFIDENCE_LEVELS,
        'n_eval_grid':       n_grid,
        'support_masked':    bool(PE_SUPPORT_MASK),
        'n_support':         int(n_sup),
        'pe_support_alpha':  PE_SUPPORT_ALPHA if PE_SUPPORT_MASK else None,
        'pe_index_seed':     SEED + 3,
    }
    save_ckpt(pe_ckpt, 'pe')
else:
    log.info('STEP 7  Skipped (RUN_PE=False)')


log.info('─' * 64)
log.info('Pipeline complete.')
log.info(f'  Run directory : {os.path.abspath(RUN_DIR)}')
log.info(f'  base NPE      : {LOAD_NPE_FROM}')
log.info(f'  calib         : {_ckpt_path("calib")}')
log.info(f'  inference     : {_ckpt_path("inference")}')
log.info(f'  diag_multi    : {_ckpt_path("diag_multi")}')
log.info(f'  pe            : {_ckpt_path("pe")}')
log.info('=' * 64)
