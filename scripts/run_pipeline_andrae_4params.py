#==================================================
# Settings
#==================================================

# ── Run identity ──────────────────────────────────────────────────────────────
RUN_NAME = 'andrae_no_split_v2_4PARAMS_SUBSAMPLE'
RUN_DIR  = 'data/runs/andrae_no_split_v2_4PARAMS_SUBSAMPLE'

# ── Split setting ─────────────────────────────────────────────────────────────
#   'split'    : train and calibration use disjoint subsets
#   'no_split' : train and calibration use the SAME data
SPLIT_SETTING = 'no_split'   # 'split' | 'no_split'

# ── Data ───────────────────────────────────────────────────────────────────────
DATA_PATH = 'data/training_set_complete.parquet'

# ── Parameters to infer & input features ──────────────────────────────────────
PARAMS    = ['LOGG', 'TEFF', 'M_H', 'ALPHA_M']     # labels (theta)
PARAM_DIM = 4

# ── Target hold-out (inference examples) ──────────────────────────────────────
SUNLIKE_SOURCE_ID = 4660210013529490176   # index 0 of the target set
N_TARGET_STARS    = 20                     # additional random targets

# ── Split fractions — applied to the non-target pool ─────────────────────────
TRAIN_FRAC = 0.60
CALIB_FRAC = 0.3
DIAG_FRAC  = 0.1

# ── Feature standardization (z-score the 153 features) ───────────────────────
STANDARDIZE_FEATURES = True

# ── Quick-test subsampling ────────────────────────────────────────────────────
SUBSAMPLE = True
SUB_PROP  = 0.075

# ── Prior ─────────────────────────────────────────────────────────────────────
USE_EMPIRICAL_PRIOR       = True
EMPIRICAL_PRIOR_BANDWIDTH = 'scott'

# ── NPE — Masked Autoregressive Flow via sbi SNPE ─────────────────────────────
DENSITY_ESTIMATOR = 'maf'
MAX_EPOCHS        = 1_000
TRAIN_BATCH_SIZE  = 256
STOP_AFTER_EPOCHS = 20
MAF_NUM_TRANSFORMS  = 5
MAF_HIDDEN_FEATURES = 50

# ── Calibration — sigmoid CDF + Gaussian-weighted pinball loss ────────────────
CONFIDENCE_LEVEL = 0.90
LOSS_FUNCTION    = 'pinball'
WEIGHT_FUNCTION  = 'gaussian'
CALIB_BANDWIDTH  = 0.01
CALIB_HIDDEN_DIM = 128
CALIB_N_HIDDEN   = 2
CALIB_ACTIVATION = 'tanh'
CALIB_N_ALPHA    = 8_000
CALIB_EPOCHS     = 250
CALIB_LR         = 5e-4
CALIB_BATCH_SIZE = 512
CALIB_SMOOTH_REG = 0.0005
CALIB_NORMALIZE_TS    = 'percentiles'
CALIB_NORMALIZE_THETA = 'mean-std'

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
N_DIAG_EVAL = 2_500          # diagnostic stars for LF2I (CD) coverage

# ── HPD coverage diagnostics ──────────────────────────────────────────────────
N_HPD_DIAG     = 2_500         # diagnostic stars for HPD coverage
N_HPD_SAMP     = 1_000         # posterior samples per diagnostic star
HPD_COV_ESTIMATOR        = 'cat-gb'
HPD_COV_ESTIMATOR_KWARGS = {'iterations': 300, 'depth': 4}

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── Checkpoint loading — set a path (str) to skip the corresponding step ──────
LOAD_NPE_FROM       = None
LOAD_CALIB_FROM     = None
LOAD_INFERENCE_FROM = None
LOAD_DIAG_FROM      = None
LOAD_HPD_COV_FROM   = None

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
from lf2i.calibration.parametric_cd import ParametricCDFEstimator
from lf2i.utils.other_methods import hpd_region
from lf2i.diagnostics.coverage_probability import estimate_coverage_proba

#==================================================
# Pipeline
#==================================================

RUN_META = dict(
    run_name=RUN_NAME,
    split_setting=SPLIT_SETTING,
    seed=SEED,
    confidence_level=CONFIDENCE_LEVEL,
    subsample=SUBSAMPLE,
    sub_prop=SUB_PROP if SUBSAMPLE else None,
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
log.info(f'  Andrae NPE+LF2I  run={RUN_NAME}  split={SPLIT_SETTING}  device={DEVICE}')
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


# ── HPD coverage helper ────────────────────────────────────────────────────────

def compute_hpd_coverage(posterior, theta_eval, x_eval):
    """Per-star indicator: does the (CONFIDENCE_LEVEL) HPD set contain the truth?"""
    theta_eval = np.asarray(theta_eval)
    x_eval     = np.asarray(x_eval)
    _rng  = np.random.default_rng(SEED + 10)
    _hidx = _rng.choice(len(theta_eval), size=min(N_HPD_DIAG, len(theta_eval)),
                        replace=False)
    th = torch.tensor(theta_eval[_hidx], dtype=torch.float32)
    xh = torch.tensor(x_eval[_hidx],     dtype=torch.float32)
    indic = np.zeros(len(_hidx))
    for i in range(len(_hidx)):
        with torch.no_grad():
            _s  = posterior.sample((N_HPD_SAMP,), x=xh[i])
            _lp = posterior.log_prob(_s, x=xh[i])
            _lt = posterior.log_prob(th[i:i+1], x=xh[i])
        _t = torch.topk(_lp, int(CONFIDENCE_LEVEL * N_HPD_SAMP)).values.min()
        indic[i] = 1 if float(_lt) >= float(_t) else 0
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
# Data Splitting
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
if SPLIT_SETTING == 'no_split':
    log.info('  (train and calibration sets are identical)')

if STANDARDIZE_FEATURES:
    feat_mean = X_all[train_idx].mean(axis=0)
    feat_std  = X_all[train_idx].std(axis=0) + 1e-8
    X_std = (X_all - feat_mean) / feat_std
    log.info('  Features z-scored using train-set mean/std')
else:
    feat_mean = np.zeros(X_all.shape[1], dtype=np.float32)
    feat_std  = np.ones(X_all.shape[1], dtype=np.float32)
    X_std = X_all

if SUBSAMPLE:
    _rng = np.random.default_rng(SEED + 1)
    def _sub(idx):
        k = max(1, int(len(idx) * SUB_PROP))
        return _rng.choice(idx, size=k, replace=False)
    train_idx = _sub(train_idx)
    calib_idx = train_idx if SPLIT_SETTING == 'no_split' else _sub(calib_idx)
    diag_idx  = _sub(diag_idx)
    log.info(f'  Subsampled {SUB_PROP:.0%}: train={len(train_idx):,}  '
             f'calib={len(calib_idx):,}  diag={len(diag_idx):,}')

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
# NPE Training
#==================================================
log.info('─' * 64)

if LOAD_NPE_FROM:
    log.info('STEP 3  Loading NPE checkpoint')
    npe_ckpt  = load_ckpt(LOAD_NPE_FROM)
    inference = npe_ckpt['inference']
    posterior = npe_ckpt['posterior']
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

    _prior_meta = {'prior_type': 'kde' if USE_EMPIRICAL_PRIOR else 'uniform'}
    if not USE_EMPIRICAL_PRIOR:
        _prior_meta['prior_low']  = prior.low.numpy()
        _prior_meta['prior_high'] = prior.high.numpy()
    save_ckpt(
        {
            'inference':     inference,
            'posterior':     posterior,
            'split_setting': SPLIT_SETTING,
            'theta_train':   theta_train.numpy(),
            'feature_cols':  FEATURE_COLS,
            'feat_mean':     feat_mean,
            'feat_std':      feat_std,
            **_prior_meta,
        },
        'npe',
    )

ts = Posterior(poi_dim=PARAM_DIM, estimator=inference)
ts.estimator = posterior
ts._estimator_trained['posterior'] = True
lf2i_model = LF2I(test_statistic=ts)


#==================================================
# Calibration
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
    log.info(f'STEP 4  Calibrating  n={len(theta_calib):,}  (split={SPLIT_SETTING})')
    log.info('  Evaluating calibration test statistics...')
    t0       = time.time()
    ts_calib = ts.evaluate(parameters=theta_calib, samples=x_calib,
                           mode='critical_values')
    log.info(f'  ts_calib: min={ts_calib.min():.2f}  max={ts_calib.max():.2f}  '
             f'({time.time() - t0:.0f}s)')

    log.info(f'  Fitting ParametricCDFEstimator...  '
             f'normalize_ts={CALIB_NORMALIZE_TS!r}, normalize_theta={CALIB_NORMALIZE_THETA!r}')
    t0 = time.time()
    calib_estimator = ParametricCDFEstimator(
        acceptance_region='right',
        cdf_model='sigmoid',
        loss=LOSS_FUNCTION,
        weight_fn=WEIGHT_FUNCTION,
        center=1.0 - CONFIDENCE_LEVEL,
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
    calib_estimator.fit(test_statistics=ts_calib, poi=theta_calib.numpy())
    log.info(f'  Done  ({time.time() - t0:.0f}s)')
    save_ckpt(
        {
            'calib_estimator': calib_estimator,
            'ts_calib':        ts_calib,
            'theta_calib':     theta_calib.numpy(),
            'x_calib':         x_calib.numpy(),
            'calib_normalize_ts': CALIB_NORMALIZE_TS,
            'calib_normalize_theta': CALIB_NORMALIZE_THETA,
        },
        'calib',
    )

calib_key = f'{CONFIDENCE_LEVEL:.2f}'
lf2i_model.calibration_model[calib_key] = calib_estimator
lf2i_model.parameters_calib             = theta_calib
lf2i_model.samples_calib                = x_calib
lf2i_model.test_statistics_calib        = ts_calib


#==================================================
# Inference (on the 21 held-out target stars)
#==================================================
log.info('─' * 64)

if LOAD_INFERENCE_FROM:
    log.info('STEP 5  Loading inference checkpoint')
    inf_ckpt           = load_ckpt(LOAD_INFERENCE_FROM)
    confidence_regions = inf_ckpt['confidence_regions']
    hpd_regions        = inf_ckpt['hpd_regions']
    theta_diag_10      = torch.tensor(inf_ckpt['theta_diag_10'], dtype=torch.float32)
    x_diag_10          = torch.tensor(inf_ckpt['x_diag_10'],     dtype=torch.float32)
    ts_diag_10         = inf_ckpt['ts_diag_10']
    eval_grid          = torch.tensor(inf_ckpt['eval_grid'],      dtype=torch.float32)
else:
    N_INFERENCE_STARS = len(target_idx)
    log.info(f'STEP 5  Inference on {N_INFERENCE_STARS} target stars '
             f'(index 0 = Sun-like)')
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

    log.info('  Computing LF2I confidence regions...')
    t0 = time.time()
    confidence_regions = lf2i_model.inference(
        x=x_diag_10, evaluation_grid=eval_grid,
        confidence_level=CONFIDENCE_LEVEL, calibration_method='p-values',
        calibration_model=lf2i_model.calibration_model, verbose=True,
    )
    log.info(f'  LF2I done  ({time.time() - t0:.0f}s)')
    for i, cr in enumerate(confidence_regions):
        tag = 'Sun ' if i == 0 else f'St{i:2d}'
        log.info(f'    {tag}: {len(cr):,} / {N_EVAL_GRID:,} accepted')

    log.info('  Computing HPD credible regions (per target star)...')
    t0 = time.time()
    hpd_regions = []
    for i in range(N_INFERENCE_STARS):
        achieved, hpd_set = hpd_region(
            posterior=posterior, param_grid=eval_grid, x=x_diag_10[i],
            credible_level=CONFIDENCE_LEVEL, num_level_sets=100_000,
        )
        hpd_regions.append(hpd_set.numpy())
    log.info(f'  HPD regions done  ({time.time() - t0:.0f}s)')

    log.info('  Evaluating test statistics at true labels...')
    ts_diag_10 = ts.evaluate(parameters=theta_diag_10, samples=x_diag_10,
                             mode='critical_values')

    save_ckpt(
        {
            'confidence_regions': confidence_regions,
            'hpd_regions':        hpd_regions,
            'theta_diag_10':      theta_diag_10.numpy(),
            'x_diag_10':          x_diag_10.numpy(),
            'ts_diag_10':         ts_diag_10,
            'target_source_ids':  sids[target_idx],
            'eval_grid':          eval_grid.numpy(),
        },
        'inference',
    )


#==================================================
# Diagnostics — LF2I (CD) coverage
#==================================================
log.info('─' * 64)

if LOAD_DIAG_FROM:
    log.info('STEP 6  Loading diagnostics checkpoint')
    diag_ckpt   = load_ckpt(LOAD_DIAG_FROM)
    diag_params = diag_ckpt['diag_params']
    mean_cov    = diag_ckpt['mean_cov']
    upper_cov   = diag_ckpt['upper_cov']
    lower_cov   = diag_ckpt['lower_cov']
    theta_diag_eval = torch.tensor(diag_ckpt['theta_diag_eval'], dtype=torch.float32)
    x_diag_eval     = torch.tensor(diag_ckpt['x_diag_eval'],     dtype=torch.float32)
else:
    log.info(f'STEP 6  LF2I (CD) coverage diagnostics  n_eval={N_DIAG_EVAL:,}')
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
    log.info(f'  LF2I mean coverage: {mean_cov.mean():.3f}  '
             f'(nominal: {CONFIDENCE_LEVEL:.3f})  ({time.time() - t0:.0f}s)')
    save_ckpt(
        {
            'diag_params':     diag_params,
            'mean_cov':        mean_cov,
            'upper_cov':       upper_cov,
            'lower_cov':       lower_cov,
            'theta_diag_eval': theta_diag_eval.numpy(),
            'x_diag_eval':     x_diag_eval.numpy(),
        },
        'diag',
    )


#==================================================
# Diagnostics — HPD (credible-region) coverage
#==================================================
log.info('─' * 64)

if LOAD_HPD_COV_FROM:
    log.info('STEP 6b  Loading HPD coverage checkpoint')
    hpd_ckpt        = load_ckpt(LOAD_HPD_COV_FROM)
    hpd_indic       = hpd_ckpt['hpd_indic']
    hpd_params      = hpd_ckpt['hpd_params']
    hpd_diag_params = hpd_ckpt['hpd_diag_params']
    hpd_indic_r     = hpd_ckpt['hpd_indic_r']
else:
    log.info(f'STEP 6b  HPD coverage diagnostics  n_diag={N_HPD_DIAG:,}  '
             f'n_samp={N_HPD_SAMP:,}')
    t0 = time.time()
    hpd_indic, hpd_params = compute_hpd_coverage(
        posterior,
        theta_diag_eval.numpy() if torch.is_tensor(theta_diag_eval) else theta_diag_eval,
        x_diag_eval.numpy() if torch.is_tensor(x_diag_eval) else x_diag_eval,
    )
    log.info(f'  HPD empirical coverage: {hpd_indic.mean():.3f}  '
             f'(nominal: {CONFIDENCE_LEVEL:.3f})  ({time.time() - t0:.0f}s)')

    log.info(f'  Fitting HPD coverage estimator ({HPD_COV_ESTIMATOR}) ...')
    _, hpd_diag_params, hpd_indic_r, _, _ = estimate_coverage_proba(
        indicators=hpd_indic, parameters=hpd_params,
        estimator=HPD_COV_ESTIMATOR, estimator_kwargs=HPD_COV_ESTIMATOR_KWARGS,
        param_dim=PARAM_DIM,
    )
    log.info(f'  HPD global coverage: {hpd_indic_r.mean():.3f}')
    save_ckpt(
        {
            'hpd_indic':       hpd_indic,        # raw 0/1 indicators
            'hpd_params':      hpd_params,       # theta at each evaluated star
            'hpd_diag_params': hpd_diag_params,  # cat-gb conditional-coverage params
            'hpd_indic_r':     hpd_indic_r,      # cat-gb conditional coverage
        },
        'hpd_cov',
    )


log.info('─' * 64)
log.info('Pipeline complete.')
log.info(f'  Run directory : {os.path.abspath(RUN_DIR)}')
log.info(f'  split_setting : {SPLIT_SETTING}')
log.info(f'  npe           : {_ckpt_path("npe")}')
log.info(f'  calib         : {_ckpt_path("calib")}')
log.info(f'  inference     : {_ckpt_path("inference")}')
log.info(f'  diag          : {_ckpt_path("diag")}')
log.info(f'  hpd_cov       : {_ckpt_path("hpd_cov")}')
log.info('=' * 64)
