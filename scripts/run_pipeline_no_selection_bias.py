#==================================================
# Settings
#==================================================


# ── Run identity ──────────────────────────────────────────────────────────────
RUN_NAME = 'no_selection_bias_weighted_v20_3PARAMS_DOWNSAMPLED'
RUN_DIR  = 'data/runs/no_selection_bias_weighted_v20_3PARAMS_DOWNSAMPLED'

# Bias Setting
BIAS_SETTING = 'good'

# ── Data ───────────────────────────────────────────────────────────────────────
DATA_PATH = 'data/xp_apogee_cat.h5'

# ── Quality cut thresholds ────────────────────────────────────────────────────
# Good thresholds
GOOD_SN_TEFF   = 20
GOOD_LOGG_ERR  = 0.4
GOOD_MH_ERR    = 0.2

# Pristine thresholds
PRISTINE_SN_TEFF  = 100
PRISTINE_LOGG_ERR = 0.1
PRISTINE_MH_ERR   = 0.05

# ── Split fractions — applied to the GOOD-quality pool ───────────────────────
TRAIN_FRAC = 0.60
CALIB_FRAC = 0.35
DIAG_FRAC  = 0.05

# ── Quick-test subsampling ────────────────────────────────────────────────────
SUBSAMPLE = True
SUB_PROP  = 0.5

# ── Prior ─────────────────────────────────────────────────────────────────────
USE_EMPIRICAL_PRIOR       = True
EMPIRICAL_PRIOR_BANDWIDTH = 'scott'

# ── NPE — Masked Autoregressive Flow via sbi SNPE ─────────────────────────────
DENSITY_ESTIMATOR = 'maf'
MAX_EPOCHS        = 1_000
TRAIN_BATCH_SIZE  = 256
STOP_AFTER_EPOCHS = 20

MAF_NUM_TRANSFORMS = 5
MAF_HIDDEN_FEATURES = 50

# ── Calibration — sigmoid CDF + Gaussian-weighted pinball loss ────────────────
CONFIDENCE_LEVEL = 0.90
LOSS_FUNCTION = 'pinball'
WEIGHT_FUNCTION = 'gaussian'
CALIB_BANDWIDTH  = 0.012
CALIB_HIDDEN_DIM = 128
CALIB_N_HIDDEN   = 2
CALIB_ACTIVATION = 'tanh'
CALIB_N_ALPHA    = 8_000
CALIB_EPOCHS     = 1_000
CALIB_LR         = 5e-4
CALIB_BATCH_SIZE = 512
CALIB_SMOOTH_REG = 0.0005

CALIB_NORMALIZE_TS  = 'percentiles'
CALIB_NORMALIZE_THETA = 'mean-std'

# ── Inference (held-out stars) ────────────────────────────────────────────────
N_INFERENCE_STARS = 20
N_EVAL_GRID       = 250_000
EVAL_GRID_BUFFER  = 0.01

# ── Evaluation grid method ────────────────────────────────────────────────────
EVAL_GRID_METHOD = 'box_uniform'  # 'box_uniform' | 'delaunay' | 'alpha_shape'

# box_uniform: uses EVAL_GRID_BUFFER (above) — no additional parameters

# delaunay
DELAUNAY_HULL_SIZE  = 10_000  # max points from y_good used for Delaunay triangulation
DELAUNAY_OVERSAMPLE = 15      # candidate multiplier to ensure enough accepted points

# alpha_shape
ALPHA_SHAPE_ALPHA     = 0.01   # alpha parameter (smaller → tighter concave hull)
ALPHA_SHAPE_HULL_SIZE = 5_000  # max points from y_good used to compute the alpha shape
ALPHA_SHAPE_MAX_TRIES = 100    # max attempts = N_EVAL_GRID × ALPHA_SHAPE_MAX_TRIES

# ── Coverage diagnostics ──────────────────────────────────────────────────────
N_DIAG_EVAL = 20_000

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── Checkpoint loading — set a path (str) to skip the corresponding step ──────
LOAD_NPE_FROM       = None
LOAD_CALIB_FROM     = None
LOAD_INFERENCE_FROM = None
LOAD_DIAG_FROM      = None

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
import torch
from astropy import table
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

#==================================================
# Pipeline
#==================================================

SPECTRA_COL = 'coeffs'
# FEATURES    = ['LOGG', 'TEFF', 'FE_H', 'ALPHA_M']
# PARAM_DIM   = 4
FEATURES    = ['LOGG', 'TEFF', 'FE_H']
PARAM_DIM   = 3

RUN_META = dict(
    run_name=RUN_NAME,
    bias_setting=BIAS_SETTING,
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
log.info(f'  XP NPE+LF2I pipeline  run={RUN_NAME}  bias={BIAS_SETTING}  device={DEVICE}')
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

def _shared_cuts(raw):
    """Cuts shared by both quality tiers: color, G-magnitude, STARFLAG, ASPCAPFLAG."""
    bp_rp = raw['GAIAEDR3_PHOT_BP_MEAN_MAG'] - raw['GAIAEDR3_PHOT_RP_MEAN_MAG']
    return (
        ((bp_rp > 0) & (bp_rp < 4))
        & (raw['GAIAEDR3_PHOT_G_MEAN_MAG'] > 6)
        & (raw['GAIAEDR3_PHOT_G_MEAN_MAG'] < 17.5)
        & (raw['STARFLAG'] == 0)
        & (~bitmask_boolean(raw['ASPCAPFLAG'], [2, 3])[0])
    )

def good_mask(raw):
    """Good-quality label mask (Laroche & Speagle 2024, moderate tier)."""
    return (
        (raw['TEFF'] / raw['TEFF_ERR'] > GOOD_SN_TEFF)
        & (raw['LOGG_ERR'] < GOOD_LOGG_ERR)
        & (raw['M_H_ERR']  < GOOD_MH_ERR)
        & _shared_cuts(raw)
    )

def pristine_mask(raw):
    """Pristine-quality label mask (Laroche & Speagle 2024, strict tier)."""
    return (
        (raw['TEFF'] / raw['TEFF_ERR'] > PRISTINE_SN_TEFF)
        & (raw['LOGG_ERR'] < PRISTINE_LOGG_ERR)
        & (raw['M_H_ERR']  < PRISTINE_MH_ERR)
        & _shared_cuts(raw)
    )


#==================================================
# Data Setup
#==================================================

log.info('─' * 64)
log.info('STEP 1  Load catalog and apply quality tiers')

raw = table.Table.read(DATA_PATH, format='hdf5')

good_idx     = np.where(good_mask(raw))[0]
pristine_idx = np.where(pristine_mask(raw))[0]

log.info(f'  Raw: {len(raw):,}')
log.info(f'  Good:     {len(good_idx):,}  '
         f'({100*len(good_idx)/len(raw):.1f}% of raw)')
log.info(f'  Pristine: {len(pristine_idx):,}  '
         f'({100*len(pristine_idx)/len(good_idx):.1f}% of good)')

# Extract arrays for each tier
def _extract(idx):
    X = np.vstack(raw[SPECTRA_COL][idx].data).astype(np.float32)
    y = np.column_stack([raw[f][idx].data.astype(np.float32) for f in FEATURES])
    return X, y

X_good,     y_good     = _extract(good_idx)
X_pristine, y_pristine = _extract(pristine_idx)


#==================================================
# Data Splitting
#==================================================

log.info('─' * 64)
log.info(f'STEP 2  Split  (bias_setting={BIAS_SETTING})')

N_good = len(y_good)
all_good_idx = np.arange(N_good)

# First carve out diag, then split the remainder into train candidates and calib
good_rest_idx, good_diag_idx = train_test_split(
    all_good_idx, test_size=DIAG_FRAC, random_state=SEED
)
good_train_idx, good_calib_idx = train_test_split(
    good_rest_idx,
    test_size=CALIB_FRAC / (TRAIN_FRAC + CALIB_FRAC),
    random_state=SEED,
)

if BIAS_SETTING == 'pristine':
    # Determine which pristine stars fall in the good train partition.
    # pristine_idx are indices into the raw catalog; good_idx[good_train_idx]
    # are also raw-catalog indices → intersect them.
    good_train_raw = set(good_idx[good_train_idx])
    pristine_in_train = np.array(
        [i for i, ri in enumerate(pristine_idx) if ri in good_train_raw],
        dtype=int,
    )
    X_train_np = X_pristine[pristine_in_train]
    y_train_np = y_pristine[pristine_in_train]
elif BIAS_SETTING == 'good':
    X_train_np = X_good[good_train_idx]
    y_train_np = y_good[good_train_idx]
else:
    raise ValueError(f"BIAS_SETTING must be 'pristine' or 'good', got '{BIAS_SETTING}'.")

X_calib_np = X_good[good_calib_idx]
y_calib_np = y_good[good_calib_idx]
X_diag_np  = X_good[good_diag_idx]
y_diag_np  = y_good[good_diag_idx]

log.info(
    f'  Train ({BIAS_SETTING}): {len(y_train_np):,}  '
    f'Calib (good): {len(y_calib_np):,}  '
    f'Diag (good): {len(y_diag_np):,}'
)

if SUBSAMPLE:
    _rng = np.random.default_rng(SEED + 1)

    def _sub(X: np.ndarray, y: np.ndarray) -> tuple:
        k = max(1, int(len(y) * SUB_PROP))
        idx = _rng.choice(len(y), size=k, replace=False)
        return X[idx], y[idx]

    X_train_np, y_train_np = _sub(X_train_np, y_train_np)
    X_calib_np, y_calib_np = _sub(X_calib_np, y_calib_np)
    X_diag_np,  y_diag_np  = _sub(X_diag_np,  y_diag_np)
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

# Prior — fit on training data only (pristine or good depending on BIAS_SETTING)
if USE_EMPIRICAL_PRIOR:
    log.info(f'  Prior: KDE (bandwidth={EMPIRICAL_PRIOR_BANDWIDTH!r}) on theta_train')
    _kde  = get_kde(samples=theta_train, bandwidth=EMPIRICAL_PRIOR_BANDWIDTH)
    prior, *_ = process_prior(_kde)
else:
    log.info('  Prior: BoxUniform (5% padding beyond training range)')
    param_min = torch.tensor(y_train_np.min(axis=0), dtype=torch.float32)
    param_max = torch.tensor(y_train_np.max(axis=0), dtype=torch.float32)
    padding   = 0.05 * (param_max - param_min)
    prior = BoxUniform(low=param_min - padding, high=param_max + padding)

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
    log.info(
        f'STEP 3  Training NPE  '
        f'estimator={DENSITY_ESTIMATOR}  n={len(theta_train):,}  '
        f'(bias={BIAS_SETTING})'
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

    _prior_meta = {'prior_type': 'kde' if USE_EMPIRICAL_PRIOR else 'uniform'}
    if not USE_EMPIRICAL_PRIOR:
        _prior_meta['prior_low']  = prior.low.numpy()
        _prior_meta['prior_high'] = prior.high.numpy()
    save_ckpt(
        {
            'inference':    inference,
            'posterior':    posterior,
            'bias_setting': BIAS_SETTING,
            'theta_train':  theta_train.numpy(),
            'n_good':       N_good,
            'n_pristine':   len(pristine_idx),
            **_prior_meta,
        },
        'npe',
    )

ts = Posterior(poi_dim=PARAM_DIM, estimator=inference) # , norm_posterior = False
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
    log.info(f'STEP 4  Calibrating  n={len(theta_calib):,}  (pool=good)')

    log.info('  Evaluating calibration test statistics...')
    t0       = time.time()
    ts_calib = ts.evaluate(
        parameters=theta_calib, samples=x_calib, mode='critical_values'
    )
    log.info(
        f'  ts_calib: min={ts_calib.min():.2f}  '
        f'max={ts_calib.max():.2f}  ({time.time() - t0:.0f}s)'
    )

    log.info(f'  Fitting ParametricCDFEstimator...  normalize_ts={CALIB_NORMALIZE_TS!r}, normalize_theta={CALIB_NORMALIZE_THETA!r}')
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
# Inference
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
    diag_sample_idx    = inf_ckpt['diag_sample_idx']
else:
    log.info(f'STEP 5  Inference on {N_INFERENCE_STARS} held-out good-quality stars')
    rng             = np.random.default_rng(SEED)
    diag_sample_idx = rng.choice(len(theta_diag), size=N_INFERENCE_STARS, replace=False)
    theta_diag_10   = theta_diag[diag_sample_idx]
    x_diag_10       = x_diag[diag_sample_idx]

    # ── Evaluation grid ───────────────────────────────────────────────────────
    log.info(f'  Building evaluation grid  method={EVAL_GRID_METHOD!r}  n={N_EVAL_GRID:,}')
    _lo   = y_good.min(axis=0)
    _hi   = y_good.max(axis=0)
    _span = _hi - _lo

    if EVAL_GRID_METHOD == 'box_uniform':
        _grid_np = np.random.default_rng(SEED).uniform(
            low  = _lo - EVAL_GRID_BUFFER * _span,
            high = _hi + EVAL_GRID_BUFFER * _span,
            size = (N_EVAL_GRID, PARAM_DIM),
        ).astype(np.float32)
        log.info(
            f'  Evaluation grid: {tuple(_grid_np.shape)}  '
            f'(good-pool bounds ± {EVAL_GRID_BUFFER:.0%} buffer)'
        )

    elif EVAL_GRID_METHOD == 'delaunay':
        _rng_grid = np.random.default_rng(SEED)
        _n_hull   = min(len(y_good), DELAUNAY_HULL_SIZE)
        _hull_pts = y_good[_rng_grid.choice(len(y_good), size=_n_hull, replace=False)]
        _tri      = Delaunay(_hull_pts)
        _candidates = _rng_grid.uniform(
            low  = _lo - EVAL_GRID_BUFFER * _span,
            high = _hi + EVAL_GRID_BUFFER * _span,
            size = (N_EVAL_GRID * DELAUNAY_OVERSAMPLE, PARAM_DIM),
        ).astype(np.float32)
        _inside   = _tri.find_simplex(_candidates) >= 0
        _accepted = _candidates[_inside]
        log.info(
            f'  Delaunay grid: {_inside.mean():.1%} acceptance  '
            f'({len(_accepted):,} / {len(_candidates):,} candidates)'
        )
        if len(_accepted) >= N_EVAL_GRID:
            _grid_np = _accepted[
                _rng_grid.choice(len(_accepted), size=N_EVAL_GRID, replace=False)
            ]
        else:
            log.warning(
                f'  Only {len(_accepted):,} inside Delaunay hull '
                f'(need {N_EVAL_GRID:,}); increase DELAUNAY_OVERSAMPLE.'
            )
            _grid_np = _accepted

    elif EVAL_GRID_METHOD == 'alpha_shape':
        np.random.seed(SEED)
        _n_hull   = min(len(y_good), ALPHA_SHAPE_HULL_SIZE)
        _hull_idx = np.random.choice(len(y_good), size=_n_hull, replace=False)
        _hull_pts = y_good[_hull_idx]
        _alpha_shape    = alphashape.alphashape(_hull_pts, ALPHA_SHAPE_ALPHA)
        _use_alphashape = not isinstance(_alpha_shape, set)
        if not _use_alphashape:
            log.warning(
                f'  alphashape(alpha={ALPHA_SHAPE_ALPHA}) returned a set '
                f'(alpha too small); falling back to bounding-box sampling.'
            )
        _grid_pts  = []
        _attempts  = 0
        _max_tries = N_EVAL_GRID * ALPHA_SHAPE_MAX_TRIES
        while len(_grid_pts) < N_EVAL_GRID and _attempts < _max_tries:
            _pt = np.array([np.random.uniform(_lo[d], _hi[d]) for d in range(PARAM_DIM)])
            if _use_alphashape:
                if _alpha_shape.contains(_pt.reshape(1, -1)):
                    _grid_pts.append(_pt.tolist())
            else:
                _grid_pts.append(_pt.tolist())
            _attempts += 1
        if len(_grid_pts) < N_EVAL_GRID:
            log.warning(
                f'  Only {len(_grid_pts):,} inside alpha shape after '
                f'{_max_tries:,} attempts (need {N_EVAL_GRID:,}).'
            )
        _grid_np = np.array(_grid_pts, dtype=np.float32)
        log.info(
            f'  Alpha-shape grid: {len(_grid_pts):,} / {_attempts:,} accepted  '
            f'({len(_grid_pts)/max(_attempts,1):.1%} rate)'
        )

    else:
        raise ValueError(
            f"EVAL_GRID_METHOD must be 'box_uniform', 'delaunay', or 'alpha_shape'. "
            f"Got '{EVAL_GRID_METHOD!r}'."
        )

    eval_grid = torch.tensor(_grid_np, dtype=torch.float32)
    log.info(f'  Evaluation grid: {tuple(eval_grid.shape)}')
    for _d, _f in enumerate(FEATURES):
        log.info(
            f'    {_f}: [{eval_grid[:, _d].min():.3f}, {eval_grid[:, _d].max():.3f}]'
        )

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

#==================================================
# Diagnostics
#==================================================

log.info('─' * 64)

if LOAD_DIAG_FROM:
    log.info('STEP 6  Loading diagnostics checkpoint')
    diag_ckpt   = load_ckpt(LOAD_DIAG_FROM)
    diag_params = diag_ckpt['diag_params']
    mean_cov    = diag_ckpt['mean_cov']
    upper_cov   = diag_ckpt['upper_cov']
    lower_cov   = diag_ckpt['lower_cov']
else:
    log.info(f'STEP 6  Coverage diagnostics  n_eval={N_DIAG_EVAL:,}  (pool=good)')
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

log.info('─' * 64)
log.info('Pipeline complete.')
log.info(f'  Run directory : {os.path.abspath(RUN_DIR)}')
log.info(f'  bias_setting  : {BIAS_SETTING}')
log.info(f'  npe           : {_ckpt_path("npe")}')
log.info(f'  calib         : {_ckpt_path("calib")}')
log.info(f'  inference     : {_ckpt_path("inference")}')
log.info(f'  diag          : {_ckpt_path("diag")}')
log.info('=' * 64)
