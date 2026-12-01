#!/usr/bin/env python
"""
process_partitions.py -- full Gaia DR3 XP catalog pipeline for one chunk of partitions.

Stages (per partition, "features" stage runs in worker processes):
  1. list the partition keys of the Gaia S3 bucket (cached to keys.tsv),
  2. download gaia_source + xp_continuous_mean_spectrum for the partition into
     a scratch dir ($LOCAL inside a job), verify md5, delete afterwards,
  3. parse only the needed columns, join gaia_source x XP,
  4. merge Andrae et al. (2023) Table 1 (CatWISE W1/W2; converted once to a
     source_id-sorted parquet), apply the Lindegren+21 parallax zero-point,
  5. derive the 153 model features (XP coefficients normalized to G=15,
     parallax features, observed colors, GaiaXPy synthetic colors),
  6. write features/<key>.parquet + manifests/<key>.json.

With --evaluate (main process, models loaded once, "predictions" stage):
  7. point estimate + Gaussian prediction intervals from the
     predict_{label}_train_and_calibration.pkl SqrtWaldo objects,
  8. LF2I confidence intervals (--ci-method lf2i-fast, the default) from
     calibrate_{label}.pkl (train-only SqrtWaldo + NN critical values + grid bounds;
     needs lf2i at submodule commit 4cc3b23 or later and torch),
  9. write predictions/<key>.parquet (same source_id order as features).

Partition IDs are the numbers in the Gaia file names (HEALPix level-8 index,
0..786431; equal to source_id >> 43). --start/--end select every partition
whose [lo, hi] overlaps [start, end]; --start-idx/--end-idx select by row
index in keys.tsv (0..3385) instead. Re-running with --skip-existing resumes.

Examples:
    python process_partitions.py --start 0 --end 6601                     # features only
    python process_partitions.py --start-idx 0 --end-idx 26 --evaluate    # + point/PI
    python process_partitions.py --start 0 --end 0 --evaluate --validate-ci 500
    python process_partitions.py --compute-calibration        # writes <out-dir>/conformal_quantiles.json

Evaluation mirrors script/1D_intervals.py (NN-calibrated models, 2026-10-06; see
UPDATES.md): point = SqrtWaldo.estimator (conditional mean); PI = mean +/- z *
sqrt(exp(logvar)); CI = {theta on the two-tier grid (5000 dense points on the
stored [p1, p99] train+calib range + 500 sparse points per side to the full
range) : |theta - mean_to| / sqrt(max(var_to, eps)) <= cv(theta)}, cv from the
per-level feed-forward-NN quantile regressor in calibrate_{label}.pkl (constant
outside the dense range), reduced to (lo, hi, connected) with classify_region
(a gap counts only if it overlaps the dense range and is at least half the star's
68% normal PI width). Flags add out_of_train_range (CI-center estimate outside
the dense range). `lf2i-fast` tabulates cv(theta) once and vectorizes the
inversion; `lf2i` is the reference lf2i.inference call used for validation
(--validate-ci). Per-star runtimes of each step are recorded per partition.
"""
import argparse
import concurrent.futures as cf
import contextlib
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import pickle
import platform
import re
import resource
import shutil
import socket
import sys
import time
import types
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import requests
from scipy.stats import norm

# shared implementation in src/metalsxp; fall back to the repo's src/ when metalsxp isn't installed
try:
    import metalsxp  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from metalsxp.grids import build_two_tier_grid, APPENDAGE_POINTS_PER_SIDE
from metalsxp.intervals import classify_region
from metalsxp.flags import PREDICTED_OOD_RULE, RELEASE_PARAMS
from metalsxp.paths import get_paths
from metalsxp.pi import SE_SCALE
from metalsxp.splits import uniform_split

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
CDN_LIST = "https://gaia.eu-1.cdn77-storage.com/"          # S3 ListBucket XML endpoint
CDN_DL = "https://cdn.gea.esac.esa.int/"                    # public download base
GS_PREFIX = "Gaia/gdr3/gaia_source/"
XP_PREFIX = "Gaia/gdr3/Spectroscopy/xp_continuous_mean_spectrum/"
XS_PREFIX = "Gaia/gdr3/Spectroscopy/xp_summary/"                    # transit / crowding counts (small)
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
KEY_RE = re.compile(r"_(\d{6})-(\d{6})\.csv\.gz$")
HP8_SHIFT = 43                    # partition id = source_id >> 43
N_HP8 = 12 * 4 ** 8               # 786432 level-8 HEALPix pixels
N_PARTITIONS_EXPECTED = 3386
N_COEFF = 55                      # XP coefficients per band
# All normal-PI quantities (PI bounds, `_var`, and the classify_region gap scale) use the bias-corrected
# sigma * SE_SCALE (metalsxp.pi).
SCHEMA_VERSION = 3                # bump when the parquet schemas change; --skip-existing only honors matching manifests
BLOCK_SIZE = 32 << 20             # pyarrow CSV block size (overridden by --block-mb)

PATHS = get_paths(os.path.dirname(os.path.abspath(__file__)))      # config.ini
DEFAULT_TABLE1 = PATHS["table1_csv"]
DEFAULT_MODELS = PATHS["1d_assets_dir"]                                    # predict_*.pkl / calibrate_*.pkl from 1D_intervals.py
DEFAULT_TRAIN_SET = f"{PATHS['data_dir']}/andrae_train_set.pkl"            # only for grid bounds
DEFAULT_PARAM_NAMES = f"{PATHS['data_dir']}/andrae_param_names.pkl"
DEFAULT_TRAIN_PARQUET = f"{PATHS['data_dir']}/training_set_complete.parquet"   # source_id of training rows
DEFAULT_HELDOUT_IDS = f"{PATHS['data_dir']}/andrae_heldout_source_ids.pkl"
# Riello et al. 2021 eq. 18: 1-sigma scatter of the corrected BP/RP flux excess C* (valid for G > 4)
CSTAR_SIGMA_C0, CSTAR_SIGMA_C1, CSTAR_SIGMA_M = 0.0059898, 8.817481e-12, 7.618399
DEFAULT_OUT = PATHS["partitions_dir"]

# Labels and interval levels -- from script/1D_intervals.py
LABELS = ["t_eff", "log_g", "m_h", "fe_h", "alpha_m", "log_dist", "age"]   # log_dist = distance modulus
LEVELS = {"0.68": 2 * norm.cdf(1) - 1, "0.95": 2 * norm.cdf(2) - 1}      # keys match calibration_model
GRID_SIZE = 5000                                                          # dense points of the two-tier Neyman-inversion grid

GS_USECOLS = [
    "source_id", "ra", "dec", "l", "b", "parallax", "parallax_error", "ruwe",
    "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag",
    "nu_eff_used_in_astrometry", "pseudocolour", "ecl_lat",
    "astrometric_params_solved", "has_xp_continuous",
    # quality-flag inputs
    "phot_bp_rp_excess_factor", "phot_bp_n_obs", "phot_rp_n_obs",
    "in_qso_candidates", "in_galaxy_candidates", "non_single_star", "duplicated_source",
    "ipd_frac_multi_peak", "phot_variable_flag",
]
GS_TYPES = {
    "source_id": pa.int64(), "ra": pa.float64(), "dec": pa.float64(),
    "l": pa.float64(), "b": pa.float64(), "parallax": pa.float64(),
    "parallax_error": pa.float64(), "ruwe": pa.float64(),
    "phot_g_mean_mag": pa.float64(), "phot_bp_mean_mag": pa.float64(),
    "phot_rp_mean_mag": pa.float64(), "nu_eff_used_in_astrometry": pa.float64(),
    "pseudocolour": pa.float64(), "ecl_lat": pa.float64(),
    "astrometric_params_solved": pa.int32(), "has_xp_continuous": pa.string(),
    "phot_bp_rp_excess_factor": pa.float64(), "phot_bp_n_obs": pa.int32(), "phot_rp_n_obs": pa.int32(),
    "in_qso_candidates": pa.string(), "in_galaxy_candidates": pa.string(), "non_single_star": pa.int32(),
    "duplicated_source": pa.string(), "ipd_frac_multi_peak": pa.int32(), "phot_variable_flag": pa.string(),
}
GS_BOOL_STRINGS = ["in_qso_candidates", "in_galaxy_candidates", "duplicated_source"]   # quoted "True"/"False"
XP_USECOLS = [
    "source_id",
    "bp_n_parameters", "bp_standard_deviation", "bp_coefficients", "bp_coefficient_errors", "bp_n_relevant_bases",
    "rp_n_parameters", "rp_standard_deviation", "rp_coefficients", "rp_coefficient_errors", "rp_n_relevant_bases",
]
XP_TYPES = {
    "source_id": pa.int64(),
    "bp_n_parameters": pa.int32(), "bp_standard_deviation": pa.float64(),
    "bp_coefficients": pa.string(), "bp_coefficient_errors": pa.string(), "bp_n_relevant_bases": pa.int32(),
    "rp_n_parameters": pa.int32(), "rp_standard_deviation": pa.float64(),
    "rp_coefficients": pa.string(), "rp_coefficient_errors": pa.string(), "rp_n_relevant_bases": pa.int32(),
}
XS_USECOLS = ["source_id", "bp_n_transits", "bp_n_contaminated_transits", "bp_n_blended_transits",
              "rp_n_transits", "rp_n_contaminated_transits", "rp_n_blended_transits"]
XS_TYPES = {c: pa.int32() for c in XS_USECOLS[1:]} | {"source_id": pa.int64()}
TABLE1_TYPES = {
    "source_id": pa.int64(), "catwise_w1": pa.float32(), "catwise_w2": pa.float32(),
    "in_training_sample": pa.bool_(), "mh_xgboost": pa.float32(),
    "teff_xgboost": pa.float32(), "logg_xgboost": pa.float32(),
}

# Feature definition -- identical to script/format_data.ipynb
XP_COLS = [f"xp_bp_{i:02d}" for i in range(N_COEFF)] + [f"xp_rp_{i:02d}" for i in range(N_COEFF)]
F_PLX_COLS = ["f_plx_G", "f_plx_BP", "f_plx_RP", "f_plx_W1", "f_plx_W2"]
OBSERVED_COLOR_COLS = ["c_G_BP", "c_G_RP", "c_BP_RP", "c_BP_W2", "c_G_W1", "c_G_W2", "c_W1_W2"]
SYNTHESIZED_COLOR_COLS = [
    "c_G_StromgrenStd_mag_b", "c_G_StromgrenStd_mag_y",
    "c_G_Jplus_mag_gJPLUS", "c_G_Jplus_mag_iJPLUS", "c_G_Jplus_mag_J0515",
    "c_G_Jplus_mag_J0861", "c_G_Jplus_mag_J0660",
    "c_G_Panstarrs1Std_mag_gp", "c_G_Panstarrs1Std_mag_rp", "c_G_Panstarrs1Std_mag_ip",
    "c_G_Panstarrs1Std_mag_zp", "c_G_Panstarrs1Std_mag_yp",
    "c_G_SkyMapper_mag_g", "c_G_SkyMapper_mag_r", "c_G_SkyMapper_mag_i", "c_G_SkyMapper_mag_z",
    "c_G_Gaia2_mag_C1B431", "c_G_Gaia2_mag_C1B556", "c_G_Gaia2_mag_C1B655",
    "c_G_Gaia2_mag_C1B768", "c_G_Gaia2_mag_C1B916",
    "c_G_Gaia2_mag_C1M467", "c_G_Gaia2_mag_C1M506", "c_G_Gaia2_mag_C1M515",
    "c_G_Gaia2_mag_C1M549", "c_G_Gaia2_mag_C1M656", "c_G_Gaia2_mag_C1M716",
    "c_G_Gaia2_mag_C1M747", "c_G_Gaia2_mag_C1M825", "c_G_Gaia2_mag_C1M861", "c_G_Gaia2_mag_C1M965",
]
FEATURE_NAMES = XP_COLS + F_PLX_COLS + OBSERVED_COLOR_COLS + SYNTHESIZED_COLOR_COLS
assert len(FEATURE_NAMES) == 153, len(FEATURE_NAMES)
SYNTH_MAG_COLS = [c[len("c_G_"):] for c in SYNTHESIZED_COLOR_COLS]   # GaiaXPy output names

AUX_COLS = [
    "source_id", "ra", "dec", "l", "b",
    "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag",
    "catwise_w1", "catwise_w2",
    "parallax", "parallax_error", "parallax_zpt", "parallax_corr", "ruwe",
    "in_table1", "in_training_sample", "in_our_training", "plx_zpt_applied", "xp_both_bands",
    "mh_xgboost", "teff_xgboost", "logg_xgboost", "n_nan_features",
    # quality-flag diagnostics
    "snr_bp", "snr_rp", "phot_bp_rp_excess_factor", "c_star", "c_star_sigma",
    "phot_bp_n_obs", "phot_rp_n_obs",
    "bp_n_transits", "rp_n_transits", "bp_n_contaminated_transits", "rp_n_contaminated_transits",
    "bp_n_blended_transits", "rp_n_blended_transits", "xp_crowded_frac",
    "bp_n_relevant_bases", "rp_n_relevant_bases",
    "in_qso_candidates", "in_galaxy_candidates", "non_single_star", "duplicated_source",
    "ipd_frac_multi_peak", "phot_variable",
]
AUX_F32 = ["phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "catwise_w1", "catwise_w2",
           "parallax", "parallax_error", "parallax_zpt", "parallax_corr", "ruwe",
           "mh_xgboost", "teff_xgboost", "logg_xgboost",
           "snr_bp", "snr_rp", "phot_bp_rp_excess_factor", "c_star", "c_star_sigma", "xp_crowded_frac"]
AUX_INT32 = ["phot_bp_n_obs", "phot_rp_n_obs", "bp_n_transits", "rp_n_transits",
             "bp_n_contaminated_transits", "rp_n_contaminated_transits", "bp_n_blended_transits",
             "rp_n_blended_transits", "bp_n_relevant_bases", "rp_n_relevant_bases", "non_single_star",
             "ipd_frac_multi_peak"]
AUX_BOOL = ["in_table1", "in_training_sample", "in_our_training", "plx_zpt_applied", "xp_both_bands",
            "in_qso_candidates", "in_galaxy_candidates", "duplicated_source", "phot_variable"]


# --------------------------------------------------------------------------- #
# Logging / performance tracking
# --------------------------------------------------------------------------- #
def log(msg):
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')} pid{os.getpid()}] {msg}", flush=True)


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def disk_usage_gb(path):
    try:
        u = shutil.disk_usage(path)
        return {"total_gb": round(u.total / 1e9, 1), "used_gb": round(u.used / 1e9, 1),
                "free_gb": round(u.free / 1e9, 1)}
    except OSError:
        return {}


class Perf:
    """Collects per-step timings/memory. Use `with perf.step("name") as rec:`
    and put extra numbers into `rec`."""

    def __init__(self, scope):
        self.scope = scope
        self.steps = []
        self.t0 = time.perf_counter()

    @contextlib.contextmanager
    def step(self, name, **extra):
        rec = {"scope": self.scope, "step": name,
               "t_start": dt.datetime.now().isoformat(timespec="seconds"),
               "rss_before_mb": round(rss_mb(), 1)}
        rec.update(extra)
        t_wall, t_cpu = time.perf_counter(), time.process_time()
        ok = True
        try:
            yield rec
        except Exception:
            ok = False
            raise
        finally:
            rec["wall_s"] = round(time.perf_counter() - t_wall, 3)
            rec["cpu_s"] = round(time.process_time() - t_cpu, 3)
            rec["rss_after_mb"] = round(rss_mb(), 1)
            rec["peak_rss_mb"] = round(peak_rss_mb(), 1)
            rec["ok"] = ok
            self.steps.append(rec)
            extras = {k: v for k, v in rec.items()
                      if k not in ("scope", "step", "t_start", "ok", "wall_s", "cpu_s",
                                   "rss_before_mb", "rss_after_mb", "peak_rss_mb")}
            log(f"{self.scope} | {name}: {rec['wall_s']:.2f}s wall, {rec['cpu_s']:.2f}s cpu, "
                f"rss {rec['rss_before_mb']:.0f}->{rec['rss_after_mb']:.0f} MB"
                + (f" | {extras}" if extras else ""))

    def total_wall(self):
        return round(time.perf_counter() - self.t0, 3)

    def wall(self, name):
        return sum(s["wall_s"] for s in self.steps if s["step"] == name)


def write_json_atomic(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def read_manifest(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Gaia bucket listing
# --------------------------------------------------------------------------- #
def s3_list(session, prefix):
    keys, marker = [], None
    while True:
        params = {"prefix": prefix, "delimiter": "/", "max-keys": 1000}
        if marker:
            params["marker"] = marker
        r = session.get(CDN_LIST, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall("s3:Contents", S3_NS):
            keys.append((c.find("s3:Key", S3_NS).text, int(c.find("s3:Size", S3_NS).text)))
        trunc = root.find("s3:IsTruncated", S3_NS)
        if trunc is not None and trunc.text == "true":
            nm = root.find("s3:NextMarker", S3_NS)
            marker = nm.text if (nm is not None and nm.text) else keys[-1][0]
        else:
            break
    return keys


def fetch_md5sums(session, prefix):
    out = {}
    r = session.get(CDN_DL + prefix + "_MD5SUM.txt", timeout=60)
    if r.status_code != 200:
        log(f"WARNING: could not fetch {prefix}_MD5SUM.txt (HTTP {r.status_code}); md5 checks disabled")
        return out
    for line in r.text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[os.path.basename(parts[-1].lstrip("*"))] = parts[0].lower()
    return out


def build_keys_table(session):
    rows = {}
    for tag, prefix in (("gs", GS_PREFIX), ("xp", XP_PREFIX), ("xs", XS_PREFIX)):
        md5s = fetch_md5sums(session, prefix)
        for key, size in s3_list(session, prefix):
            m = KEY_RE.search(key)
            if not m:
                continue
            lo, hi = int(m.group(1)), int(m.group(2))
            rec = rows.setdefault((lo, hi), {"lo": lo, "hi": hi})
            rec[f"{tag}_key"] = key
            rec[f"{tag}_size"] = size
            rec[f"{tag}_md5"] = md5s.get(os.path.basename(key), "")
    df = pd.DataFrame(sorted(rows.values(), key=lambda r: r["lo"]))
    df.insert(0, "idx", np.arange(len(df)))
    missing = df[df.isna().any(axis=1)]
    if len(missing):
        raise RuntimeError(f"{len(missing)} partitions lack a gaia_source/XP counterpart:\n{missing.head()}")
    assert len(df) == N_PARTITIONS_EXPECTED, f"expected {N_PARTITIONS_EXPECTED} partitions, got {len(df)}"
    assert df.lo.iloc[0] == 0 and df.hi.iloc[-1] == N_HP8 - 1
    assert (df.lo.values[1:] == df.hi.values[:-1] + 1).all(), "partition ranges are not contiguous"
    return df


def load_keys(session, keys_file, refresh, perf):
    if os.path.exists(keys_file) and not refresh:
        df = pd.read_csv(keys_file, sep="\t", dtype={"gs_md5": str, "xp_md5": str, "xs_md5": str},
                         keep_default_na=False)
        if "xs_key" in df.columns:
            log(f"loaded {len(df)} partition keys from {keys_file}")
            return df
        log(f"{keys_file} predates the xp_summary product; re-listing the bucket")
    with perf.step("list_keys") as rec:
        df = build_keys_table(session)
        rec["n_partitions"] = len(df)
        rec["gs_total_gb"] = round(df.gs_size.sum() / 1e9, 1)
        rec["xp_total_gb"] = round(df.xp_size.sum() / 1e9, 1)
    os.makedirs(os.path.dirname(keys_file), exist_ok=True)
    tmp = f"{keys_file}.tmp{os.getpid()}"            # unique: concurrent jobs may list at the same time
    df.to_csv(tmp, sep="\t", index=False)
    try:
        os.replace(tmp, keys_file)
    except FileNotFoundError:
        if not os.path.exists(keys_file):
            raise
    log(f"wrote {keys_file}")
    return df


def select_partitions(keys, args):
    if args.start_idx is not None or args.end_idx is not None:
        s = 0 if args.start_idx is None else args.start_idx
        e = len(keys) - 1 if args.end_idx is None else args.end_idx
        sel = keys[(keys.idx >= s) & (keys.idx <= e)]
    else:
        start, end = args.start, args.end
        if start >= N_HP8:   # full source_id given
            start >>= HP8_SHIFT
        if end >= N_HP8:
            end >>= HP8_SHIFT
        if end < start:
            raise SystemExit(f"--end ({end}) < --start ({start})")
        sel = keys[(keys.hi >= start) & (keys.lo <= end)]
    if len(sel) == 0:
        raise SystemExit("no partitions selected")
    return sel.reset_index(drop=True)


def key_of(row):
    return f"{int(row.lo):06d}-{int(row.hi):06d}"


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def md5_file(path, chunk=16 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(session, key, dest, expected_size, expected_md5, retries=5):
    url = CDN_DL + key
    part = dest + ".part"
    if os.path.exists(dest) and os.path.getsize(dest) == expected_size:
        return {"bytes": expected_size, "cached": True, "md5_ok": None}
    delay = 5
    for attempt in range(1, retries + 1):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have > expected_size:
                os.remove(part)
                have = 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with session.get(url, stream=True, timeout=(15, 300), headers=headers) as r:
                if have and r.status_code != 206:      # server ignored the range -> restart
                    have = 0
                r.raise_for_status()
                with open(part, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(chunk_size=8 << 20):
                        f.write(chunk)
            size = os.path.getsize(part)
            if size != expected_size:
                raise IOError(f"size mismatch {size} != {expected_size}")
            md5_ok = None
            if expected_md5:
                got = md5_file(part)
                md5_ok = got == expected_md5
                if not md5_ok:
                    os.remove(part)
                    raise IOError(f"md5 mismatch {got} != {expected_md5}")
            os.replace(part, dest)
            return {"bytes": size, "cached": False, "md5_ok": md5_ok, "attempts": attempt}
        except Exception as e:   # noqa: BLE001
            log(f"download attempt {attempt}/{retries} failed for {os.path.basename(key)}: {e}")
            if attempt == retries:
                raise
            time.sleep(delay)
            delay *= 3


# --------------------------------------------------------------------------- #
# Parsing Gaia ECSV files
# --------------------------------------------------------------------------- #
def count_comment_lines(path):
    n = 0
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                n += 1
            else:
                break
    return n


def read_ecsv_gz(path, include_columns, column_types, row_filter=None):
    """Stream a Gaia .csv.gz (ECSV) file with pyarrow, materialising only
    `include_columns`. `row_filter(batch) -> boolean Array` is applied per batch."""
    n_comment = count_comment_lines(path)
    ro = pacsv.ReadOptions(skip_rows=n_comment, block_size=BLOCK_SIZE, use_threads=True)
    co = pacsv.ConvertOptions(include_columns=include_columns, column_types=column_types,
                              null_values=["null", ""], strings_can_be_null=True)
    batches = []
    with pa.OSFile(path, "rb") as raw, pa.CompressedInputStream(raw, "gzip") as stream:
        reader = pacsv.open_csv(stream, read_options=ro, convert_options=co)
        for batch in reader:
            if row_filter is not None:
                batch = batch.filter(row_filter(batch))
            if batch.num_rows:
                batches.append(batch)
    if not batches:
        return pa.table({c: pa.array([], type=column_types[c]) for c in include_columns})
    return pa.Table.from_batches(batches)


def parse_array_column(col, n_expected):
    """'[v0,v1,...]' strings -> (n, n_expected) float64 array; NaN rows where null."""
    strs = pc.utf8_trim(col, characters="[]() ").to_pylist()
    out = np.full((len(strs), n_expected), np.nan, dtype=np.float64)
    good = [i for i, s in enumerate(strs) if s]
    if not good:
        return out
    flat = np.fromstring(",".join(strs[i] for i in good), sep=",", dtype=np.float64)
    if flat.size == len(good) * n_expected:
        out[good] = flat.reshape(len(good), n_expected)
    else:   # ragged -> slow per-row fallback
        for i in good:
            v = np.fromstring(strs[i], sep=",", dtype=np.float64)
            if v.size == n_expected:
                out[i] = v
    return out


# --------------------------------------------------------------------------- #
# Table 1 (Andrae et al. 2023)
# --------------------------------------------------------------------------- #
def ensure_table1_parquet(csv_path, pq_path, perf):
    if os.path.exists(pq_path):
        return
    if not os.path.exists(csv_path):
        raise SystemExit(f"Table 1 CSV not found: {csv_path} (and no parquet at {pq_path})")
    log(f"converting Table 1 CSV -> parquet (one-time): {csv_path} -> {pq_path}")
    os.makedirs(os.path.dirname(pq_path), exist_ok=True)
    tmp = pq_path + f".tmp{os.getpid()}"
    with perf.step("table1_csv_to_parquet") as rec:
        ro = pacsv.ReadOptions(block_size=BLOCK_SIZE, use_threads=True)
        co = pacsv.ConvertOptions(column_types=TABLE1_TYPES, null_values=["null", ""],
                                  true_values=["True", "true", "TRUE"],
                                  false_values=["False", "false", "FALSE"])
        writer, last, n = None, -1, 0
        reader = pacsv.open_csv(csv_path, read_options=ro, convert_options=co)
        for batch in reader:
            sid = batch.column("source_id").to_numpy()
            if sid[0] <= last or not np.all(np.diff(sid) > 0):
                raise RuntimeError("Table 1 is not strictly sorted by source_id; range filters would be wrong")
            last = int(sid[-1])
            tbl = pa.Table.from_batches([batch])
            if writer is None:
                writer = pq.ParquetWriter(tmp, tbl.schema, compression="zstd")
            writer.write_table(tbl, row_group_size=1_000_000)
            n += batch.num_rows
        writer.close()
        os.replace(tmp, pq_path)
        rec["rows"] = n
        rec["parquet_bytes"] = os.path.getsize(pq_path)
    log(f"Table 1 parquet ready: {n:,} rows")


def read_table1_range(pq_path, lo_sid, hi_sid):
    tbl = pq.read_table(
        pq_path,
        columns=["source_id", "catwise_w1", "catwise_w2", "in_training_sample",
                 "mh_xgboost", "teff_xgboost", "logg_xgboost"],
        filters=[("source_id", ">=", lo_sid), ("source_id", "<", hi_sid)],
    )
    return tbl.to_pandas()


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def compute_parallax_zeropoint(df):
    """Lindegren et al. (2021) zero-point via gaiadr3_zeropoint. NaN where not applicable."""
    from zero_point import zpt   # pip install gaiadr3-zeropoint
    zpt.load_tables()
    zp = np.full(len(df), np.nan)
    m = (df.astrometric_params_solved.isin([31, 95])
         & df.phot_g_mean_mag.between(6.0, 21.0)
         & (df.nu_eff_used_in_astrometry.notna() | df.pseudocolour.notna())).to_numpy()
    if m.any():
        zp[m] = zpt.get_zpt(df.phot_g_mean_mag.to_numpy()[m],
                            df.nu_eff_used_in_astrometry.to_numpy()[m],
                            df.pseudocolour.to_numpy()[m],
                            df.ecl_lat.to_numpy()[m],
                            df.astrometric_params_solved.to_numpy()[m],
                            _warnings=False)
    return zp


def synthetic_photometry(xp_df, bp, bp_err, rp, rp_err, batch_size, perf):
    """GaiaXPy `generate` on rows with both bands. Returns (DataFrame of
    SYNTH_MAG_COLS aligned to xp_df rows, NaN where skipped; both-bands mask)."""
    from gaiaxpy import PhotometricSystem, generate
    systems = [PhotometricSystem.Stromgren_Std, PhotometricSystem.JPLUS,
               PhotometricSystem.PanSTARRS1_Std, PhotometricSystem.Sky_Mapper,
               PhotometricSystem.Gaia_2]
    n = len(xp_df)
    both = ~(np.isnan(bp).any(axis=1) | np.isnan(rp).any(axis=1))
    idx = np.flatnonzero(both)
    zeros_corr = np.zeros(N_COEFF * (N_COEFF - 1) // 2, dtype=np.float64)  # only feeds mag *errors*
    result = pd.DataFrame(np.nan, index=np.arange(n), columns=SYNTH_MAG_COLS, dtype=np.float64)
    for start in range(0, len(idx), batch_size):
        sel = idx[start:start + batch_size]
        inp = pd.DataFrame({
            "source_id": xp_df.source_id.to_numpy()[sel],
            "bp_n_parameters": np.full(len(sel), N_COEFF, dtype=np.int16),
            "bp_standard_deviation": xp_df.bp_standard_deviation.to_numpy()[sel],
            "bp_coefficients": list(bp[sel]),
            "bp_coefficient_errors": list(bp_err[sel]),
            "bp_coefficient_correlations": [zeros_corr] * len(sel),
            "rp_n_parameters": np.full(len(sel), N_COEFF, dtype=np.int16),
            "rp_standard_deviation": xp_df.rp_standard_deviation.to_numpy()[sel],
            "rp_coefficients": list(rp[sel]),
            "rp_coefficient_errors": list(rp_err[sel]),
            "rp_coefficient_correlations": [zeros_corr] * len(sel),
        })
        with perf.step("synth_photometry_batch", rows=len(sel)):
            with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
                out = generate(inp, photometric_system=systems, save_file=False)
        missing = [c for c in SYNTH_MAG_COLS if c not in out.columns]
        if missing:
            raise RuntimeError(f"GaiaXPy output lacks {missing}; got columns {list(out.columns)}")
        out = out.set_index("source_id").reindex(inp.source_id.to_numpy())
        result.iloc[sel, :] = out[SYNTH_MAG_COLS].to_numpy(dtype=np.float64)
    return result, both


def build_features(df, bp, rp, synth, plx_col):
    """Assemble the 153 features in the exact training order. Returns float32 (n,153)."""
    G = df.phot_g_mean_mag.to_numpy(dtype=np.float64)
    BP = df.phot_bp_mean_mag.to_numpy(dtype=np.float64)
    RP = df.phot_rp_mean_mag.to_numpy(dtype=np.float64)
    W1 = df.catwise_w1.to_numpy(dtype=np.float64)
    W2 = df.catwise_w2.to_numpy(dtype=np.float64)
    plx = df[plx_col].to_numpy(dtype=np.float64)

    feats = {}
    xp_norm = 10.0 ** ((15.0 - G) / 2.5)                      # Andrae et al. appendix A
    for i in range(N_COEFF):
        feats[f"xp_bp_{i:02d}"] = bp[:, i] / xp_norm
    for i in range(N_COEFF):
        feats[f"xp_rp_{i:02d}"] = rp[:, i] / xp_norm
    for name, m in zip(F_PLX_COLS, (G, BP, RP, W1, W2)):        # Andrae et al. eq. (1)
        feats[name] = plx * 10.0 ** (m / 5.0)
    feats["c_G_BP"] = G - BP
    feats["c_G_RP"] = G - RP
    feats["c_BP_RP"] = BP - RP
    feats["c_BP_W2"] = BP - W2
    feats["c_G_W1"] = G - W1
    feats["c_G_W2"] = G - W2
    feats["c_W1_W2"] = W1 - W2
    for name, col in zip(SYNTHESIZED_COLOR_COLS, SYNTH_MAG_COLS):
        feats[name] = G - synth[col].to_numpy(dtype=np.float64)
    X = np.column_stack([feats[c] for c in FEATURE_NAMES]).astype(np.float32)
    assert X.shape[1] == 153
    return X


# --------------------------------------------------------------------------- #
# Stage 1: features for one partition (runs in a worker process)
# --------------------------------------------------------------------------- #
def _worker_init(threads):
    pa.set_cpu_count(threads)
    pa.set_io_thread_count(threads)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(threads)
    except ImportError:
        pass


def prepare_partition(row, args, versions):
    """Download, parse, join, derive features, write features/<key>.parquet.
    Returns the manifest dict (also written to manifests/<key>.json)."""
    lo, hi = int(row["lo"]), int(row["hi"])
    key = f"{lo:06d}-{hi:06d}"
    lo_sid, hi_sid = lo << HP8_SHIFT, (hi + 1) << HP8_SHIFT
    perf = Perf(key)
    session = requests.Session()
    out_path = os.path.join(args.out_dir, "features", f"{key}.parquet")
    manifest_path = os.path.join(args.out_dir, "manifests", f"{key}.json")
    workdir = os.path.join(args.workdir, key)
    os.makedirs(workdir, exist_ok=True)
    log(f"=== features {key} (idx {int(row['idx'])}): gaia_source {row['gs_size']/1e6:.0f} MB, "
        f"XP {row['xp_size']/1e6:.0f} MB ===")

    gs_path = os.path.join(workdir, os.path.basename(row["gs_key"]))
    xp_path = os.path.join(workdir, os.path.basename(row["xp_key"]))
    xs_path = os.path.join(workdir, os.path.basename(row["xs_key"]))
    training_ids = np.load(args.training_ids)
    stats = {"key": key, "lo": lo, "hi": hi, "idx": int(row["idx"]), "stage": "features", "schema_version": SCHEMA_VERSION,
             "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID")}
    try:
        # 1. download ----------------------------------------------------------
        with perf.step("download_gaia_source", bytes=int(row["gs_size"])) as rec:
            rec.update(download(session, row["gs_key"], gs_path, int(row["gs_size"]), row["gs_md5"] or None))
        rec["MB_per_s"] = round(rec["bytes"] / 1e6 / max(rec["wall_s"], 1e-9), 1)
        with perf.step("download_xp", bytes=int(row["xp_size"])) as rec:
            rec.update(download(session, row["xp_key"], xp_path, int(row["xp_size"]), row["xp_md5"] or None))
        rec["MB_per_s"] = round(rec["bytes"] / 1e6 / max(rec["wall_s"], 1e-9), 1)
        with perf.step("download_xp_summary", bytes=int(row["xs_size"])) as rec:
            rec.update(download(session, row["xs_key"], xs_path, int(row["xs_size"]), row["xs_md5"] or None))
        stats["download_s"] = sum(perf.wall(k) for k in ("download_gaia_source", "download_xp", "download_xp_summary"))
        stats["download_bytes"] = int(row["gs_size"] + row["xp_size"] + row["xs_size"])

        # 2. parse -------------------------------------------------------------
        with perf.step("parse_gaia_source") as rec:
            gs = read_ecsv_gz(gs_path, GS_USECOLS, GS_TYPES,
                              row_filter=lambda b: pc.equal(b.column("has_xp_continuous"), "True"))
            gs = gs.drop(["has_xp_continuous"]).to_pandas()
            rec["rows_with_xp"] = len(gs)
        with perf.step("parse_xp") as rec:
            xp_tbl = read_ecsv_gz(xp_path, XP_USECOLS, XP_TYPES)
            if args.max_rows and xp_tbl.num_rows > args.max_rows:
                xp_tbl = xp_tbl.slice(0, args.max_rows)
            bp = parse_array_column(xp_tbl.column("bp_coefficients"), N_COEFF)
            bp_err = parse_array_column(xp_tbl.column("bp_coefficient_errors"), N_COEFF)
            rp = parse_array_column(xp_tbl.column("rp_coefficients"), N_COEFF)
            rp_err = parse_array_column(xp_tbl.column("rp_coefficient_errors"), N_COEFF)
            xp = xp_tbl.drop(["bp_coefficients", "bp_coefficient_errors",
                              "rp_coefficients", "rp_coefficient_errors"]).to_pandas()
            del xp_tbl
            n_xp_rows = len(xp)
            rec["rows"] = n_xp_rows
            rec["rows_missing_bp"] = int(np.isnan(bp).any(axis=1).sum())
            rec["rows_missing_rp"] = int(np.isnan(rp).any(axis=1).sum())
        with perf.step("parse_xp_summary") as rec:
            xs = read_ecsv_gz(xs_path, XS_USECOLS, XS_TYPES).to_pandas()
            rec["rows"] = len(xs)
        sid = xp.source_id.to_numpy()
        assert ((sid >= lo_sid) & (sid < hi_sid)).all(), "XP source_id outside partition range"
        if not args.keep_raw:
            for p in (gs_path, xp_path, xs_path):
                os.remove(p)

        # 3. join gaia_source x XP ---------------------------------------------
        with perf.step("join_gaia_source") as rec:
            order = np.argsort(sid, kind="stable")
            xp, bp, bp_err, rp, rp_err = (xp.iloc[order].reset_index(drop=True), bp[order],
                                          bp_err[order], rp[order], rp_err[order])
            df = xp.merge(gs, on="source_id", how="left", validate="one_to_one")
            rec["rows"] = len(df)
            rec["rows_without_gaia_source"] = int(df.ra.isna().sum())
            del gs
            df = df.merge(xs, on="source_id", how="left", validate="one_to_one")
            rec["rows_without_xp_summary"] = int(df.bp_n_transits.isna().sum())
            del xs
            for c in GS_BOOL_STRINGS:
                df[c] = df[c] == "True"
            df["phot_variable"] = df.phot_variable_flag == "VARIABLE"
            df = df.drop(columns=["phot_variable_flag"])

        # 4. Table 1 -------------------------------------------------------------
        with perf.step("merge_table1") as rec:
            t1 = read_table1_range(args.table1_parquet, lo_sid, hi_sid)
            rec["table1_rows_in_range"] = len(t1)
            df = df.merge(t1, on="source_id", how="left", validate="one_to_one")
            df["in_table1"] = df.catwise_w1.notna()
            df["in_training_sample"] = df.in_training_sample.fillna(False).astype(bool)
            rec["rows_matched"] = int(df.in_table1.sum())
            del t1
        if args.require_table1:
            keep = df.in_table1.to_numpy()
            df, bp, bp_err, rp, rp_err = (df[keep].reset_index(drop=True), bp[keep], bp_err[keep],
                                          rp[keep], rp_err[keep])

        # 5. parallax zero-point -------------------------------------------------
        with perf.step("parallax_zeropoint") as rec:
            df["parallax_zpt"] = np.nan
            if not args.no_zeropoint:
                try:
                    df["parallax_zpt"] = compute_parallax_zeropoint(df)
                    rec["status"] = "ok"
                except Exception as e:   # noqa: BLE001
                    log(f"WARNING: zero-point failed ({e!r}); using raw parallax")
                    rec["status"] = f"failed: {e!r}"
            else:
                rec["status"] = "disabled"
            df["plx_zpt_applied"] = df.parallax_zpt.notna()
            df["parallax_corr"] = np.where(df.plx_zpt_applied, df.parallax - df.parallax_zpt, df.parallax)
            rec["rows_zpt_applied"] = int(df.plx_zpt_applied.sum())

        # 5b. diagnostics behind the quality flags --------------------------------
        with perf.step("diagnostics") as rec:
            with np.errstate(invalid="ignore", divide="ignore"):
                df["snr_bp"] = np.linalg.norm(bp, axis=1) / np.linalg.norm(bp_err, axis=1)   # De Angeli+23 sec 5.3
                df["snr_rp"] = np.linalg.norm(rp, axis=1) / np.linalg.norm(rp_err, axis=1)
                x = (df.phot_bp_mean_mag - df.phot_rp_mean_mag).to_numpy(dtype=np.float64)
                f_color = np.where(
                    x < 0.5, 1.154360 + 0.033772 * x + 0.032277 * x ** 2,
                    np.where(x < 4.0, 1.162004 + 0.011464 * x + 0.049255 * x ** 2 - 0.005879 * x ** 3,
                             1.057572 + 0.140537 * x))                                     # Riello+21 eq. 6
                df["c_star"] = df.phot_bp_rp_excess_factor.to_numpy(dtype=np.float64) - f_color
                G = df.phot_g_mean_mag.to_numpy(dtype=np.float64)
                df["c_star_sigma"] = CSTAR_SIGMA_C0 + CSTAR_SIGMA_C1 * G ** CSTAR_SIGMA_M    # Riello+21 eq. 18
                cb = ((df.bp_n_contaminated_transits + df.bp_n_blended_transits) / df.bp_n_transits).to_numpy(dtype=np.float64)
                cr = ((df.rp_n_contaminated_transits + df.rp_n_blended_transits) / df.rp_n_transits).to_numpy(dtype=np.float64)
                df["xp_crowded_frac"] = np.fmax(cb, cr)
            df["in_our_training"] = np.isin(df.source_id.to_numpy(), training_ids)
            rec["rows_in_our_training"] = int(df.in_our_training.sum())
            rec["median_snr_bp"] = round(float(np.nanmedian(df.snr_bp)), 2)
            rec["median_snr_rp"] = round(float(np.nanmedian(df.snr_rp)), 2)
            rec["rows_qso_or_galaxy"] = int((df.in_qso_candidates | df.in_galaxy_candidates).sum())

        # 6. synthetic photometry ------------------------------------------------
        with perf.step("synth_photometry_total") as rec:
            if args.no_synth:
                synth = pd.DataFrame(np.nan, index=np.arange(len(df)), columns=SYNTH_MAG_COLS)
                both = ~(np.isnan(bp).any(axis=1) | np.isnan(rp).any(axis=1))
                rec["status"] = "disabled"
            else:
                synth, both = synthetic_photometry(df, bp, bp_err, rp, rp_err, args.synth_batch, perf)
                rec["status"] = "ok"
            rec["rows"] = int(both.sum())
            rec["rows_with_all_synth_mags"] = int(synth.notna().all(axis=1).sum())
        df["xp_both_bands"] = both

        # 7. features ------------------------------------------------------------
        with perf.step("build_features") as rec:
            plx_col = "parallax_corr" if args.plx_correction == "lindegren" else "parallax"
            X = build_features(df, bp, rp, synth, plx_col)
            df["n_nan_features"] = np.isnan(X).sum(axis=1).astype(np.uint8)
            rec["rows_complete"] = int((df.n_nan_features == 0).sum())

        # 8. write ---------------------------------------------------------------
        with perf.step("write_parquet") as rec:
            aux = df[AUX_COLS].copy()
            for c in AUX_F32:
                aux[c] = aux[c].astype(np.float32)
            for c in AUX_INT32:
                aux[c] = aux[c].astype("Int32")               # nullable: missing xp_summary rows stay null
            for c in AUX_BOOL:
                aux[c] = aux[c].fillna(False).astype(bool)
            out = pd.concat([aux.reset_index(drop=True), pd.DataFrame(X, columns=FEATURE_NAMES)], axis=1)
            tbl = pa.Table.from_pandas(out, preserve_index=False)
            meta = dict(tbl.schema.metadata or {})
            meta[b"feature_names"] = json.dumps(FEATURE_NAMES).encode()
            meta[b"pipeline"] = json.dumps({"script": "process_partitions.py", "plx_column": plx_col,
                                            "versions": versions}).encode()
            tbl = tbl.replace_schema_metadata(meta)
            tmp = out_path + f".tmp{os.getpid()}"
            pq.write_table(tbl, tmp, compression="zstd", row_group_size=65536)
            os.replace(tmp, out_path)
            rec["rows"] = len(out)
            rec["bytes"] = os.path.getsize(out_path)

        stats.update({
            "rows_xp": n_xp_rows, "rows_out": len(out),
            "rows_in_table1": int(df.in_table1.sum()),
            "rows_in_our_training": int(df.in_our_training.sum()),
            "rows_complete_features": int((df.n_nan_features == 0).sum()),
            "plx_column": plx_col,
            "output_bytes": os.path.getsize(out_path),
            "features_wall_s": perf.total_wall(),
            "features_peak_rss_mb": round(peak_rss_mb(), 1),
            "features_steps": perf.steps,
            "features_finished": dt.datetime.now().isoformat(timespec="seconds"),
        })
        write_json_atomic(stats, manifest_path)
        log(f"{key}: features done in {stats['features_wall_s']:.1f}s -> {out_path} "
            f"({stats['output_bytes']/1e6:.1f} MB)")
        return stats
    finally:
        shutil.rmtree(workdir, ignore_errors=not args.keep_raw)


# --------------------------------------------------------------------------- #
# Stage 2: model evaluation
# --------------------------------------------------------------------------- #
def install_lf2i_stub():
    """Make predict_*.pkl loadable without the private lf2i package by
    registering an empty SqrtWaldo class under lf2i.test_statistics.waldo.
    Returns True if the stub was installed (i.e. real lf2i is unavailable)."""
    try:
        import lf2i  # noqa: F401
        return False
    except ImportError:
        pass
    pkg = types.ModuleType("lf2i")
    ts = types.ModuleType("lf2i.test_statistics")
    waldo = types.ModuleType("lf2i.test_statistics.waldo")

    class Waldo:            # attributes are restored from the pickle's __dict__
        pass

    class SqrtWaldo(Waldo):
        pass

    waldo.Waldo, waldo.SqrtWaldo = Waldo, SqrtWaldo
    pkg.test_statistics, ts.waldo = ts, waldo
    sys.modules.update({"lf2i": pkg, "lf2i.test_statistics": ts, "lf2i.test_statistics.waldo": waldo})
    return True


def waldo_mean_logvar(waldo, X):
    """Conditional mean and LOG-variance from a fitted (Sqrt)Waldo: `estimator`
    predicts E[theta|x], `cond_variance_estimator` was trained on log(residual^2)."""
    mu = np.asarray(waldo.estimator.predict(X), dtype=np.float64).reshape(-1)
    logvar = np.asarray(waldo.cond_variance_estimator.predict(X), dtype=np.float64).reshape(-1)
    return mu, logvar


def waldo_epsilon(waldo):
    """Variance floor Waldo.evaluate applies (script/1D_intervals.py pins it at 1e-6)."""
    return float(getattr(waldo, "cond_variance_epsilon", 1e-6))


def lf2i_commit():
    """Git commit of the lf2i submodule next to this script, if any."""
    import subprocess
    sub = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "submodules", "lf2i")
    try:
        return subprocess.run(["git", "-C", sub, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
    except Exception:   # noqa: BLE001
        return None


# ---- quality flags ---------------------------------------------------------------
FLAG_DEFS = [  # (bit, name, description); thresholds are CLI options recorded in the metadata
    (0, "LOW_SNR_XP", "min(snr_bp, snr_rp) < snr_min  (global S/N = |coeff|_2 / |coeff_err|_2, De Angeli+23 sec 5.3)"),
    (1, "FLUX_EXCESS", "|c_star| > cstar_nsigma * sigma_cstar(G)  (Riello+21 corrected BP/RP flux excess; blending/contamination)"),
    (2, "FEW_TRANSITS", "min(bp_n_transits, rp_n_transits) < min_transits  (xp_summary)"),
    (3, "DISJOINT_CI_TEFF", "t_eff 68% confidence region not connected: a gap overlapping the dense training range, "
                             "at least half the 68% normal PI width"),
    (4, "DISJOINT_CI_LOGG", "log_g 68% confidence region not connected (same rule)"),
    (5, "DISJOINT_CI_MH", "m_h 68% confidence region not connected (same rule)"),
    (6, "PREDICTED_OOD", PREDICTED_OOD_RULE),
    (7, "TRAIN_SOURCE", "Gaia source used in training the models"),
    (8, "XP_CROWDED", "max over bands of (contaminated + blended) / n_transits > max_crowded_frac  (De Angeli+23 sec 5.2)"),
    (9, "XP_NOISE_ONLY", "bp_n_relevant_bases <= 2 or rp_n_relevant_bases <= 2  (spectrum consistent with noise, De Angeli+23 sec 3.4.3)"),
    (10, "NON_STELLAR", "in_qso_candidates or in_galaxy_candidates  (Andrae+23 sec 4.3)"),
    (11, "NO_CATWISE", "not in Andrae Table 1: W1/W2 features missing"),
    (12, "NO_PARALLAX", "parallax missing: f_plx features missing"),
    (13, "FAINT_XP", "phot_g_mean_mag > 17.65  (beyond the DR3 XP publication limit)"),
    (14, "NOT_EVALUATED", "no usable XP coefficients; all predictions NaN"),
]
FLAG_BIT = {name: bit for bit, name, _ in FLAG_DEFS}
FLAG_INPUT_COLS = ["source_id", "ra", "dec", "phot_g_mean_mag", "parallax", "in_table1", "snr_bp", "snr_rp",
                   "c_star", "c_star_sigma", "bp_n_transits", "rp_n_transits", "xp_crowded_frac",
                   "bp_n_relevant_bases", "rp_n_relevant_bases", "in_qso_candidates", "in_galaxy_candidates",
                   "in_our_training"]


def flag_thresholds(args):
    return {"snr_min": args.snr_min, "cstar_nsigma": args.cstar_nsigma, "min_transits": args.min_transits,
            "max_crowded_frac": args.max_crowded_frac, "faint_g": 17.65, "noise_only_max_bases": 2}


def compute_quality_flags(aux, preds, good, grid_bounds, labels, thr):
    """uint32 bitmask per star from the features-file diagnostics (`aux`, dict of arrays),
    the prediction columns (`preds`) and the evaluated mask."""
    n = len(good)
    flags = np.zeros(n, dtype=np.uint32)

    def setbit(name, mask):
        flags[np.asarray(mask, dtype=bool)] |= np.uint32(1 << FLAG_BIT[name])

    with np.errstate(invalid="ignore"):
        snr = np.fmin(aux["snr_bp"], aux["snr_rp"])
        setbit("LOW_SNR_XP", np.isnan(snr) | (snr < thr["snr_min"]))
        cs, css = aux["c_star"], aux["c_star_sigma"]
        setbit("FLUX_EXCESS", np.isfinite(cs) & np.isfinite(css) & (np.abs(cs) > thr["cstar_nsigma"] * css))
        ntr = np.fmin(aux["bp_n_transits"], aux["rp_n_transits"])
        setbit("FEW_TRANSITS", np.isnan(ntr) | (ntr < thr["min_transits"]))
        for name, label in (("DISJOINT_CI_TEFF", "t_eff"), ("DISJOINT_CI_LOGG", "log_g"), ("DISJOINT_CI_MH", "m_h")):
            key = f"{label}_ci68_connected"
            if key in preds:
                setbit(name, good & ~preds[key] & ~preds[f"{label}_ci68_empty"])
        ood = np.zeros(n, dtype=bool)
        for label in [l for l in labels if l in RELEASE_PARAMS]:   # released parameters only (metalsxp.flags)
            if f"{label}_out_of_train_range" in preds:
                ood |= preds[f"{label}_out_of_train_range"]
            else:                                   # no CI stage: fall back to the train+calib point estimate
                p = preds[f"{label}_pred"]
                lo, hi = grid_bounds[label]
                ood |= np.isfinite(p) & ((p < lo) | (p > hi))
        setbit("PREDICTED_OOD", ood)
        setbit("TRAIN_SOURCE", aux["in_our_training"])
        cf = aux["xp_crowded_frac"]
        setbit("XP_CROWDED", np.isfinite(cf) & (cf > thr["max_crowded_frac"]))
        nb = np.fmin(aux["bp_n_relevant_bases"], aux["rp_n_relevant_bases"])
        setbit("XP_NOISE_ONLY", np.isfinite(nb) & (nb <= thr["noise_only_max_bases"]))
        setbit("NON_STELLAR", aux["in_qso_candidates"] | aux["in_galaxy_candidates"])
        setbit("NO_CATWISE", ~aux["in_table1"])
        setbit("NO_PARALLAX", ~np.isfinite(aux["parallax"]))
        setbit("FAINT_XP", np.isfinite(aux["phot_g_mean_mag"]) & (aux["phot_g_mean_mag"] > thr["faint_g"]))
        setbit("NOT_EVALUATED", ~good)
    return flags


def flag_counts(flags):
    return {name: int(((flags >> bit) & 1).sum()) for bit, name, _ in FLAG_DEFS}


# ---- training set: grid bounds, conformal quantiles, training ids -------------------
_TRAIN_CACHE = {}


def load_train_set(train_pkl, names_pkl):
    """(params float32 (n,7), samples float32 (n,153), names) from andrae_train_set.pkl; cached."""
    key = (train_pkl, names_pkl)
    if key not in _TRAIN_CACHE:
        with open(train_pkl, "rb") as f:
            params, samples = pickle.load(f)
        with open(names_pkl, "rb") as f:
            names = pickle.load(f)
        _TRAIN_CACHE[key] = (np.asarray(params, dtype=np.float32), np.asarray(samples, dtype=np.float32), list(names))
    return _TRAIN_CACHE[key]


def calibration_split(params, samples, names, label):
    """The calibration half T' used by 1D_intervals.py for `label`: (params (n,1), samples (n,153))."""
    pdx = names.index(label)
    valid_idx = np.flatnonzero(~np.isnan(params[:, pdx]))
    _, _, calib_pos = uniform_split(len(valid_idx))
    calib_idx = valid_idx[calib_pos]
    return params[calib_idx, pdx:pdx + 1], samples[calib_idx]


def compute_conformal_quantiles(train_pkl, names_pkl, labels, load_model, out_json):
    """Split-conformal quantile q of the calibration scores (theta - mu)^2 / var per label and
    level, exactly as lf2i.utils.other_methods.split_conformal_prediction_sets computes it
    (train-only model, unclipped variance, quantile level ceil((n+1)*level)/n, method='higher')."""
    params, samples, names = load_train_set(train_pkl, names_pkl)
    out = {}
    for label in labels:
        cal_p, cal_x = calibration_split(params, samples, names, label)
        waldo = load_model(label)
        mu, logvar = waldo_mean_logvar(waldo, cal_x)
        scores = ((cal_p.reshape(-1) - mu) ** 2 / np.exp(logvar))
        n = len(scores)
        rec = {"n_calib": int(n)}
        for lk, lvl in LEVELS.items():
            level = min(1.0, np.ceil((n + 1) * lvl) / n)
            rec[lk] = float(np.quantile(scores, level, method="higher"))
        out[label] = rec
        log(f"conformal quantiles {label}: " + ", ".join(f"{lk}={rec[lk]:.4f}" for lk in LEVELS) + f"  (n_calib {n})")
    write_json_atomic(out, out_json)
    log(f"wrote {out_json}")
    return out


def load_or_compute(path, labels, compute, what, require_prepared):
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
    elif require_prepared:
        raise SystemExit(f"{what} missing at {path}; run `process_partitions.py --prepare` once before the array jobs")
    else:
        log(f"{what} {path} missing; computing")
        d = compute()
    missing = [l for l in labels if l not in d]
    if missing:
        raise SystemExit(f"{what} missing entries for {missing}")
    return d


def load_or_compute_conformal(args, labels, load_model):
    cq = load_or_compute(args.conformal_quantiles, labels,
                         lambda: compute_conformal_quantiles(args.train_set, args.param_names, labels, load_model,
                                                             args.conformal_quantiles),
                         "conformal quantiles", args.require_prepared)
    return {l: {lk: float(cq[l][lk]) for lk in LEVELS} | {"n_calib": int(cq[l]["n_calib"])} for l in labels}


def ensure_training_ids(args):
    """source_ids of the model training set = training_set_complete.parquet minus the held-out
    open-cluster ids (the rows of andrae_train_set.pkl). Cached as an int64 .npy."""
    if os.path.exists(args.training_ids):
        return np.load(args.training_ids)
    if args.require_prepared:
        raise SystemExit(f"training ids missing at {args.training_ids}; run --prepare first")
    log(f"training ids {args.training_ids} missing; building from {args.train_parquet}")
    sid = pq.read_table(args.train_parquet, columns=["source_id"]).column("source_id").to_numpy().astype(np.int64)
    with open(args.heldout_ids, "rb") as f:
        heldout = np.asarray(list(pickle.load(f)), dtype=np.int64)
    ids = np.unique(sid[~np.isin(sid, heldout)])
    tmp = args.training_ids + f".tmp{os.getpid()}"
    np.save(tmp, ids)
    os.replace(tmp + ".npy" if not tmp.endswith(".npy") else tmp, args.training_ids)
    log(f"training ids: {len(ids):,} sources -> {args.training_ids}")
    return ids


class ModelBank:
    """Loads the pickles once and provides point/variance/PI/conformal/CI evaluation per label.

    Mirrors script/1D_intervals.py (NN-calibrated models, 2026-10-06; see UPDATES.md):
      point, var  = predict_{L}_train_and_calibration: estimator mean, exp(logvar)
      PI          = mean +/- z * sqrt(var)                       (gaussian_prediction_sets)
      CI center   = calibrate_{L}.test_statistic (SqrtWaldo fit on the train split) mean
      CP          = {theta : (mean_to - theta)^2 / var_to <= q}  (split_conformal_prediction_sets,
                    q = calibration-set quantile), snapped to the grid
      CI          = {theta : |theta - mean_to| / sqrt(max(var_to, eps)) <= cv(theta)}
                    reduced with classify_region            (lf2i.inference, region_form='full')
    Grid: two-tier (5000 dense points on the stored train_grid_bounds = [p1, p99] of the
    train+calib labels, plus 500 sparse points per side out to full_grid_bounds), NOT
    uniformly spaced. cv(theta) is the per-level ScaledQuantileRegressor (feed-forward NN,
    constant outside the dense range) in calibrate_{L}.pkl, tabulated once on the grid.
    Flags: out_of_train_range = CI-center point estimate outside the dense range;
    connected = no gap in the accepted region that overlaps the dense range and is at
    least half the star's 68% normal prediction-interval width.
    """

    def __init__(self, args):
        self.args = args
        self.labels = args.params
        self.level_keys = args.levels
        self.need_ci = args.ci_method in ("lf2i-fast", "lf2i")
        self.se_scale = SE_SCALE
        self.stub = install_lf2i_stub()
        if self.stub:
            raise SystemExit("the real lf2i package is required (calibrate_*.pkl holds the grid bounds, the "
                             "train-only SqrtWaldo and the NN critical values); pip install -e submodules/lf2i")
        log(f"model bank: ci-method {args.ci_method}, models {args.models_dir}")
        self.tc, self.to, self.cal, self.crit, self.grid = {}, {}, {}, {}, {}
        self.dense, self.full, self.eps, self.timing = {}, {}, {}, {}
        for label in self.labels:
            t0 = time.perf_counter()
            self.tc[label] = self._load(f"predict_{label}_train_and_calibration.pkl")
            n_feat = getattr(self.tc[label].estimator, "n_features_in_", None)
            if n_feat not in (None, 153):
                raise SystemExit(f"{label}: model expects {n_feat} features, pipeline produces 153")
            cal = self._load(f"calibrate_{label}.pkl")
            for attr in ("test_statistic", "calibration_model", "train_grid_bounds", "full_grid_bounds"):
                if not hasattr(cal, attr):
                    raise SystemExit(f"{label}: calibrate pickle lacks `{attr}` (predates the NN-calibrated models)")
            self.cal[label] = cal
            self.to[label] = cal.test_statistic                 # SqrtWaldo fit on the train split only
            self.eps[label] = waldo_epsilon(self.to[label])
            self.dense[label] = (float(cal.train_grid_bounds[0]), float(cal.train_grid_bounds[1]))
            self.full[label] = (float(cal.full_grid_bounds[0]), float(cal.full_grid_bounds[1]))
            grid = build_two_tier_grid(*self.dense[label], *self.full[label], GRID_SIZE, APPENDAGE_POINTS_PER_SIDE)
            # lf2i evaluates on a float32 copy of the grid; use the same values for bit-level agreement
            self.grid[label] = np.asarray(grid, dtype=np.float32).astype(np.float64)
            if self.need_ci:
                cm = cal.calibration_model
                if not isinstance(cm, dict):
                    raise SystemExit(f"{label}: calibration_model is not a dict")
                missing = [lk for lk in self.level_keys if lk not in cm]
                if missing:
                    raise SystemExit(f"{label}: calibration_model lacks levels {missing}; has {list(cm)}")
                self.crit[label] = {}
                for lk in self.level_keys:
                    t1 = time.perf_counter()
                    self.crit[label][lk] = self.critical_values(label, lk)
                    self.timing[f"nn_critical_values_{label}_{lk}_s"] = round(time.perf_counter() - t1, 4)
            log(f"loaded models for {label} in {time.perf_counter() - t0:.1f}s (rss {rss_mb():.0f} MB); "
                f"grid {len(self.grid[label])} pts, dense [{self.dense[label][0]:.4g}, {self.dense[label][1]:.4g}], "
                f"full [{self.full[label][0]:.4g}, {self.full[label][1]:.4g}]")
        self.cq = load_or_compute_conformal(args, self.labels, lambda l: self.to[l])

    def _load(self, name):
        path = os.path.join(self.args.models_dir, name)
        with open(path, "rb") as f:
            return pickle.load(f)

    # -- critical values on the theta grid (what lf2i.inference computes per call) --
    def critical_values(self, label, level_key):
        qr = self.cal[label].calibration_model[level_key]
        theta = self.grid[label].reshape(-1, 1).astype(np.float32)
        try:
            from lf2i.utils.calibration_diagnostics_inputs import preprocess_predict_quantile_regression
            inp = preprocess_predict_quantile_regression(theta, qr, 1)
        except ImportError:
            inp = theta
        out = qr.predict(inp)
        if hasattr(out, "detach"):
            out = out.detach().cpu().numpy()
        out = np.asarray(out, dtype=np.float64)
        if out.ndim == 2 and out.shape[1] > 1:          # multi-quantile regressor: pick this level's column
            qs = [float(q) for q in getattr(qr, "quantiles", [])]
            lvl = LEVELS[level_key]
            col = int(np.argmin([abs(q - lvl) for q in qs])) if qs else 0
            out = out[:, col]
        cv = out.reshape(-1)
        if cv.shape[0] != len(self.grid[label]) or not np.all(np.isfinite(cv)):
            raise RuntimeError(f"{label}/{level_key}: bad critical value table (shape {cv.shape})")
        return cv

    # -- evaluation ----------------------------------------------------------
    def point_pi(self, label, X, mu=None, logvar=None):
        if mu is None:
            mu, logvar = waldo_mean_logvar(self.tc[label], X)
        var = np.exp(logvar) * self.se_scale ** 2          # bias-corrected variance
        sd = np.sqrt(var)
        out = {f"{label}_pred": mu, f"{label}_var": var}
        for lk in self.level_keys:
            z = norm.ppf(1 - (1 - LEVELS[lk]) / 2)
            tag = lk.replace("0.", "")
            out[f"{label}_pi{tag}_lo"] = mu - z * sd
            out[f"{label}_pi{tag}_hi"] = mu + z * sd
        return out

    def cp_fast(self, label, X, mu=None, logvar=None):
        """Split-conformal set {theta : (mu - theta)^2 / var <= q} = [mu - h, mu + h] with
        h = sqrt(q var), reported as the min/max grid point inside it (NaN + empty if none).
        Grid is non-uniform, so the bounds are located with searchsorted."""
        if mu is None:
            mu, logvar = waldo_mean_logvar(self.to[label], X)
        var = np.exp(logvar)
        grid = self.grid[label]
        n_grid = len(grid)
        out = {}
        for lk in self.level_keys:
            h = np.sqrt(self.cq[label][lk] * var)
            lo_i = np.searchsorted(grid, mu - h, side="left")
            hi_i = np.searchsorted(grid, mu + h, side="right") - 1
            empty = (lo_i > n_grid - 1) | (hi_i < 0) | (lo_i > hi_i) | ~np.isfinite(h)
            lo_i = np.clip(lo_i, 0, n_grid - 1)
            hi_i = np.clip(hi_i, 0, n_grid - 1)
            tag = lk.replace("0.", "")
            out[f"{label}_cp{tag}_lo"] = np.where(empty, np.nan, grid[lo_i])
            out[f"{label}_cp{tag}_hi"] = np.where(empty, np.nan, grid[hi_i])
            out[f"{label}_cp{tag}_empty"] = empty
        return out

    @staticmethod
    def _connected_rows(acc, grid, dense_lo, dense_hi, min_gap):
        """classify_region's connectedness for a block of acceptance masks (rows x grid):
        False where some hole between consecutive accepted points overlaps the dense
        range and is at least min_gap[row] wide. Rows with no holes are True."""
        n_rows = acc.shape[0]
        connected = np.ones(n_rows, dtype=bool)
        any_acc = acc.any(axis=1)
        first = acc.argmax(axis=1)
        last = acc.shape[1] - 1 - acc[:, ::-1].argmax(axis=1)
        count = acc.sum(axis=1)
        has_hole = any_acc & (count != last - first + 1)
        for r in np.flatnonzero(has_hole):
            idx = np.flatnonzero(acc[r])
            g = np.flatnonzero(np.diff(idx) > 1)
            gap_lo, gap_hi = grid[idx[g]], grid[idx[g + 1]]
            bad = (gap_hi >= dense_lo) & (gap_lo <= dense_hi) & ((gap_hi - gap_lo) >= min_gap[r])
            if bad.any():
                connected[r] = False
        connected[~any_acc] = False
        return connected

    def ci_fast(self, label, X, mu=None, logvar=None, min_gap=None, block=2048):
        """Neyman inversion on the grid, vectorised: accept theta where the SqrtWaldo
        statistic <= cv(theta); reduce like classify_region (hull + connectedness)."""
        if mu is None:
            mu, logvar = waldo_mean_logvar(self.to[label], X)
        sd = np.sqrt(np.clip(np.exp(logvar), self.eps[label], None))
        grid = self.grid[label]
        n_grid = len(grid)
        dense_lo, dense_hi = self.dense[label]
        n = len(mu)
        if min_gap is None:
            min_gap = np.zeros(n)
        out = {f"{label}_ci_point": mu,
               f"{label}_out_of_train_range": (mu < dense_lo) | (mu > dense_hi)}
        for lk in self.level_keys:
            crit = self.crit[label][lk]
            lo, hi = np.full(n, np.nan), np.full(n, np.nan)
            connected, empty = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
            for s in range(0, n, block):
                lam = np.abs(grid[None, :] - mu[s:s + block, None]) / sd[s:s + block, None]
                acc = lam <= crit[None, :]
                any_acc = acc.any(axis=1)
                first = acc.argmax(axis=1)
                last = n_grid - 1 - acc[:, ::-1].argmax(axis=1)
                lo[s:s + block] = np.where(any_acc, grid[first], np.nan)
                hi[s:s + block] = np.where(any_acc, grid[last], np.nan)
                connected[s:s + block] = self._connected_rows(acc, grid, dense_lo, dense_hi, min_gap[s:s + block])
                empty[s:s + block] = ~any_acc
            tag = lk.replace("0.", "")
            out[f"{label}_ci{tag}_lo"], out[f"{label}_ci{tag}_hi"] = lo, hi
            out[f"{label}_ci{tag}_connected"], out[f"{label}_ci{tag}_empty"] = connected, empty
        return out

    def min_gap_width(self, label, X, mu_tc=None, logvar_tc=None):
        """classify_region's scale: half the 68% normal prediction-interval width (train+calib model)."""
        if mu_tc is None:
            mu_tc, logvar_tc = waldo_mean_logvar(self.tc[label], X)
        z = norm.ppf(1 - (1 - LEVELS["0.68"]) / 2)
        return 0.5 * (2 * z * self.se_scale * np.sqrt(np.exp(logvar_tc)))

    def ci_reference(self, label, X, min_gap, batch=500):
        """Reference: lf2i.inference(calibration_model='nn', region_form='full') + classify_region,
        exactly as script/1D_intervals.py (critical-value models are cached on the LF2I object)."""
        import torch
        cal = self.cal[label]
        grid = self.grid[label]
        dense_lo, dense_hi = self.dense[label]
        eval_grid = torch.as_tensor(grid, dtype=torch.float32).reshape(-1, 1)
        grid_1d = eval_grid.numpy().reshape(-1)
        mu, _ = waldo_mean_logvar(self.to[label], X)
        out = {f"{label}_ci_point": mu, f"{label}_out_of_train_range": (mu < dense_lo) | (mu > dense_hi)}
        complete = np.flatnonzero(~np.isnan(X).any(axis=1))   # lf2i refuses NaN features
        n = len(X)
        for lk in self.level_keys:
            reduced = []
            for s in range(0, len(complete), batch):
                rows = complete[s:s + batch]
                xb = torch.as_tensor(X[rows], dtype=torch.float)
                regions = cal.inference(
                    x=xb, evaluation_grid=eval_grid, confidence_level=float(LEVELS[lk]),
                    calibration_method="critical-values", calibration_model="nn",
                    region_form="full", verbose=False,
                )
                if len(regions) == 1 and len(xb) > 1 and isinstance(regions[0], (list, tuple)):
                    regions = regions[0]
                reduced.extend(classify_region(np.asarray(r).reshape(-1), grid_1d, dense_lo, dense_hi, min_gap[i])
                               for i, r in zip(rows, regions))
            tag = lk.replace("0.", "")
            lo, hi = np.full(n, np.nan), np.full(n, np.nan)
            connected, empty = np.zeros(n, dtype=bool), np.ones(n, dtype=bool)
            if reduced:
                lo[complete] = [r[0] for r in reduced]
                hi[complete] = [r[1] for r in reduced]
                connected[complete] = [r[2] for r in reduced]
                empty[complete] = np.isnan(lo[complete])
            out[f"{label}_ci{tag}_lo"], out[f"{label}_ci{tag}_hi"] = lo, hi
            out[f"{label}_ci{tag}_connected"], out[f"{label}_ci{tag}_empty"] = connected, empty
        return out

    def cp_reference(self, label, X):
        """Reference: lf2i.utils.other_methods.split_conformal_prediction_sets with the same
        calibration split 1D_intervals.py uses."""
        from lf2i.utils.other_methods import split_conformal_prediction_sets
        params, samples, names = load_train_set(self.args.train_set, self.args.param_names)
        cal_p, cal_x = calibration_split(params, samples, names, label)
        waldo = self.to[label]
        out = {}
        for lk in self.level_keys:
            b = split_conformal_prediction_sets(
                conditional_mean_estimator=waldo.estimator, conditional_variance_estimator=waldo.cond_variance_estimator,
                samples=X, param_grid=self.grid[label].reshape(-1, 1), confidence_level=float(LEVELS[lk]),
                param_dim=1, T_prime=(cal_p, cal_x),
            )
            tag = lk.replace("0.", "")
            out[f"{label}_cp{tag}_lo"], out[f"{label}_cp{tag}_hi"] = b[:, 0], b[:, 1]
            out[f"{label}_cp{tag}_empty"] = np.isnan(b[:, 0])
        return out

    def validate(self, X, n, out_path):
        """Check (a) the analytic SqrtWaldo statistic against waldo.evaluate, (b) ci_fast against
        the reference lf2i.inference + classify_region and (c) cp_fast against
        split_conformal_prediction_sets on n stars; write a JSON report. Returns (ok, report)."""
        import torch
        X = X[~np.isnan(X).any(axis=1)][:n]
        if len(X) == 0:
            raise SystemExit("--validate-ci: no rows with a complete feature vector to validate on")
        report = {"n": len(X), "grid_size": GRID_SIZE, "ci_method": self.args.ci_method, "labels": {}}
        ok = True
        for label in self.labels:
            grid = self.grid[label]
            step = float(np.median(np.diff(grid)))
            rep = {"eps": self.eps[label], "dense_bounds": list(self.dense[label]), "full_bounds": list(self.full[label]),
                   "n_grid": int(len(grid)), "dense_step": step,
                   "conformal_q": {lk: self.cq[label][lk] for lk in self.level_keys}}
            waldo = self.to[label]
            mu, logvar = waldo_mean_logvar(waldo, X)
            mu_tc, logvar_tc = waldo_mean_logvar(self.tc[label], X)
            min_gap = self.min_gap_width(label, X, mu_tc, logvar_tc)
            # (a) statistic
            sd = np.sqrt(np.clip(np.exp(logvar), self.eps[label], None))
            theta = np.random.default_rng(0).choice(grid, size=len(X)).astype(np.float32).reshape(-1, 1)
            try:
                lam_ref = np.asarray(waldo.evaluate(parameters=torch.as_tensor(theta),
                                                    samples=torch.as_tensor(X, dtype=torch.float),
                                                    mode="critical_values"), dtype=np.float64).reshape(-1)
                rel = np.abs(lam_ref - np.abs(theta.reshape(-1) - mu) / sd) / np.maximum(np.abs(lam_ref), 1e-9)
                rep["stat_max_rel_diff"] = float(rel.max())
                if rel.max() > 1e-4:
                    ok = False
            except Exception as e:   # noqa: BLE001
                rep["stat_check_error"] = repr(e)
                ok = False
            # (c) conformal
            fast_cp, ref_cp = self.cp_fast(label, X, mu, logvar), self.cp_reference(label, X)
            for lk in self.level_keys:
                tag = lk.replace("0.", "")
                d = np.abs(np.stack([fast_cp[f"{label}_cp{tag}_lo"] - ref_cp[f"{label}_cp{tag}_lo"],
                                     fast_cp[f"{label}_cp{tag}_hi"] - ref_cp[f"{label}_cp{tag}_hi"]]))
                both_nan = fast_cp[f"{label}_cp{tag}_empty"] & ref_cp[f"{label}_cp{tag}_empty"]
                d = np.where(both_nan[None, :], 0.0, d)
                finite = np.isfinite(d)
                rep[f"cp{tag}_max_abs_diff"] = float(d[finite].max()) if finite.any() else None
                rep[f"cp{tag}_frac_within_1_step"] = float(np.mean(d[finite] <= 1.5 * step)) if finite.any() else None
                rep[f"cp{tag}_nan_mismatch"] = int(np.isnan(d).sum())
                rep[f"cp{tag}_median_width_fast"] = float(np.nanmedian(fast_cp[f"{label}_cp{tag}_hi"] - fast_cp[f"{label}_cp{tag}_lo"]))
                if (rep[f"cp{tag}_frac_within_1_step"] is None or rep[f"cp{tag}_frac_within_1_step"] < 0.999
                        or rep[f"cp{tag}_nan_mismatch"]):
                    ok = False
            # (b) confidence
            if self.need_ci:
                fast = self.ci_fast(label, X, mu, logvar, min_gap)
                ref = self.ci_reference(label, X, min_gap)
                rep["out_of_train_range_frac"] = float(fast[f"{label}_out_of_train_range"].mean())
                for lk in self.level_keys:
                    tag = lk.replace("0.", "")
                    d = np.abs(np.stack([fast[f"{label}_ci{tag}_lo"] - ref[f"{label}_ci{tag}_lo"],
                                         fast[f"{label}_ci{tag}_hi"] - ref[f"{label}_ci{tag}_hi"]]))
                    both_nan = np.isnan(fast[f"{label}_ci{tag}_lo"]) & np.isnan(ref[f"{label}_ci{tag}_lo"])
                    d = np.where(both_nan[None, :], 0.0, d)
                    finite = np.isfinite(d)
                    rep[f"ci{tag}_max_abs_diff"] = float(d[finite].max()) if finite.any() else None
                    rep[f"ci{tag}_frac_within_1_step"] = float(np.mean(d[finite] <= 1.5 * step)) if finite.any() else None
                    rep[f"ci{tag}_nan_mismatch"] = int(np.isnan(d).sum())
                    rep[f"ci{tag}_connected_agree"] = float(np.mean(fast[f"{label}_ci{tag}_connected"] == ref[f"{label}_ci{tag}_connected"]))
                    rep[f"ci{tag}_frac_connected_fast"] = float(fast[f"{label}_ci{tag}_connected"].mean())
                    rep[f"ci{tag}_empty_fast"] = int(fast[f"{label}_ci{tag}_empty"].sum())
                    rep[f"ci{tag}_empty_ref"] = int(ref[f"{label}_ci{tag}_empty"].sum())
                    rep[f"ci{tag}_median_width_fast"] = float(np.nanmedian(fast[f"{label}_ci{tag}_hi"] - fast[f"{label}_ci{tag}_lo"]))
                    rep[f"ci{tag}_median_width_ref"] = float(np.nanmedian(ref[f"{label}_ci{tag}_hi"] - ref[f"{label}_ci{tag}_lo"]))
                    if (rep[f"ci{tag}_frac_within_1_step"] is None or rep[f"ci{tag}_frac_within_1_step"] < 0.999
                            or rep[f"ci{tag}_nan_mismatch"] or rep[f"ci{tag}_connected_agree"] < 0.999):
                        ok = False
            report["labels"][label] = rep
            log(f"validate {label}: {rep}")
        report["ok"] = ok
        write_json_atomic(report, out_path)
        return ok, report


def evaluate_partition(key, args, bank, versions):
    perf = Perf(key)
    feat_path = os.path.join(args.out_dir, "features", f"{key}.parquet")
    pred_path = os.path.join(args.out_dir, "predictions", f"{key}.parquet")
    manifest_path = os.path.join(args.out_dir, "manifests", f"{key}.json")
    manifest = read_manifest(manifest_path) or {"key": key}
    with perf.step("read_features") as rec:
        schema_names = pq.ParquetFile(feat_path).schema.names
        missing = [c for c in FLAG_INPUT_COLS if c not in schema_names]
        if missing:
            raise SystemExit(f"{key}: features file lacks {missing}; regenerate it with the current features stage")
        tbl = pq.read_table(feat_path, columns=FLAG_INPUT_COLS + FEATURE_NAMES)
        stored = json.loads(tbl.schema.metadata[b"feature_names"])
        assert stored == FEATURE_NAMES, "feature order in parquet differs from the pipeline's"
        X = np.column_stack([tbl.column(c).to_numpy(zero_copy_only=False) for c in FEATURE_NAMES]).astype(np.float32)
        aux = {}
        for c in FLAG_INPUT_COLS:
            col = tbl.column(c)
            if pa.types.is_boolean(col.type):
                aux[c] = col.fill_null(False).to_numpy(zero_copy_only=False).astype(bool)
            elif pa.types.is_integer(col.type) and c != "source_id":
                aux[c] = col.to_numpy(zero_copy_only=False).astype(np.float64)   # nulls -> NaN
            else:
                aux[c] = col.to_numpy(zero_copy_only=False)
        rec["rows"] = len(X)
    # rows without usable XP information get NaN predictions
    good = ~np.isnan(X[:, :2 * N_COEFF]).any(axis=1)
    Xg = X[good]
    n = len(X)
    n_eval = int(good.sum())
    cols = {"source_id": aux["source_id"], "ra": aux["ra"].astype(np.float64), "dec": aux["dec"].astype(np.float64)}
    preds = {}
    timing = {k: 0.0 for k in ("hgbr_point_var", "normal_pi", "conformal", "lf2i_inversion", "flags")}

    def scatter(vals):
        for k, v in vals.items():
            if v.dtype == bool:
                full = np.full(n, k.endswith("_empty"), dtype=bool)   # unevaluated: empty=True, connected/oor=False
                full[good] = v
                preds[k] = full
            else:
                full = np.full(n, np.nan, dtype=np.float64)
                full[good] = v
                preds[k] = full.astype(np.float32)

    for label in bank.labels:
        with perf.step(f"predict_{label}", rows=n_eval) as rec:
            t0 = time.perf_counter()
            mu_tc, logvar_tc = waldo_mean_logvar(bank.tc[label], Xg)   # tree models: point estimate + log-variance
            mu_to, logvar_to = waldo_mean_logvar(bank.to[label], Xg)   # train-only model (CI/CP center)
            t1 = time.perf_counter()
            scatter(bank.point_pi(label, Xg, mu_tc, logvar_tc))
            t2 = time.perf_counter()
            scatter(bank.cp_fast(label, Xg, mu_to, logvar_to))
            t3 = time.perf_counter()
            timing["hgbr_point_var"] += t1 - t0
            timing["normal_pi"] += t2 - t1
            timing["conformal"] += t3 - t2
            rec.update({"hgbr_s": round(t1 - t0, 3), "pi_s": round(t2 - t1, 3), "conformal_s": round(t3 - t2, 3)})
        if args.ci_method in ("lf2i-fast", "lf2i"):
            with perf.step(f"ci_{args.ci_method}_{label}") as rec:
                t0 = time.perf_counter()
                min_gap = bank.min_gap_width(label, Xg, mu_tc, logvar_tc)
                if args.ci_method == "lf2i-fast":
                    scatter(bank.ci_fast(label, Xg, mu_to, logvar_to, min_gap))
                else:
                    scatter(bank.ci_reference(label, Xg, min_gap))
                timing["lf2i_inversion"] += time.perf_counter() - t0
                rec["inversion_s"] = round(time.perf_counter() - t0, 3)
    with perf.step("quality_flags") as rec:
        t0 = time.perf_counter()
        thr = flag_thresholds(args)
        flags = compute_quality_flags(aux, preds, good, bank.dense, bank.labels, thr)
        cols["quality_flags"] = flags
        counts = flag_counts(flags)
        timing["flags"] += time.perf_counter() - t0
        rec.update({k: v for k, v in counts.items() if v})
    cols.update(preds)
    # per-star average runtimes (microseconds), summed over the 7 labels
    timing_us_per_star = {f"{k}_us_per_star": round(1e6 * v / max(n_eval, 1), 3) for k, v in timing.items()}
    timing_us_per_star["nn_critical_values_s_per_job"] = round(sum(bank.timing.values()), 4)
    with perf.step("write_predictions") as rec:
        out = pa.table(cols)
        meta = {b"pipeline": json.dumps({
            "script": "process_partitions.py", "schema_version": SCHEMA_VERSION, "ci_method": args.ci_method,
            "lf2i_commit": lf2i_commit(), "models_dir": args.models_dir,
            "dense_grid_bounds": bank.dense, "full_grid_bounds": bank.full, "grid_size": GRID_SIZE,
            "appendage_points_per_side": APPENDAGE_POINTS_PER_SIDE,
            "conformal_quantiles": bank.cq, "cond_variance_epsilon": bank.eps, "levels": args.levels,
            "labels": bank.labels, "flag_definitions": FLAG_DEFS, "flag_thresholds": thr,
            "timing_us_per_star": timing_us_per_star, "versions": versions}, default=str).encode()}
        out = out.replace_schema_metadata(meta)
        tmp = pred_path + f".tmp{os.getpid()}"
        pq.write_table(out, tmp, compression="zstd", row_group_size=65536)
        os.replace(tmp, pred_path)
        rec["bytes"] = os.path.getsize(pred_path)
    summary = {}
    for label in bank.labels:
        s = {"pi68_median_width": float(np.nanmedian(preds[f"{label}_pi68_hi"] - preds[f"{label}_pi68_lo"])),
             "cp68_median_width": float(np.nanmedian(preds[f"{label}_cp68_hi"] - preds[f"{label}_cp68_lo"])),
             "cp68_frac_empty": float(preds[f"{label}_cp68_empty"][good].mean()) if good.any() else None}
        if f"{label}_ci68_lo" in preds:
            s.update({"ci68_median_width": float(np.nanmedian(preds[f"{label}_ci68_hi"] - preds[f"{label}_ci68_lo"])),
                      "ci68_frac_connected": float(preds[f"{label}_ci68_connected"][good].mean()) if good.any() else None,
                      "ci68_frac_empty": float(preds[f"{label}_ci68_empty"][good].mean()) if good.any() else None,
                      "out_of_train_range_frac": float(preds[f"{label}_out_of_train_range"][good].mean()) if good.any() else None})
        summary[label] = s
    manifest.update({
        "stage": "predictions", "schema_version": SCHEMA_VERSION, "rows_evaluated": n_eval,
        "predictions_bytes": os.path.getsize(pred_path),
        "predictions_wall_s": perf.total_wall(), "predictions_steps": perf.steps,
        "timing_s": {k: round(v, 3) for k, v in timing.items()}, "timing_us_per_star": timing_us_per_star,
        "nn_critical_values_s": dict(bank.timing),
        "ci_method": args.ci_method, "labels": bank.labels, "ci_summary": summary,
        "flag_counts": counts, "flag_thresholds": thr,
        "predictions_finished": dt.datetime.now().isoformat(timespec="seconds"),
    })
    write_json_atomic(manifest, manifest_path)
    log(f"{key}: predictions done in {manifest['predictions_wall_s']:.1f}s -> {pred_path} | "
        + ", ".join(f"{k}={v}" for k, v in timing_us_per_star.items()))
    return manifest


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def package_versions():
    v = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
         "pyarrow": pa.__version__, "requests": requests.__version__}
    for mod in ("gaiaxpy", "zero_point", "sklearn", "torch", "lf2i", "catboost"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", "unknown")
        except Exception:   # noqa: BLE001
            v[mod] = None
    return v


def append_perf_csv(path, manifests, stage):
    fields = ["timestamp", "job_id", "host", "stage", "key", "idx", "rows_xp", "rows_out", "rows_in_table1",
              "rows_complete_features", "download_bytes", "download_s", "download_MB_per_s", "parse_xp_s",
              "synth_photometry_total_s", "features_wall_s", "features_peak_rss_mb", "output_bytes",
              "rows_evaluated", "predictions_wall_s", "predictions_bytes",
              "hgbr_point_var_us_per_star", "normal_pi_us_per_star", "conformal_us_per_star",
              "lf2i_inversion_us_per_star", "flags_us_per_star", "nn_critical_values_s_per_job"]
    new = not os.path.exists(path)
    if not new:
        with open(path, newline="") as f:
            r = csv.DictReader(f)
            if r.fieldnames != fields:          # older schema: rewrite with the new header
                old_rows = list(r)
                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "w", newline="") as g:
                    w = csv.DictWriter(g, fieldnames=fields, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(old_rows)
                os.replace(tmp, path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for m in manifests:
            steps = {}
            for st in m.get("features_steps", []):
                steps[st["step"]] = steps.get(st["step"], 0.0) + st["wall_s"]
            row = dict(m)
            row.update(m.get("timing_us_per_star", {}))
            row.update({
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "stage": stage,
                "job_id": os.environ.get("SLURM_JOB_ID", ""), "host": socket.gethostname(),
                "download_MB_per_s": round(m["download_bytes"] / 1e6 / max(m["download_s"], 1e-9), 1)
                if m.get("download_s") else None,
                "parse_xp_s": round(steps.get("parse_xp", 0), 2),
                "synth_photometry_total_s": round(steps.get("synth_photometry_total", 0), 2),
            })
            w.writerow(row)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sel = p.add_argument_group("partition selection")
    sel.add_argument("--start", type=int, default=0, help="first partition id (file-name number or full source_id)")
    sel.add_argument("--end", type=int, default=0, help="last partition id (inclusive)")
    sel.add_argument("--start-idx", type=int, default=None, help="alternative: first row index in keys.tsv")
    sel.add_argument("--end-idx", type=int, default=None, help="alternative: last row index in keys.tsv")
    io = p.add_argument_group("paths")
    io.add_argument("--out-dir", default=DEFAULT_OUT, help="features/, predictions/, manifests/, metrics/ go here")
    io.add_argument("--table1", default=DEFAULT_TABLE1, help="Andrae et al. Table 1 CSV")
    io.add_argument("--table1-parquet", default=None, help="sorted parquet copy (default <out-dir>/table1_catwise.parquet)")
    io.add_argument("--models-dir", default=DEFAULT_MODELS)
    io.add_argument("--train-set", default=DEFAULT_TRAIN_SET, help="andrae_train_set.pkl (grid bounds only)")
    io.add_argument("--param-names", default=DEFAULT_PARAM_NAMES, help="andrae_param_names.pkl")
    io.add_argument("--train-parquet", default=DEFAULT_TRAIN_PARQUET, help="training_set_complete.parquet (ids only)")
    io.add_argument("--heldout-ids", default=DEFAULT_HELDOUT_IDS, help="andrae_heldout_source_ids.pkl")
    io.add_argument("--training-ids", default=None, help="cached training source_id .npy (default <out-dir>/training_source_ids.npy)")
    io.add_argument("--conformal-quantiles", default=None,
                    help="JSON of split-conformal quantiles (default <out-dir>/conformal_quantiles.json; computed if missing)")
    io.add_argument("--workdir", default=None, help="scratch for raw downloads (default $LOCAL, else <out-dir>/tmp_raw)")
    io.add_argument("--keys-file", default=None, help="default <out-dir>/keys.tsv")
    io.add_argument("--refresh-keys", action="store_true")
    io.add_argument("--metrics-tag", default=None, help="name for the metrics JSON (default job id / timestamp)")
    st = p.add_argument_group("stages")
    st.add_argument("--stage", choices=["features", "predictions", "all"], default=None,
                    help="default: features, or all with --evaluate; predictions = only re-run the models")
    st.add_argument("--evaluate", action="store_true", help="run the models after the features (stage all)")
    st.add_argument("--skip-existing", action="store_true", help="skip partitions whose manifest already has the stage")
    st.add_argument("--prepare", action="store_true",
                    help="build the shared inputs (keys.tsv, Table 1 parquet, training ids, grid bounds, conformal "
                         "quantiles, quality_flags.json) and exit; run once before an array of jobs")
    st.add_argument("--require-prepared", action="store_true",
                    help="fail instead of building shared inputs on the fly (set in array jobs)")
    st.add_argument("--workers", type=int, default=None, help="parallel partitions in the features stage "
                                                             "(default max(1, cpus//3))")
    st.add_argument("--worker-threads", type=int, default=2, help="pyarrow/BLAS threads per worker")
    st.add_argument("--eval-threads", type=int, default=None, help="OMP/torch threads for the models "
                                                                  "(default SLURM_CPUS_PER_TASK)")
    opt = p.add_argument_group("feature options")
    opt.add_argument("--max-rows", type=int, default=0, help="only the first N XP rows per partition (tests)")
    opt.add_argument("--no-synth", action="store_true", help="skip GaiaXPy (31 features -> NaN)")
    opt.add_argument("--no-zeropoint", action="store_true")
    opt.add_argument("--plx-correction", choices=["lindegren", "none"], default="none",
                     help="which parallax feeds the f_plx_* features. Default none: the training set's f_plx_* "
                          "were verified (2026-09-26) to use the raw Gaia parallax, not the zero-point-corrected one")
    opt.add_argument("--synth-batch", type=int, default=10000)
    opt.add_argument("--require-table1", action="store_true", help="drop stars not in Table 1")
    opt.add_argument("--keep-raw", action="store_true")
    opt.add_argument("--block-mb", type=int, default=32, help="pyarrow CSV block size in MiB")
    ev = p.add_argument_group("evaluation options")
    ev.add_argument("--params", default=",".join(LABELS), help=f"comma list of labels (default {','.join(LABELS)})")
    ev.add_argument("--levels", default="0.68,0.95", help="interval levels, keys of calibrate_*.pkl")
    ev.add_argument("--ci-method", choices=["none", "gaussian", "lf2i-fast", "lf2i"], default="lf2i-fast",
                    help="gaussian: prediction intervals only (no lf2i needed); lf2i-fast (default): + LF2I "
                         "confidence intervals via tabulated critical values; lf2i: reference lf2i.inference "
                         "(slow, validation only)")
    ev.add_argument("--validate-ci", type=int, default=0, metavar="N",
                    help="before evaluating, compare lf2i-fast against lf2i.inference on N stars of the "
                         "first partition; abort on disagreement unless --force-ci")
    ev.add_argument("--force-ci", action="store_true")
    fl = p.add_argument_group("quality-flag thresholds (recorded in the output metadata)")
    fl.add_argument("--snr-min", type=float, default=10.0, help="LOW_SNR_XP: min(snr_bp, snr_rp) below this")
    fl.add_argument("--min-transits", type=int, default=15, help="FEW_TRANSITS: min(bp, rp) transits below this")
    fl.add_argument("--cstar-nsigma", type=float, default=3.0, help="FLUX_EXCESS: |C*| above this many sigma_C*(G)")
    fl.add_argument("--max-crowded-frac", type=float, default=0.5,
                    help="XP_CROWDED: (contaminated+blended)/transits above this in either band")
    p.add_argument("--compute-calibration", action="store_true",
                   help="utility: derive the conformal quantiles and exit")
    a = p.parse_args()
    a.out_dir = os.path.abspath(a.out_dir)
    a.table1_parquet = a.table1_parquet or os.path.join(a.out_dir, "table1_catwise.parquet")
    a.keys_file = a.keys_file or os.path.join(a.out_dir, "keys.tsv")
    a.workdir = a.workdir or os.environ.get("LOCAL") or os.path.join(a.out_dir, "tmp_raw")
    a.conformal_quantiles = a.conformal_quantiles or os.path.join(a.out_dir, "conformal_quantiles.json")
    a.training_ids = a.training_ids or os.path.join(a.out_dir, "training_source_ids.npy")
    if a.stage is None:
        a.stage = "all" if a.evaluate else "features"
    a.params = [s.strip() for s in a.params.split(",") if s.strip()]
    bad = [l for l in a.params if l not in LABELS]
    if bad:
        raise SystemExit(f"unknown labels {bad}; choose from {LABELS}")
    a.levels = [s.strip() for s in a.levels.split(",") if s.strip()]
    bad = [l for l in a.levels if l not in LEVELS]
    if bad:
        raise SystemExit(f"unknown levels {bad}; choose from {list(LEVELS)}")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    a.workers = a.workers or max(1, cpus // 3)
    a.eval_threads = a.eval_threads or cpus
    return a


def prepare_shared_inputs(args):
    """One-off construction of everything array jobs share (run before submitting the array)."""
    for sub in ("features", "predictions", "manifests", "metrics", "validation"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    perf = Perf("prepare")
    if args.prepare:
        session = requests.Session()
        load_keys(session, args.keys_file, args.refresh_keys, perf)
        ensure_table1_parquet(args.table1, args.table1_parquet, perf)
        ensure_training_ids(args)
        write_json_atomic({"flags": [{"bit": b, "value": 1 << b, "name": n, "rule": d} for b, n, d in FLAG_DEFS],
                           "thresholds": flag_thresholds(args)}, os.path.join(args.out_dir, "quality_flags.json"))
    if args.prepare or args.compute_calibration:
        if install_lf2i_stub():
            raise SystemExit("the real lf2i package is required to load calibrate_*.pkl")

        def load_train_only(label):
            with open(os.path.join(args.models_dir, f"calibrate_{label}.pkl"), "rb") as f:
                return pickle.load(f).test_statistic        # SqrtWaldo fit on the train split
        with perf.step("conformal_quantiles"):
            compute_conformal_quantiles(args.train_set, args.param_names, args.params, load_train_only,
                                        args.conformal_quantiles)
    log(f"prepare done in {perf.total_wall():.1f}s -> {args.out_dir}")


def main():
    args = parse_args()
    t_start = dt.datetime.now()
    global BLOCK_SIZE
    BLOCK_SIZE = args.block_mb << 20
    for sub in ("features", "predictions", "manifests", "metrics", "validation"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    os.makedirs(args.workdir, exist_ok=True)
    tag = args.metrics_tag or os.environ.get("SLURM_JOB_ID") or t_start.strftime("%Y%m%d_%H%M%S")
    versions = package_versions()
    if args.compute_calibration or args.prepare:
        prepare_shared_inputs(args)
        return
    log(f"host {socket.gethostname()} cpus {os.cpu_count()} workers {args.workers}x{args.worker_threads} "
        f"eval-threads {args.eval_threads} stage {args.stage} workdir {args.workdir} out {args.out_dir}")
    log(f"versions {versions}")
    disk_before = {"workdir": disk_usage_gb(args.workdir), "out_dir": disk_usage_gb(args.out_dir)}

    chunk_perf = Perf("chunk")
    session = requests.Session()
    pa.set_cpu_count(args.eval_threads)
    keys = load_keys(session, args.keys_file, args.refresh_keys, chunk_perf)
    sel = select_partitions(keys, args)
    manifests_dir = os.path.join(args.out_dir, "manifests")
    log(f"selected {len(sel)} partition(s) {key_of(sel.iloc[0])} .. {key_of(sel.iloc[-1])}; "
        f"{(sel.gs_size.sum() + sel.xp_size.sum() + sel.xs_size.sum())/1e9:.2f} GB of raw data")

    failures, feat_manifests, pred_manifests = [], [], []

    # ---- stage 1: features (parallel over partitions) -------------------------
    if args.stage in ("features", "all"):
        if args.require_prepared and not os.path.exists(args.table1_parquet):
            raise SystemExit(f"Table 1 parquet missing at {args.table1_parquet}; run --prepare first")
        ensure_table1_parquet(args.table1, args.table1_parquet, chunk_perf)
        ensure_training_ids(args)
        todo = []
        for _, row in sel.iterrows():
            m = read_manifest(os.path.join(manifests_dir, f"{key_of(row)}.json"))
            if args.skip_existing and m and m.get("stage") in ("features", "predictions") \
                    and m.get("schema_version") == SCHEMA_VERSION \
                    and os.path.exists(os.path.join(args.out_dir, "features", f"{key_of(row)}.parquet")):
                continue
            todo.append(row.to_dict())
        log(f"features stage: {len(todo)} partition(s) to process, {len(sel) - len(todo)} skipped")
        with chunk_perf.step("features_stage", n_partitions=len(todo)):
            if args.workers <= 1 or len(todo) <= 1:
                _worker_init(max(args.worker_threads, args.eval_threads))
                for row in todo:
                    try:
                        feat_manifests.append(prepare_partition(row, args, versions))
                    except Exception as e:   # noqa: BLE001
                        log(f"ERROR features {row['lo']:06d}-{row['hi']:06d}: {e!r}")
                        failures.append({"stage": "features", "key": f"{row['lo']:06d}-{row['hi']:06d}", "error": repr(e)})
            else:
                with cf.ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init,
                                            initargs=(args.worker_threads,)) as ex:
                    futs = {ex.submit(prepare_partition, row, args, versions): row for row in todo}
                    for fut in cf.as_completed(futs):
                        row = futs[fut]
                        try:
                            feat_manifests.append(fut.result())
                        except Exception as e:   # noqa: BLE001
                            log(f"ERROR features {row['lo']:06d}-{row['hi']:06d}: {e!r}")
                            failures.append({"stage": "features", "key": f"{row['lo']:06d}-{row['hi']:06d}",
                                             "error": repr(e)})
        if feat_manifests:
            append_perf_csv(os.path.join(args.out_dir, "metrics", "performance_log.csv"), feat_manifests, "features")

    # ---- stage 2: predictions (sequential, models loaded once) ----------------
    if args.stage in ("predictions", "all"):
        os.environ.setdefault("OMP_NUM_THREADS", str(args.eval_threads))
        failed_keys = {f["key"] for f in failures}
        todo = []
        for _, row in sel.iterrows():
            key = key_of(row)
            if key in failed_keys or not os.path.exists(os.path.join(args.out_dir, "features", f"{key}.parquet")):
                if key not in failed_keys:
                    failures.append({"stage": "predictions", "key": key, "error": "features parquet missing"})
                continue
            m = read_manifest(os.path.join(manifests_dir, f"{key}.json"))
            if args.skip_existing and m and m.get("stage") == "predictions" and m.get("ci_method") == args.ci_method \
                    and m.get("schema_version") == SCHEMA_VERSION \
                    and os.path.exists(os.path.join(args.out_dir, "predictions", f"{key}.parquet")):
                continue
            todo.append(key)
        log(f"predictions stage: {len(todo)} partition(s) to evaluate")
        if todo:
            with chunk_perf.step("load_models"):
                try:
                    import torch
                    torch.set_num_threads(args.eval_threads)
                except ImportError:
                    pass
                bank = ModelBank(args)
                log(f"lf2i commit: {lf2i_commit()}")
            if args.validate_ci:
                with chunk_perf.step("validate_ci", n=args.validate_ci):
                    tbl = pq.read_table(os.path.join(args.out_dir, "features", f"{todo[0]}.parquet"), columns=FEATURE_NAMES)
                    X = np.column_stack([tbl.column(c).to_numpy(zero_copy_only=False) for c in FEATURE_NAMES]).astype(np.float32)
                    X = X[~np.isnan(X[:, :2 * N_COEFF]).any(axis=1)]
                    ok, _ = bank.validate(X, args.validate_ci,
                                          os.path.join(args.out_dir, "validation", f"lf2i_fast_check_{tag}.json"))
                if not ok and not args.force_ci:
                    raise SystemExit("fast intervals disagree with the lf2i reference; see validation/ (use --force-ci to override)")
            with chunk_perf.step("predictions_stage", n_partitions=len(todo)):
                for key in todo:
                    try:
                        pred_manifests.append(evaluate_partition(key, args, bank, versions))
                    except Exception as e:   # noqa: BLE001
                        log(f"ERROR predictions {key}: {e!r}")
                        failures.append({"stage": "predictions", "key": key, "error": repr(e)})
            if pred_manifests:
                append_perf_csv(os.path.join(args.out_dir, "metrics", "performance_log.csv"), pred_manifests, "predictions")

    # ---- summary ----------------------------------------------------------------
    summary = {
        "tag": tag, "started": t_start.isoformat(timespec="seconds"),
        "finished": dt.datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(), "cpus": os.cpu_count(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "args": vars(args), "versions": versions,
        "n_partitions_selected": len(sel), "n_features_done": len(feat_manifests),
        "n_predictions_done": len(pred_manifests), "failures": failures,
        "total_wall_s": chunk_perf.total_wall(),
        "download_bytes": sum(m.get("download_bytes", 0) for m in feat_manifests),
        "download_s": round(sum(m.get("download_s", 0) for m in feat_manifests), 2),
        "rows_out": sum(m.get("rows_out", 0) for m in feat_manifests),
        "features_bytes": sum(m.get("output_bytes", 0) for m in feat_manifests),
        "predictions_bytes": sum(m.get("predictions_bytes", 0) for m in pred_manifests),
        "main_peak_rss_mb": round(peak_rss_mb(), 1),
        "worker_peak_rss_mb_max": max([m.get("features_peak_rss_mb", 0) for m in feat_manifests] or [0]),
        "disk_before": disk_before,
        "disk_after": {"workdir": disk_usage_gb(args.workdir), "out_dir": disk_usage_gb(args.out_dir)},
        "chunk_steps": chunk_perf.steps,
        "features": feat_manifests, "predictions": pred_manifests,
    }
    write_json_atomic(summary, os.path.join(args.out_dir, "metrics", f"metrics_{tag}.json"))
    log("=" * 78)
    log(f"chunk {tag}: {len(feat_manifests)} features / {len(pred_manifests)} predictions of {len(sel)} "
        f"partitions in {summary['total_wall_s']:.1f}s; downloaded {summary['download_bytes']/1e9:.2f} GB; "
        f"rows {summary['rows_out']:,}; features {summary['features_bytes']/1e6:.0f} MB; "
        f"predictions {summary['predictions_bytes']/1e6:.0f} MB; main peak RSS {summary['main_peak_rss_mb']:.0f} MB; "
        f"worker peak RSS {summary['worker_peak_rss_mb_max']:.0f} MB")
    if failures:
        log(f"FAILURES ({len(failures)}): {failures}")
        with open(os.path.join(args.out_dir, "metrics", "failures.tsv"), "a") as f:
            for fl in failures:
                f.write(f"{tag}\t{fl['stage']}\t{fl['key']}\t{fl['error']}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
