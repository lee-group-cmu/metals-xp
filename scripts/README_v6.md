# v6 Experiment Suite — 3-Parameter Pipeline (LOGG, TEFF, M_H)

Companion to the top-level `ACTION_PLAN.md`. All runs execute on wright
(`/home/export/jdingram/main/metals-xp`, conda env `parametric-cd`) and share
`SEED=42`, the v5 data split, and 1/2/3-sigma levels `[0.683, 0.955, 0.997]`.

> **Do NOT upgrade lf2i before these runs.** The scripts target the lf2i dev
> snapshot installed on wright (pre-2026-06-05 refactor). Current dev HEAD
> moved `ParametricCDFEstimator` and has a `NameError` bug for `loss='pinball'`.

## Run matrix

| Script (`scripts/`) | RUN_NAME | What varies | Reuses from v5 | Est. wall |
|---|---|---|---|---|
| `run_pipeline_andrae_3params_v6_calib_mm3s.py` | `andrae_v6_3p_calib_mm3s` | multimodal weight (Gaussians at α = 1−γ for each σ level) + post-calibration; owns the multi-level **HPD coverage reference** | NPE + ts_calib | ~5–7 h |
| `run_pipeline_andrae_3params_v6_calib_unif.py` | `andrae_v6_3p_calib_unif` | uniform weight (unweighted CRPS/pinball) + post-calibration | NPE + ts_calib | ~4–6 h |
| `run_pipeline_andrae_3params_v6_calib_pe99.py` | `andrae_v6_3p_calib_pe99` | **point-estimate weight**: unimodal gaussian at α=0.99, bw 0.05 (prioritizes the upper-CDF focal region; sets rely on post-calibration) | NPE + ts_calib | ~4–6 h |
| `run_pipeline_andrae_3params_v6_calib_gb.py` | `andrae_v6_3p_calib_gb` | critical values via CatBoost quantile regression (per level) | NPE + ts_calib | ~2–3 h |
| `run_pipeline_andrae_3params_v6_calib_nn.py` | `andrae_v6_3p_calib_nn` | critical values via NN quantile regression (per level) | NPE + ts_calib | ~2–3 h |
| `run_pipeline_andrae_3params_v6_sel_mh.py` | `andrae_v6_3p_sel_mh` | **selection effect**: training thinned by logistic P(keep\|M_H), midpoint −0.5, width 0.15; multimodal calib | nothing (new NPE) | ~12–14 h |
| `run_pipeline_andrae_3params_v6_sel_rand.py` | `andrae_v6_3p_sel_rand` | size-matched random-thinning control | nothing (new NPE) | ~12–14 h |

The no-selection / gaussian-1σ reference is the completed
`andrae_split_v5_3PARAMS_0.68_weight` run (not re-run).

## Submit (tonight — all six, in this order)

```bash
cd /home/export/jdingram/main/metals-xp && git pull
sbatch scripts/submit_v6_sel_mh.sh        # long poles first
sbatch scripts/submit_v6_sel_rand.sh
sbatch scripts/submit_v6_calib_mm3s.sh
sbatch scripts/submit_v6_calib_unif.sh
sbatch scripts/submit_v6_calib_gb.sh
sbatch scripts/submit_v6_calib_nn.sh
squeue -u jdingram
```

No inter-job dependencies: every job reads only the (existing) v5 checkpoints
plus its own outputs. HPD sharing across calib variants is resolved when the
notebooks load checkpoints, not between jobs.

## Checkpoint schema (`data/runs/<RUN_NAME>/<RUN_NAME>_<tag>.pkl`)

| Tag | Contents |
|---|---|
| `npe` | (sel runs only) `inference`, `posterior`, `theta_train`, `feat_mean/std`, prior info |
| `calib` | p-value variants: `calib_estimator` (fit on `[:fit_end]`), full `ts_calib`/`theta_calib`/`x_calib`, weight-fn metadata. QR variants: `qr_models` = {level key → fitted regressor} |
| `inference` | per-level dicts `confidence_regions` / `hpd_regions` (keyed `'0.68' / '0.95' / '1.00'` = `f'{lvl:.2f}'`), `focal_points` (p-value variants), `confidence_regions_recal`, `eval_grid`, `ts_diag_10`, targets, `alpha_recal`, `holdout_p_values` |
| `diag_multi` | `cd_diag` keyed `'683' / '955' / '997'` (+ `'..._recal'`): indicators, cat-gb conditional coverage (`{'iterations': 300, 'depth': 4}`); plus `ts_diag_eval`, `p_diag`, diag stars |
| `hpd_cov_multi` | (mm3s + sel runs) per-level HPD indicators + cat-gb conditional coverage on the same 40k diag stars |
| `pe` | STEP 7: truths + `pe_focal`, `pe_mode`, `pe_mean`, `pe_median` (p-value variants), per-level `cd_sizes` (+`cd_sizes_recal`) and `hpd_sizes` as accepted-grid fractions, on 4,000 shared diag stars (seed 45 = SEED+3) |

Level-key conventions: lf2i model dict uses `f'{lvl:.2f}'` (`'0.68'`, `'0.95'`,
`'1.00'`); saved result dicts use the unambiguous 3-digit tag `f'{lvl:.3f}'`
fraction (`'683'`, `'955'`, `'997'`).

Every step supports `LOAD_*_FROM` checkpoint hooks for restarts, exactly like v5.
With `RESUME_FROM_OWN_CKPTS = True` (default), a resubmission auto-loads every
existing checkpoint of its own run and recomputes only STEP 7 (and anything
missing) — so re-running a completed job is a ~1–2.5 h STEP-7 refresh.

**Support masking (STEP 7 / notebooks).** Focal/mode argmaxes and set-size
normalization are restricted to the empirical label support (alpha-shape of
the population labels, α=1.9 — the same masking the paper figures apply to the
CD surface). The box-uniform grid extends far outside the support, where the
amortized calibration extrapolates and its argmax is meaningless; unmasked
focal points from pre-patch runs are kept in `_pe.pkl` as `pe_focal_raw` for
diagnostics only.

## Shared design guarantees

- Calibration / diagnostic / target stars are bit-identical across ALL runs
  (v5 split, `SEED=42`); the sel runs thin **only** `train_idx`.
- The 250k `box_uniform` evaluation grid is identical across runs (same seed).
- STEP 7 point-estimate/set-size stars are identical across runs (seed `SEED+3`),
  enabling paired star-by-star comparisons.
- `sel_rand` reproduces `sel_mh`'s keep-mask count via the shared `SEL_SEED`,
  isolating selection *shape* from training-set size.
- All coverage regressions (CD and HPD) use cat-gb with
  `{'iterations': 300, 'depth': 4}` + isotonic calibration for comparability.

## Notebooks (in `notebooks/`)

- `figures_v6_<variant>.ipynb` — per-run paper figures (kiel, HPD corner,
  CD corner, nested 1/2/3σ sets, coverage violins, target-star intervals,
  PE scatter/heatmaps, set sizes; sel runs add PE-error-vs-[M/H]).
- `figures_v5.ipynb` / `figures_v4.ipynb` — same template pointed at the two
  COMPLETED baseline runs (`andrae_split_v5_3PARAMS_0.68_weight` @ 68%,
  `andrae_split_v4_3PARAMS` @ 90%). Runnable tonight — no v6 job required.
  Each contains an inline STEP-7-lite cell (~20 min on a compute node, ~1,000
  diagnostic stars) that computes point estimates + set sizes and caches them
  to `<run>_pe_nb.pkl`; run these once so the comparison notebooks can include
  the baselines.
- `compare_v6_all.ipynb` — cross-variant tables and figures for the v6 suite
  (point estimation, coverage, set size; CD vs HPD; selection-effect story).
- `compare_all_versions.ipynb` — superset adding v4 + v5 (own nominal levels,
  version-trajectory table, baseline caveats: unpaired PE star sets; v4 uses
  its own NPE and an alpha-shape grid, so its set sizes are not directly
  comparable).

Calib-variant notebooks read HPD coverage from the mm3s run directory
(`HPD_RUN_DIR` in their settings cell) since HPD depends only on the shared NPE.
