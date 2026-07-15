# ACTION PLAN — v6 Experiment Suite (3-Parameter Andrae Pipeline)

**Prepared:** 2026-07-14 (evening) · **Deadline:** research meeting 2026-07-15
**Scope:** 3-parameter model only (`LOGG`, `TEFF`, `M_H`), Andrae parquet training set.
**Execution target:** `wright` cluster, `statds` partition, repo at `/home/export/jdingram/main/metals-xp`, conda env `parametric-cd`.

---

## 0. Meeting action items → experiments (traceability)

| # | Action item | Addressed by |
|---|---|---|
| A1 | CD point estimates as good or better than posterior point estimates | New **STEP 7 (point estimates)** in all p-value pipeline variants; fig5/fig6 + comparison tables (RMSE / MAE / bias, CD-lower fraction) |
| A2 | Show CD advantage arises under selection effects (e.g., low-metal stars) | New runs `sel_mh` (metallicity-dependent training selection) vs `sel_rand` (size-matched random control) vs `v5` baseline; PE-error-vs-[M/H] figure |
| A3 | Confidence sets have ≈ correct coverage *everywhere*; show where HPD fails | Multi-level CD + HPD conditional-coverage diagnostics (cat-gb), coverage violins per parameter bin, all variants |
| A4 | Explicitly define "confidence set" | Definitions section (below, §1) reproduced as a markdown cell at the top of the comparison notebook |
| A5 | Different weight functions (multimodal, uniform) | `calib_unif` (uniform weight), `calib_mm3s` (multimodal weight: Gaussian mixture at 1/2/3σ miscoverage levels) |
| A6 | Nonparametric regression calibration (NN, gradient boosting) | `calib_gb` (CatBoost multi-quantile critical values), `calib_nn` (NN quantile regression critical values) |
| A7 | Verify by plotting 1, 2, 3σ level sets | All v6 variants run at `LEVELS = [0.683, 0.955, 0.997]`; nested-level corner figure |
| A8 | Post-calibration step | `recalibrate_p_values=True` pass (holdout-quantile adjustment of the p-value cutoff, already in lf2i dev) in `calib_mm3s` and `calib_unif`; before/after coverage comparison |

---

## 1. Definitions (to be stated explicitly — action item A4)

- **Confidence set.** For observed data `x` and parameter of interest `θ`, a set-valued
  function `C(x)` such that `P_{X|θ}( θ ∈ C(X) ) ≥ 1 − α` **for every** `θ` in the parameter
  space (frequentist, conditional-on-θ validity — not on average over a prior). We construct
  `C(x)` by **Neyman inversion** of the level-α test of `H0: θ = θ0` based on the test
  statistic `λ(x; θ0) = log p̂(θ0 | x)` (the NPE posterior density used as a test statistic):
  `C(x) = { θ0 : p̂-value(θ0; x) ≥ α }`, where the p-value is the calibrated conditional CDF of
  `λ` under `θ0` (amortized over θ via the `ParametricCDFEstimator` sigmoid-CDF model, or via
  quantile-regressed critical values). This is the LF2I construction (Dalmasso et al. 2021;
  Masserano et al. 2023, "Simulator-based inference with WALDO"/LF2I line of work). The
  amortized p-value function `p̂(θ; x)` is a **confidence distribution (CD)** over θ — hence
  "CD sets"; a single fit yields sets at *every* level α simultaneously.
- **HPD (credible) set.** `H(x) = { θ : p̂(θ|x) ≥ t_γ }` with `t_γ` the level-γ
  highest-posterior-density threshold. Valid only on average over the prior/training
  distribution; no per-θ coverage guarantee — precisely what breaks under selection effects
  and model misspecification.
- **Point estimates.** CD point estimate = **focal point** `θ̂_CD = argmax_θ p̂(θ; x)` (grid
  argmax, `return_point_estimate=True`). Posterior point estimates: **mode**
  `argmax_θ log p̂(θ|x)` on the same grid, plus **mean/median** from 2,000 posterior draws.
- **Set size.** Fraction of the fixed evaluation grid accepted (`len(set)/N_grid`), the
  existing convention; comparable across methods because CD and HPD sets use the same grid.
- **Coverage "everywhere".** Conditional coverage `P(θ ∈ C(X) | θ)` estimated from 0/1
  inclusion indicators with the CatBoost probabilistic classifier
  (`estimate_coverage_proba`, `cat-gb` + isotonic calibration), visualized across parameter
  bins — not just the marginal average.

---

## 2. Experiment suite (all runs `SPLIT_SETTING='split'`, `SEED=42`, 3 params)

Baseline anchor: existing completed run **`andrae_split_v5_3PARAMS_0.68_weight`**
(`data/runs/andrae_split_v5_3PARAMS_0.68_weight/`), MAF NPE trained on 302,512 stars,
Gaussian-weight pinball calibration centered at α=0.32, all checkpoints on wright.
Its NPE and calibration test statistics (`ts_calib`, 116,351 stars) are **reused** by every
`calib_*` variant below — the 8.3 h test-statistic evaluation is paid once and inherited.

### Group C — calibration variants (reuse v5 NPE + ts_calib; NEW calibration only)

| Run name | Calibration | Addresses | Est. wall time |
|---|---|---|---|
| `andrae_v6_3p_calib_unif` | p-values; pinball loss, `weight_fn='uniform'` (all α equally) + post-calibration pass | A3, A5, A7, A8, A1 | ~5–6 h |
| `andrae_v6_3p_calib_mm3s` | p-values; pinball loss, **multimodal weight** = callable `w(α) = Σ_k N(α; α_k, 0.01)`, `α_k ∈ {0.317, 0.046, 0.003}` + post-calibration pass. **Flagship run**; also owns the 3-level HPD coverage reference (STEP 6b) | A3, A5, A7, A8, A1 | ~7–8 h |
| `andrae_v6_3p_calib_gb` | critical values; CatBoost `MultiQuantile` at `1−γ` for the 3 levels (explicit hyperparameters, no CV search, for predictable runtime) | A3, A6, A7 | ~2.5 h |
| `andrae_v6_3p_calib_nn` | critical values; lf2i `FeedForwardNN` quantile regressor, 3 quantiles jointly | A3, A6, A7 | ~2.5–3 h |

Notes:
- The Gaussian-weight 1σ setting is **v5 itself** — not re-run; it enters every comparison as the reference calibration and is expected to degrade at 2/3σ (that contrast is the point of A5/A7).
- Critical-values variants have no focal-point estimate (p-values only feature in lf2i) — they contribute to coverage/set-size comparisons, not the PE comparison.
- Post-calibration (A8): calibration fit holds out the **last 1,000 calibration stars**; `inference/diagnostics` re-run with `recalibrate_p_values=True`, which replaces the nominal cutoff α with the holdout-quantile-adjusted cutoff. Both raw and post-calibrated diagnostics are saved (`_diag_L*.pkl` vs `_diag_recal_L*.pkl`).

### Group S — selection-effect runs (NEW NPE; calibration/diag/target stars **identical** to v5)

| Run name | Training-set selection | Addresses | Est. wall time |
|---|---|---|---|
| `andrae_v6_3p_sel_mh` | Metallicity-dependent thinning: keep star with prob `π(M_H) = 1/(1+exp(−(M_H−m0)/s))`, `m0=−0.5`, `s=0.15` → low-[M/H] stars almost entirely removed from *training only* | A1, A2, A3 | ~13–14 h |
| `andrae_v6_3p_sel_rand` | Random thinning to the **same expected training size** as `sel_mh` (size-matched control isolating selection *shape* from sample-size effects) | A2 (control) | ~13–14 h |

Notes:
- Selection applies **after** the v5 split, to `train_idx` only. Calibration, diagnostic, and the 21 target stars (index 0 = Sun-like `4660210013529490176`) are bit-identical to v5 → CD/HPD point-estimate errors are compared star-by-star across runs.
- The empirical KDE prior is refit on the *selected* training labels (that is the realistic selection-effect scenario: prior and posterior both inherit the bias; calibration corrects the sets).
- Expected story (A1/A2): under `sel_mh` the posterior (and its mode/mean) is biased toward metal-rich values for low-[M/H] stars, and HPD undercovers there; the calibrated CD sets restore coverage and the focal point degrades less. `v5` and `sel_rand` show no such gap.
- This is the same "train on a selected subpopulation, calibrate/evaluate on the full population" logic as the existing pristine/good `selection_bias_weighted_v21` design, restated on the Andrae parquet with an explicit, interpretable selection function in the parameter of interest (the advisor's "e.g. low metal stars").

### What is *not* run
- No 4-parameter runs, no `no_split` runs, no APOGEE-h5 (`v21`) re-runs. If the existing `selection_bias_weighted_v21_3PARAMS` / `no_selection_bias_weighted_v21_3PARAMS` checkpoints are still on wright, the comparison notebook includes an **optional** section that loads them as corroborating evidence (skipped gracefully if absent).

---

## 3. Pipeline script design (format preserved)

One self-contained script per version, same skeleton as `run_pipeline_andrae_3params.py`
(SETTINGS block → logging → checkpoint helpers → STEP 1 data → STEP 2 split → STEP 3 NPE →
STEP 4 calibration → STEP 5 inference → STEP 6/6b diagnostics), with these **in-format
extensions** (each is a settings constant + a checkpointed step):

1. `CONFIDENCE_LEVELS = [0.683, 0.955, 0.997]` replaces the scalar level. p-value models are
   level-amortized (one fit serves all levels; the fitted estimator is aliased into
   `lf2i_model.calibration_model[f'{lvl:.3f}']` per level — the established notebook
   pattern). Critical-values variants fit one multi-quantile model.
2. `LOAD_NPE_FROM` / **new** `LOAD_TS_CALIB_FROM`: `calib_*` variants point both at the v5
   checkpoints — NPE and `ts_calib`/`theta_calib`/`x_calib` are loaded from
   `andrae_split_v5_3PARAMS_0.68_weight_{npe,calib}.pkl`; only the calibration model is refit.
   (Loading θ/x from the checkpoint, not re-deriving, guarantees exact data identity.)
3. `CALIBRATION_METHOD = 'p-values' | 'critical-values'` with `WEIGHT_FUNCTION` accepting
   `'gaussian' | 'uniform' | 'multimodal'` (multimodal implemented as the documented callable
   passed to `weight_fn` — supported by the installed `ParametricCDFEstimator`).
4. **STEP 5** (inference on the 21 target stars) loops over the 3 levels → per-level
   confidence regions and HPD regions on the same 250k `box_uniform` grid; focal points saved.
5. **STEP 6** (CD conditional coverage, 40k diag stars, `cat-gb`) evaluates the paired
   test statistics ONCE, then computes per-level indicators (nominal + post-calibrated
   cutoffs) and coverage fits → a single `_diag_multi.pkl` keyed `'683'/'955'/'997'`
   (+ `'..._recal'`).
6. **STEP 6b** (HPD coverage) computes inclusion indicators at **all three levels in one
   pass** (same 2,000 posterior draws/star, three top-k thresholds) → `_hpd_cov_multi.pkl`.
   Runs once per NPE: in `calib_mm3s` (for the v5 NPE; other `calib_*` runs point
   `LOAD_HPD_COV_FROM` at it — HPD is calibration-independent) and in each `sel_*` run.
7. **NEW STEP 7 — point estimates & set sizes** (`_pe.pkl`): on `N_PE_EVAL = 4,000` diagnostic
   stars (fixed seed ⇒ same stars in every run): one batched `log_prob` grid evaluation per
   star reused for (a) CD focal point (argmax calibrated p-value), (b) posterior mode (grid
   argmax), plus posterior mean/median from 2,000 draws; per-level CD and HPD set sizes
   (accepted-grid fraction) on a 2,000-star subset. Saves truths, estimates, sizes, and
   `source_id`s. (This reconstructs the missing `fig5`/`fig6` inputs — `err_cd`, `err_hpd`,
   `abserr_*` — that `andrae_figures_3params.ipynb` consumes but never computes.)

### SLURM
One `submit_v6_<variant>.sh` per script, cloned from `submit_pipeline_andrae_3params.sh`
(`statds`, `gpu:0`, 64 CPUs × 4G, 48 h cap, mail to jdingram): distinct `--job-name`
(`v6-unif`, `v6-mm3s`, `v6-gb`, `v6-nn`, `v6-selmh`, `v6-selrand`), `cd /home/export/jdingram/main/metals-xp`,
`srun $PYTHON scripts/<script>.py`. All six are submitted independently and run concurrently;
no inter-job dependencies (the HPD-reference sharing is resolved at *notebook* load time, not
between jobs).

---

## 4. Files created (naming schema)

```
scripts/
  run_pipeline_andrae_3params_v6_calib_unif.py      # Group C
  run_pipeline_andrae_3params_v6_calib_mm3s.py
  run_pipeline_andrae_3params_v6_calib_gb.py
  run_pipeline_andrae_3params_v6_calib_nn.py
  run_pipeline_andrae_3params_v6_sel_mh.py          # Group S
  run_pipeline_andrae_3params_v6_sel_rand.py
  submit_v6_calib_unif.sh ... submit_v6_sel_rand.sh # one per script
  README_v6.md                                      # run matrix, submit order, expected outputs
  (run_pipeline_andrae_3params_multimodal_weight.py — empty placeholder, superseded by
   v6_calib_mm3s; will be removed)

data/runs/<RUN_NAME>/                                # wright only (gitignored)
  <RUN_NAME>_npe.pkl, _calib.pkl, _inference.pkl     # existing tags, unchanged semantics
  <RUN_NAME>_diag_multi.pkl                          # CD coverage, keyed '683'/'955'/'997'
                                                     #   (+ '..._recal' where enabled)
  <RUN_NAME>_hpd_cov_multi.pkl                       # 3-level HPD indicators + cat-gb coverage
  <RUN_NAME>_pe.pkl                                  # STEP 7 point estimates + set sizes
  <RUN_NAME>.log

notebooks/
  figures_v6_calib_unif.ipynb   figures_v6_calib_mm3s.ipynb
  figures_v6_calib_gb.ipynb     figures_v6_calib_nn.ipynb
  figures_v6_sel_mh.ipynb       figures_v6_sel_rand.ipynb
  figures_v5.ipynb              # same template, v5 baseline (complete; inline STEP-7-lite)
  figures_v4.ipynb              # same template, v4 run the paper figures were based on
  compare_v6_all.ipynb          # cross-variant comparison (v6 suite)
  compare_all_versions.ipynb    # superset comparison incl. v4 + v5 baselines

results/figures/v6/<variant>/   # fig outputs (wright, gitignored), one dir per version
```

All run names, checkpoint tags, and figure directories are derivable from
`andrae_v6_3p_<group>_<variant>`; every notebook's first cell is a single settings block
(`RUN_NAME`, `RUN_DIR = '../data/runs/...'`, level list) so version notebooks differ *only*
in that cell.

---

## 5. Figure inventory (per-version notebooks)

Template = latest-iteration cells of `andrae_figures_3params.ipynb` (final styling: CD =
green, HPD = blue, truth = red star `*`; gray training-KDE backdrops; plasma density/p-value
heatmaps with gray-framed zoom insets; flipped log g / Teff axes; sans-serif, 250 dpi PDF).
Each `figures_v6_*.ipynb` produces:

1. **fig0 — Kiel diagram** with Sun-like target star (unchanged template).
2. **fig1 — HPD corner** (KDE diagonals w/ shaded HPD mass, plasma 2D density + credible
   contour upper triangle, alpha-shape HPD region lower triangle, zoom insets).
3. **fig2 — CD corner** (OAT p-value diagonals, plasma p-value surface + black α-contour upper
   triangle, support-masked green filled α-level set lower triangle, zoom insets).
4. **fig2b — NEW: nested 1/2/3σ level sets** for both CD and HPD (existing
   `_plot_nested_regions` / `LEVEL_LS`/`LEVEL_LW`/`LEVEL_FILLA` helpers extended to 3 levels;
   solid/dashed/dotted boundaries, decreasing fill alpha). *Verifies A7.*
5. **fig3 — coverage split-violins** (CD green vs HPD blue per parameter bin, custom bin
   edges, nominal line, count bars) — now a row per σ level. *A3.*
6. **fig4 — example held-out star intervals** (2 stars × 3 params, CD/HPD interval bars +
   point-estimate ticks + truth), extended with nested 1/2/3σ interval whiskers.
7. **fig5 — PE error scatter** |err| HPD vs |err| CD per param + "CD lower: X%" annotation;
   **fig6 — PE error heatmaps** (mean normalized |error| binned per parameter pair, CD row vs
   HPD row) — both now fed by the STEP 7 `_pe.pkl`. *A1.*
8. **fig7 — NEW: set-size comparison** — per-level distributions (ECDF/box) of CD vs HPD
   accepted-grid fractions.
9. *(sel notebooks only)* **fig8 — NEW: PE error and coverage vs [M/H]** — binned |error| for
   CD focal vs posterior mode/mean, and per-bin CD/HPD coverage, highlighting the low-[M/H]
   selection region. *The A2 money plot.*

## 6. Comparison notebook (`compare_v6_all.ipynb`)

Loads every v6 run + v5 baseline (+ optional v21 pair if present). Sections:
1. **Definitions** (§1 verbatim) and run matrix table.
2. **Point estimation** (A1/A2): per-run, per-parameter RMSE / MAE / mean bias tables for
   CD focal vs posterior mode/mean on the shared 4,000 diagnostic stars; CD-lower fraction;
   paired star-by-star deltas across `v5` ↔ `sel_rand` ↔ `sel_mh`; error-vs-[M/H] overlay.
3. **Coverage** (A3/A5/A6/A8): per-level global coverage table (CD by variant, HPD);
   conditional-coverage violin grid across variants; % of diagnostic stars whose estimated
   conditional coverage lies within ±2σ (and ±0.05) of nominal — "coverage everywhere"
   scalar; post-calibration before/after.
4. **Set sizes**: per-level median/IQR accepted-fraction by variant; CD-vs-HPD size ratio at
   matched (valid) coverage — constraining power comparison.
5. **Weight-function & regression-method study** (A5/A6/A7): 1/2/3σ coverage of
   gaussian-1σ (v5) vs uniform vs multimodal vs cat-gb vs NN-QR, as table + slope plot.
6. **Takeaways** markdown summarizing each action item's answer for the meeting.

---

## 7. Execution runbook (~18 h window)

**Tonight (as soon as pushed/pulled — everything submits immediately, runs in parallel):**
```bash
cd /home/export/jdingram/main/metals-xp && git pull
for v in sel_mh sel_rand calib_mm3s calib_unif calib_gb calib_nn; do
    sbatch scripts/submit_v6_${v}.sh; done
squeue -u jdingram
```
Submit `sel_*` first — they are the long poles (short jobs backfill around them).

**Early-morning check (~5 min):** `squeue -u jdingram`; `tail data/runs/andrae_v6_3p_*/*.log`.
Expected done: `calib_gb`, `calib_nn` (~2.5 h), `calib_unif` (~6 h), `calib_mm3s` (~8 h).
If a calib job died, fix/resubmit — still finishes before the meeting. Optionally run the four
`figures_v6_calib_*.ipynb` + baseline notebook now.

**Hour before meeting:** `sel_*` complete (~13–14 h after submission). Run
`figures_v6_sel_*.ipynb` and `compare_v6_all.ipynb` top-to-bottom (all load checkpoints;
minutes, not hours). Export `results/figures/v6/`.

**Contingencies:**
- `sel_*` not finished: every step is checkpointed — the comparison notebook loads whatever
  tags exist (NPE/calib/inference done ⇒ corner plots and target-star PE available even
  without full diagnostics); optional v21 section provides the selection-effect narrative as
  backup.
- Post-calibration pass slow: it is the last step of `calib_unif`/`calib_mm3s`; raw-calibration
  results are already saved before it starts.

## 8. Risks & guardrails

- **Do NOT `git pull`/reinstall lf2i on wright before the meeting.** Current lf2i dev HEAD
  (2026-06-05 refactor, PR #52) moved `ParametricCDFEstimator` out of
  `lf2i.calibration.parametric_cd` and has a live `NameError` for `loss='pinball'`
  (`WeightedPinballLoss` renamed `QuantileWeightedCRPSLoss` but the reference not updated).
  The env that ran v5 on 2026-06-26 predates the refactor and supports everything this plan
  uses (`pinball` loss; `uniform`/`gaussian`/callable `weight_fn`; `Sequence` confidence
  levels; `recalibrate_p_values`; `return_point_estimate`; cat-gb/nn critical values). All v6
  scripts use exactly the v5 import surface; a guarded compatibility import is included so
  they also survive a future env upgrade.
- Point-estimate resolution is bounded by the 250k box-uniform grid (~63 pts/dim equivalent);
  identical grids across runs/methods make comparisons fair (documented in notebook).
- `sel_mh` trains on fewer stars than v5 by construction; `sel_rand` is the size-matched
  control that isolates the selection *shape* effect (A2).
- Post-calibration holdout (1,000 stars) is excluded from the calibration fit to keep the
  quantile adjustment honest.
- Multi-level aliasing of one amortized p-value model across `calibration_model` keys follows
  the existing `andrae_figures_3params.ipynb` pattern (p-values are level-independent).
