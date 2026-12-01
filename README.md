# A Catalog of Stellar Properties with Reliable Uncertainties from Gaia DR3 XP Spectra

## Install

```commandline
git clone git@github.com:lee-group-cmu/metals-xp.git
cd metals-xp
pip install -e ".[catalog,notebook]"
```

## Layout

```
src/metalsxp/  # shared implementation: splits, intervals (region -> interval), pi (bias-corrected normal PI), flags,
               # grids, coverage_map, consistency, scatter_wls_bootstrap (App. D), sky, style, paths
script/        # pipeline: data formatting, model fitting and calibration, catalog evaluation, aggregates, LaTeX tables
figures/       # paper figures: plot_catalog_glance.py, fig_*.ipynb notebooks, and the coverage maps they use
tables/        # exact data inputs in LaTeX, generated for the paper 
```

## Usage

Write your own `config.ini` (after `config.example.ini`) pointing to local copies of Gaia DR3 XP data.

Then, run in order:

1. `script/format_data.ipynb`: training set and held-out open-cluster set.
2. `script/1D_intervals.py`: trains the models, calibrates, and caches the validation-set intervals and coverage.
3. `script/process_partitions.py`: evaluates the full Gaia DR3 catalog (features, predictions, quality flags).
4. Aggregates of the catalog and validation set, in `script/`: `build_validation_flags.py`, `aggregate_catalog_glance.py`,
   `aggregate_full_catalog.py`, `aggregate_hex_histograms.py`, `aggregate_feature_missingness.py`,
   `open_cluster_consistency.py`, `compute_vertical_gradients.py`, `simulate_scatter_wls.py`.
5. Coverage maps, in `figures/`: `build_coverage_maps.py`, then `build_coverage_maps_flagged.py`.
6. Figures, in `figures/`: `plot_catalog_glance.py` and the `fig_*.ipynb` notebooks (written to `{1d_assets_dir}/figures/paper_ready/`).
7. Tables, in `script/`: `make_consistency_tables.py`, then `make_paper_tex.py`; both write to `tables/`.

