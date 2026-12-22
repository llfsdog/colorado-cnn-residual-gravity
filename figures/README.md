# Figures and regional grid restore

Sources for the final manuscript's 11 figures and 30″ restoration. Source names preserve
older figure numbers; the authoritative final mapping is `../docs/PAPER_CODE_MAP.md`.
Diagram sources are in `diagrams/`; final layout also includes manual edits.

All paths come from `inputs.py` (raw inputs under `$CRG_DATA`, products of the other scripts under
`$CRG_RESULTS`). Figures and their statistics (`*_stats.json`) are written to
`$CRG_RESULTS/figures` (override with `$CRG_FIGURES`).

## Figures

| Figure | Script | Reads | Produced by |
|---|---|---|---|
| 2 | `diagrams/fig2_cnn_architecture.py` | Optional output stem, default `Fig2` in the working directory | CNN architecture for E |
| 3, 4 | `fig3_fig4_inputs.py` | `terrain/Terrain.tiff`, `GlobeLand30/globeland30_mode3s.tif`, `Crust1.0/Colorado3s_*.nc`, `gravity/Colorado_gravity_data.dat`, `naturalearth/*.geojson` | raw data (`landcover/` script for the land-cover raster) |
| 5 | `fig5_framework.py` | the rasters above, `gravity/Colorado_gravity_data.dat`, `grid_restore/lsc_stations_alldata.npz`, `grid_restore/restored_grid.npz` | `grid_restore/03b_lsc_alldata.py`, `grid_restore/05_restore.py` |
| 8 | `fig6_accuracy_vs_distance.py` | `baselines/distance/binned_block_pooled.csv`, `binned_random.csv` (baselines fitted to the training points only); `baselines/summary_covariance_per_seed.csv` | `baselines/distance/02_combine.py` (default `--suffix`); `baselines/05_report.py` |
| 9 | `fig7_mc_dropout_uncertainty.py` | `cnn/{random,block}/<config>/seed_<s>/Uniform_Weights/mc_dropout/`: `mc_test.npz`, `mc_grid.npz`, `calibration_val_pred_sigma/tau_report.json` (B_dem and E_all, 5 seeds; `mc_grid.npz` for B_dem, random, seed 42); `baselines/lsc/main/pred_{random,block}_<seed>_covfit_0.9.npz` | `cnn/scripts/run_mc_dropout.sh`; `baselines/03_lsc_holdout.py` |
| 10, 11 | `fig8_fig9_maps.py` | `grid_restore/lsc_nodes_alldata.npz`, `grid_restore/restored_grid.npz`, CNN `mc_grid.npz` (random split, B_dem, seed 42), `sample.csv` | `grid_restore/03b_lsc_alldata.py`, `05_restore.py`; `cnn/` |
| 7, 6 | `figS1_figS2_covariance_splits.py` | `baselines/cov/cov_{random,block}_<seed>.{npz,json}`; `sample.csv` (splits rebuilt with `common/spatial_split.py`) | `baselines/01_covariance.py` |

Fig. 5 needs `netCDF4` and `tifffile` (raster loader) and runs its own layout checks before saving.
The submitted figures were afterwards placed on a common 180 × 150 mm canvas and received small
layout edits (label and legend positions, colorbar titles, font sizes); the data, colour scales and
plotted values are those produced by these scripts.

## Grid restore (`grid_restore/`)

Run in order; outputs go to `$CRG_RESULTS/grid_restore`.

| Step | Script | Output |
|---|---|---|
| 1 | `01_grid_nodes.py` | 600 × 960 nodes at exact 30″ (35–40° N, 110–102° W), MERIT heights `H` and the RTM reference `Href`; GrafLab input chunks for ζ |
| 2 | `02_rtm_to_grid.py` | DNN-RTM transferred to the nodes (`rtm_dnn_nodes.npz`) from its prediction grid (`$CRG_DATA/dnn_rtm/PredRTM_Gravity_anomaly.csv`) |
| 3 | `03_lsc_nodes.py` | LSC from the random-split training data, seed 42 (held-out check of the restore) |
| 3b | `03b_lsc_alldata.py` | final LSC residual grid from all 57,114 stations, with its covariance fit |
| – | `run_graflab.sh` + `run_graflab_chunk.m`, `STAGE=zeta` | EIGEN-6C4 height anomaly ζ at the nodes (GrafLab, d/o 2190) |
| 4 | `04_make_gsa_inputs.py` | ellipsoidal heights h = H + ζ and the GrafLab input chunks for gravity |
| – | `run_graflab.sh`, `STAGE=gsa` | EIGEN-6C4 gravity at (φ, λ, h), d/o 2159 |
| 5 | `05_restore.py` | δg = LSC residual + (g_GGM − γ) + DNN-RTM on the nodes (`restored_grid.npz`, ASCII grid), and the station checks (`restore_stats.json`) |

Steps 3 and 3b use `baselines/lsc_lib.py`, step 1 `reduction/merit_io.py`. GrafLab
(Bucha and Janák, 2013) and the EIGEN-6C4 coefficients (ICGEM) are not included; set
`GRAFLAB_DIR` and `GL_GGM` for `run_graflab.sh`. Step 5 also reads the GrafLab height anomaly at
the stations (`$CRG_DATA/ggm/Colorado_obsrvd_points_height_anomaly.txt`).
