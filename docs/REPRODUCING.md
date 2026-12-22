# Reproduction order

Run commands from the repository root with the appropriate environment. All examples assume
`CRG_DATA` is prepared and `CRG_RESULTS` is a new directory, as explained in the main README.

## 1. Inputs and reduction

The archived final `sample.csv` and prepared rasters can be used directly. Their identity is in
`data/input_manifest.json`. To reconstruct inputs, these author entries are included:

```bash
python preprocessing/build_terrain_stack.py --tiles /path/to/MERIT_TIFF_tiles --output /path/to/Terrain.tiff
python preprocessing/crust1.py --input /path/to/CRUST_global_nc --output /path/to/Crust1.0 --resolution 3
python landcover/resample_mode.py --help
python reduction/make_points.py
```

The terrain helper extracts the original notebook's mosaic/REF calculations; the exploratory
notebook, embedded images and obsolete cells are omitted. CRUST interpolation retains the
original xarray linear method. Land-cover resampling requires the provider-tile mosaic first.

`reduction/run_tgf_rtm.m` preserves production TGF settings: ikind=2, itype=104,
ρ=2.67 g/cm³, radii 0/0.03/0.15/0.8°, MERIT_2017R1 and MERIT_2160. For a production run:

```bash
export CRG_RTM_RESULTS="$CRG_RESULTS/reduction"
export RTM_POINTS="$CRG_RTM_RESULTS/points/stations_H.txt"
export RTM_REGION_POINTS="$RTM_POINTS"
export RTM_DRIVER="$PWD/reduction/run_tgf_rtm.m"
# Set TGF_DIR and SIS_DIR to the separately obtained engines/database.
matlab -batch "run(getenv('RTM_DRIVER'))"
```

TC_GUI derives report names from the first dot in its output path; use an output directory
without dots. For subsets keep `RTM_REGION_POINTS` equal to the full-station file, so the
terrain window remains identical. The default output tag is `orthoH`.

GrafLab station synthesis uses the same parameterized driver as
`figures/grid_restore/run_graflab_chunk.m`: `GL_IN`, `GL_OUT`, `GL_FUN` (22 for ζ, 17 for
Gravity_sa), `GL_NMAX` (2190 or 2159), `GL_GGM`, and GrafLab on the MATLAB path. Retain
archived station coordinate/height rounding for exact comparison. The archived ζ is evaluated
from the supplied station-height inputs; the stored H+ζ file feeds the gravity synthesis.

Rebuild labels after staging these GGM products and the classical RTM:

```bash
python reduction/build_labels.py --rtm "$CRG_DATA/rtm/W110N35_dg.dat" --rtm-height ortho --height-out ell --rtm-column-from "$CRG_DATA/sample.csv" --out "$CRG_RESULTS/rebuilt_sample.csv"
python tools/validate_release.py --data
```

`--rtm-column-from` copies the unused legacy terrain column. Without it that column is NaN;
this does not change uniform-weight labels, but CSV bytes/hashes will differ. Do not overwrite
input data in place. New physical synthesis can differ at rounding precision; verify labels,
cleaning and split membership before comparing models.

## 2. Main CNN and reviewer controls

```bash
bash cnn/scripts/run_ablation.sh random
bash cnn/scripts/run_ablation.sh block
bash cnn/scripts/run_distance.sh
bash cnn/scripts/run_onehot.sh
bash cnn/scripts/run_mc_dropout.sh random
bash cnn/scripts/run_mc_dropout.sh block
bash cnn/scripts/run_hetero_block.sh
bash cnn/scripts/run_lambda_scan.sh random
bash cnn/scripts/run_permutation.sh
bash cnn/scripts/run_tables.sh
```

Ablation: 11×5 per scheme. Distance: 4×3×5 unbuffered blocked runs. Encoding control:
2×2×5 additional runs. `run_onehot.sh` summarizes against the completed ordinal baselines.
`python cnn/verify_onehot.py` checks real rasters, selected windows and saved baseline splits.
The original regularizer scan has λ=0.1,1,3,10,30,100,1000,10000, with β from the same seed's
unconstrained E_all model. Do not replace this with historical `G_phys_*` fixed-β presets.

For a small CPU chain check (not a paper result), `bash cnn/scripts/smoke_test.sh` runs one
epoch on subsets. All archived ablation cells contain five seeds. Blocked/one-hot summaries retain negative R²;
the historical random-ablation divergence filter is retained (no archived exclusions). Some legacy
`results_master.csv` columns also report filtered means, which are not the all-seed paper table.

## 3. Baselines and distance tables

```bash
N_JOBS=24 bash baselines/run_all.sh
```

This runs covariance/error-degree-variance estimation, kNN, LSC covariance/noise/neighborhood
controls, timing and distance aggregation. It reads completed CNN predictions for the distance
comparison. Default Table-II conditioning is train+validation; distance analysis defaults to
train only. Optional `_trval` files are the separate sensitivity, not a replacement main table.
The final distance aggregation pools 20 blocked splits, with 2,000 cluster bootstraps.

## 4. DNN-RTM and error audit

`dnn_rtm/train_surrogate.py` is the original 100,000-sample training entry (80/20 split), with
portable paths. It writes under `CRG_RESULTS/dnn_rtm`. It does not fix every TensorFlow RNG;
retraining is not a bitwise reproduction of archived weights. Use the archived weights for the
reported surrogate audit. `predict_grid.py` requires five physical input features; it does not
create synthetic terrain or silently replace DNN_pro with the plain DNN.

```bash
python dnn_rtm_error/01_build_error_table.py
python dnn_rtm_error/02_error_statistics.py
python dnn_rtm_error/03_spatial_covariance.py
python dnn_rtm_error/04_spectrum.py
python dnn_rtm_error/05_figures.py
python dnn_rtm_error/06_station_expectation.py
```

Step 01 reproduces 20,000 saved test points and 99,494 never-sampled points and validates the
NumPy inference against saved predictions (historical max difference <0.05 mGal). Step 06 is
an earlier diagnostic using `sample_legacy_ellRTM.csv`, not a final-model accuracy measurement.
The grid prediction entry writes `CRG_RESULTS/dnn_rtm/PredRTM_Gravity_anomaly.csv`; stage a
verified prediction file at the input location used by `figures/inputs.py` before restoration.

## 5. Grid restoration and figures

Run `figures/grid_restore/01_grid_nodes.py`, `02_rtm_to_grid.py`, `03_lsc_nodes.py`, and
`03b_lsc_alldata.py`. Run `STAGE=zeta bash figures/grid_restore/run_graflab.sh`, then
`04_make_gsa_inputs.py`, then `STAGE=gsa bash figures/grid_restore/run_graflab.sh`, then
`05_restore.py`. External GrafLab and coefficient paths must be configured.
Final maps use the all-data LSC residual. Run the drawing scripts listed in
`docs/PAPER_CODE_MAP.md`; original source names do not match all final figure numbers.
The submitted figures include manual layout adjustments, so pixel-identical Word artwork is
not guaranteed by these numerical drawing sources.

## 6. Optional height-datum audit

This does not replace the main sample or retrain the CNN. Prepare the two geoid grids using
`data/height_grid_sources.json`, the reduction audit inputs and the production terrain cache.
Set `CRG_HEIGHT_RESULTS`, `RTM_CACHE_DIR`, `TGF_DIR`, `GRAFLAB_DIR`, `GL_GGM` and run
`bash height_sensitivity/run_native.sh` for eight sequential native chunks. `prepare.py`
fixes the 2,000 station rows and explicitly defines the conditional frame/epoch convention.

The separately included cached-engine experiment (`build_cached_tgf.py`, `run_cached_rtm.m`)
was used to accelerate the RTM audit. It derives a local modified TC_GUI from an external copy
and **requires native/cached numerical equivalence checks before the full cached run**.
External TGF terms apply to that generated code. `analyze.py` accepts native chunk outputs
or the validated cached RTM output; do not run both complete RTM pathways unnecessarily.
The source remains unidentified as a named vertical datum regardless of scenario outcomes.
