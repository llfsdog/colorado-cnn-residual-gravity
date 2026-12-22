# Reviewer response → code

Target: accompanying `Response_to_Reviewers.docx`. Full review correspondence is not bundled.

| Comment | Response component | Code |
|---|---|---|
| 1.1 | Classical RTM label provenance; surrogate error, correlation, covariance, spectrum | `reduction/build_labels.py`, `run_tgf_rtm.m`; `dnn_rtm_error/01`–`06` |
| 1.2 | Buffered validation and distance study | `common/spatial_split.py`, `splits/`, `cnn/scripts/run_distance.sh`, `baselines/distance/` |
| 1.3 | LSC covariance/noise/neighborhood choices, train-only controls, timing | `baselines/run_all.sh`, `lsc_lib.py`, `00`–`05`, `distance/` |
| 1.4 | Auxiliary-data scope; categorical encoding control | `cnn/scripts/run_onehot.sh`, `verify_onehot.py`, `summarize_onehot.py` |
| 1.5 | H, GGM H+ζ, RTM reference; N−ζ estimate | `reduction/make_points.py`, `build_labels.py`, `n_minus_zeta.py`, `rtm_height_sensitivity.py`; supplemental `height_sensitivity/` |
| 1.6 | Validation calibration; reliability; heteroscedastic decomposition | `cnn/mc_dropout_uq.py`, `calibrate_mc_dropout.py`, `scripts/run_mc_dropout.sh`, `scripts/run_hetero_block.sh` |
| 1.7 | Terrain-gradient loss; eight λ values × five seeds | `cnn/phys_constraints.py`, `diagnose_phys_scale.py`, `scripts/run_lambda_scan.sh` |
| 1.8 | MERIT_2160 vs moving-average REF; residual covariance | `reduction/run_tgf_rtm.m`, `merit_io.py`, `preprocessing/build_terrain_stack.py`, `baselines/01_covariance.py` |
| 1.9 | Literature | Text/reference revision |
| 1.10 | Geographic bounds | `figures/inputs.py`, `grid_restore/01_grid_nodes.py`; text correction |
| 1.11 | Hardware/timing claim | CNN `metrics_row.csv`, `baselines/04_lsc_grid_timing.py`; textual hardware description |
| 1.12 | Ablation/permutation limitations; encoding sensitivity | `cnn/scripts/run_ablation.sh`, `run_permutation.sh`, `run_onehot.sh`, `cnn/permutation_importance.py` |
| 1.13 | Scope of conclusions | Same experiments above |
| 2.1 | Abstract clarity | Text revision |
| 2.2 | Loss, β and λ | `cnn/phys_constraints.py`, `run_experiment.py`, `scripts/run_lambda_scan.sh` |
| 2.3 | Data access | `data/README.md`, `data/input_manifest.json` |
| 2.4 | Equations | Word typesetting |
| 2.5 | Captions | `docs/PAPER_CODE_MAP.md`, `figures/`; final captions in manuscript |

## Encoding control

Two configurations × two schemes × five seeds = 20 runs. D-OH uses DEM+REF+8 binary classes
(10 channels); E-OH adds three CRUST1.0 fields (13). Classes: 10,20,30,40,50,60,80,90;
0 maps to all zeros. Binary channels are not z-scored. `summarize_onehot.py` checks pairing,
labels, normalization and metrics directly from predictions and retains all five seeds.
These response-only controls do not replace Table III or imply a one-hot distance experiment.

## Height audit boundaries

The supplied orthometric-height datum is not established as EGM96 or NAVD88 by source metadata.
Stored H+ζ is the approximate ellipsoidal input used by production GGM synthesis. The 0.18 mGal
estimate concerns N−ζ, not the entire unknown-datum budget. Separate 2,000-station EGM96/NAVD88
comparisons in `height_sensitivity/` are conditional audits. Their residual changes are not
CNN prediction errors; main labels and trained models were not replaced by these scenarios.
