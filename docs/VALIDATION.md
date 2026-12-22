# Packaging validation — 2026-12-23

The one-hot release rechecks the masks, ablation, distance tables and split indices. Unchanged label, surrogate and height checks are retained from the preceding release. Checks used the author's existing input files and
archived predictions. New outputs were isolated outside the source experiment trees.
This is not a new GPU training campaign or a full MATLAB resynthesis.

| Check | Result |
|---|---|
| Python and shell source | Parsed all Python files; `bash -n` on all launchers; counts in `provenance/validation_package.json` |
| Final label reconstruction | 59,303 rows; latitude, longitude, H+ζ, observed gravity, GGM and RTM columns match; residual maximum difference 7.11×10⁻¹⁵ mGal |
| Cleaning and partitions | 57,114 retained rows; all 30 saved train/validation/test partitions regenerate array-identically and are disjoint within each split |
| Table III | Re-aggregated 110 archived CNN runs; both final per-seed and 22-row summary tables match |
| Regularization | Checked 40 random runs against the matching full model by seed. At λ = 1 m² all five RMSE values decrease. |
| One-hot real rasters | Eight class grids reconstruct the class-code raster exactly; 10/13-channel selected windows preserve binary values and continuous normalization; CPU forward outputs finite |
| Distance study | All 75 CNN predictions found for 20 blocked and 5 random splits; repeated 2,000 cluster bootstraps; final five-seed distance tables match |
| Surrogate error audit | Reproduced 20,000 test rows and 99,494 never-sampled rows; error-table numerical columns match archives; RMSE 0.897484 and 0.939541 mGal |
| Legacy station expectation | Recomputed roughness-weighted surrogate diagnostic matches archived JSON; this uses the earlier 57,187-station table |
| Height scenarios | Re-aggregated archived 2,000 paired numerical computations; summary, correlation and fixed-split diagnostic tables match |
| Core implementation | `CNN_tanh.py`, `Train_Model.py`, `phys_constraints.py`, `ChannelProcessor.py` byte-identical to current production source |
| Distribution inventory | No symlinks, files over 50 MiB, private server absolute paths or matched credential patterns; local documentation links checked |

Full records are in `provenance/validation_*.json`. Input fingerprints are in
`data/input_manifest.json`; source and release fingerprints in `provenance/files.json`.

The NumPy DNN forward check against saved TensorFlow predictions passed the original
0.05 mGal tolerance (observed max about 0.0339, mean about 0.00237 mGal). Its unused
`rough_papercode` column from the historical mirrored-raster diagnostic is omitted;
all 11 relevant error-table columns were compared. Historical output labels `unsampled100k`
and `all120k` are retained but represent 99,494 and 119,494 valid observations.

CPU CNN checks used Python 3.8.20 / PyTorch 1.13.1+cpu / NumPy 1.24.4 / pandas 2.0.3.
Distance/height aggregation used the author's GIS environment (Python 3.10.19, NumPy 2.2.6,
pandas 2.3.3, SciPy 1.15.3). Surrogate NumPy inference used Python 3.11.0 / NumPy 1.24.3 /
h5py 3.9.0. These checks do not certify identical GPU results across CUDA/PyTorch versions.

Not repeated here: full CNN/LSC training and timing, TensorFlow surrogate training, MATLAB
GrafLab/TGF integration, full terrain-stack regeneration, or rendering every final Word figure.
External datasets, trained weights and numerical engines must be staged before those tasks.
Final manuscript artwork includes manual layout adjustments. A successful package check is
therefore not a claim of end-to-end, raw-data-free or pixel-identical reproduction.

Experiment review: this work changes packaging and paths, not the scientific experiment.
Fixed splits, label identity and saved-prediction summaries agree, so no scientific experiment
needs to be rerun solely because of this relocation. Additional training would be warranted
only after an identified data/implementation mismatch or a new scientific question.
