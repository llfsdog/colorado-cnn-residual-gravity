# CNN experiments

Training, ablation, distance-resolved evaluation, MC-Dropout uncertainty, heteroscedastic head,
terrain-gradient regularizer and permutation importance of the residual-gravity CNN.

Set `CRG_DATA` (inputs, see `data/README.md`) and `CRG_RESULTS` (outputs; CNN results go to
`$CRG_RESULTS/cnn/<split>/<config>/seed_<s>/Uniform_Weights/`). `PY` selects the interpreter.
A GPU is used when available.

| script | what it runs |
|---|---|
| `scripts/smoke_test.sh` | end-to-end check on CPU (300 points per split, 1 epoch) |
| `scripts/run_ablation.sh random` / `block` | 11 input configurations × 5 seeds on the random / blocked split |
| `scripts/run_distance.sh` | blocked splits without buffer (0.1°, 0.25°, 0.5°, 1.0° blocks), A_pos_only, B_dem, E_all, 5 seeds |
| `scripts/run_mc_dropout.sh random` / `block` | MC Dropout (T = 100) on validation and test of B_dem and E_all, temperature factor fitted on validation; on `random` also the 576,000-node grid for B_dem, seed 42 |
| `scripts/run_hetero_block.sh` | heteroscedastic head on the blocked split, with MC Dropout and calibration of total, epistemic and aleatoric sigma |
| `scripts/run_lambda_scan.sh` | terrain-gradient regularizer, λ = 0.1 … 10⁴, E_all, random split (after `run_ablation.sh random`) |
| `scripts/run_permutation.sh` | permutation importance of E_all on both splits |
| `scripts/run_tables.sh` | ablation table, per-tree summaries, λ scan and τ summaries |

The run scripts read the split indices from `splits/` (`--split-file`); without that option
`run_experiment.py` regenerates the same splits with `common/spatial_split.py`.

Configurations (`experiment_config.CONFIGS`): `A_pos_only` (position only), `B_dem` (DEM), `C_dem_ref`
(DEM + REF), `D_dem_ref_lc` (+ land cover), `E_all` (13 channels from six rasters including REF, DEM, land cover, crustal
thickness, sediment thickness, Moho depth) and the leave-one-out configurations `F_drop_*`.
A–C retain six slots. D uses ten. In E and F1–F6 the eight class indicators occupy slots 2–9 (zero-based). They remain binary. Disabled channels are set to zero after preprocessing.

Single run, e.g. the DEM-only CNN on the blocked split, seed 42:

```bash
python cnn/run_experiment.py --config B_dem --seeds 42 --split block --norm-stats train \
    --split-file splits/block/seed_{seed}.npz
```

Run `python cnn/verify_onehot.py` before training to check the class maps, masks and fixed partitions.
