# Archived numerical references

These compact outputs are copied from completed experiments, not newly trained results.
`provenance/files.json` maps each file to its source and identifies path-only sanitization.
The numerical columns are retained. New executions write to CRG_RESULTS, never this folder.

- `ablation/`: final Table III, all five archived seeds per cell.
- `onehot/`: response-only paired encoding comparison, 20 new runs plus ordinal controls.
- `baselines/`: covariance and LSC/kNN reference summaries.
- `distance/`: final five-seed, 20-blocked-split aggregation (out_v4_5seed).
- `uncertainty/`, `physics/`, `permutation/`: per-run reviewer evidence.
- `dnn_rtm_error/`: surrogate audit; historical `unsampled100k` means 99,494 valid points,
  and `all120k` means 119,494 combined points. Filenames are retained for provenance.
- `reduction/`: N−ζ estimate.
- `height_sensitivity/`: conditional 2,000-station audit; not main-model prediction error.

The `random_paper` archive label is named `random` by portable runners. Source station tables,
point-level prediction arrays, checkpoints and large grids are external, not included here.
