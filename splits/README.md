# Split indices

`<split>/seed_<s>.npz` holds the train, validation and test indices used for all reported results
(CNN, LSC, kNN and training mean were evaluated on the same points). Keys: `idx_train`, `idx_val`,
`idx_test` (integer arrays, 0-based).

## Row order

The indices are row positions in the **cleaned** label table:

1. Read the label table `sample.csv` (59,303 terrestrial stations) in file order.
2. Apply the iterative 3-sigma rejection to the residual column `res_g`: compute
   z = (res_g − mean) / std (pandas `std`, ddof = 1) over the remaining rows, drop all rows with
   |z| > 3, and repeat until no row is dropped. 57,114 rows remain.
3. Keep the file order of the remaining rows and number them 0 … 57,113.

`common.spatial_split.load_clean_sample(path)` returns exactly this table.

## Splits

| folder | scheme | seeds | train / val / test |
|---|---|---|---|
| `random` | stratified random split (three equal-width classes of `res_g`), 72 / 8 / 20 % | 42, 123, 456, 789, 2024 | 41,121 / 4,570 / 11,423 |
| `block` | 0.75° blocks, 20 % of blocks test, 10 % of the rest validation, 0.3° buffer (training and validation points within 0.3° of a test point removed) | 42, 123, 456, 789, 2024 | varies by seed |
| `dist_b0.1`, `dist_b0.25`, `dist_b0.5`, `dist_b1.0` | blocks of 0.1°, 0.25°, 0.5°, 1.0°, no buffer (distance-resolved evaluation) | 42, 123, 456, 789, 2024 | varies by seed |

All files are reproduced exactly by `common.spatial_split.make_split` on the cleaned table
(`scheme='random'`; `scheme='block'` with `block_deg=0.75, buffer_deg=0.3`, or with the block size
of the folder name and `buffer_deg=0`). `cnn/run_experiment.py --split-file splits/<split>/seed_{seed}.npz`
reads them directly.
