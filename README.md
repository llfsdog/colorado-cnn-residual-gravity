# Colorado residual-gravity benchmark

Repository: [llfsdog/colorado-cnn-residual-gravity](https://github.com/llfsdog/colorado-cnn-residual-gravity).

Code accompanying **Benchmarking CNN-Based Residual Gravity Modeling Against Least-Squares
Collocation: Distance-Resolved Validation and Input Ablation in Colorado**, by Baoyu Zhang,
Meng Yang, Wanfeng Zhang, Weikai Li, Wei Feng, Yuan Yuan and Min Zhong.

This snapshot was assembled on 2026-12-23 against `JSTARS_clean.docx`
and the accompanying `Response_to_Reviewers_clean.docx`. Document fingerprints and source-file
provenance are recorded in [provenance/](provenance/). Publication status and DOI are not
asserted by this snapshot. [中文说明](README_zh.md).

The experiment compares a residual-gravity CNN with least-squares collocation (LSC),
inverse-distance-weighted kNN and a constant baseline. Labels use **classical TGF RTM**;
the DNN-RTM surrogate is used in the grid restore step. There are 59,303 source stations,
57,114 after iterative 3σ cleaning, and five prescribed seeds: 42, 123, 456, 789, 2024.

## Contents

| Directory | Purpose |
|---|---|
| `preprocessing/`, `landcover/` | MERIT/REF stack, CRUST1.0 interpolation, majority-resampled GlobeLand30 |
| `reduction/` | Station inputs, TGF driver, residual labels, height diagnostics |
| `common/`, `splits/` | Shared cleaning/splitting and 30 exact saved partitions |
| `cnn/` | Training, 11-configuration ablation, one-hot land cover, distance study, MC Dropout, heteroscedastic head, regularizer, permutation importance |
| `baselines/` | Covariance estimation, kNN/LSC, timing, cluster-bootstrap distance analysis |
| `dnn_rtm/`, `dnn_rtm_error/` | Surrogate training/prediction and reviewer-requested error analysis |
| `figures/` | Figure sources and 576,000-node gravity-field restoration |
| `height_sensitivity/` | Supplemental conditional datum audit; does not replace manuscript labels |
| `reference_results/` | Compact archived numerical summaries |
| `docs/`, `tools/`, `provenance/` | Instructions, paper/reviewer mapping, validation and origins |

## Start here

This is a **code distribution**. Station tables, large rasters, trained weights and third-party
MATLAB engines are external inputs, listed in [data/README.md](data/README.md) and
[data/input_manifest.json](data/input_manifest.json). No raw-data or model archive is bundled.

Use separate environments for the PyTorch CNN and analysis scripts. Interpreter versions are
comments in `requirements-cnn.txt` and `requirements-analysis.txt`; install their packages with
`python -m pip install -r <file>`. Legacy TensorFlow training is a separate dependency described
in [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

```bash
export CRG_DATA=/absolute/path/to/prepared_data
export CRG_RESULTS=/absolute/path/to/new_results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/validate_release.py --manifest
python tools/validate_release.py --data
```

Follow [docs/REPRODUCING.md](docs/REPRODUCING.md). `CRG_DATA` and `CRG_RESULTS` default
to `data/` and `results/` under this repository. Output locations must be separate from inputs.
Shell launchers use `PY` to select the Python interpreter.

## Reproduction conventions

- Random runs use `norm_stats=per_split`; blocked runs use training statistics.
- All five seeds occur in the archived paper comparisons. Blocked summaries
  retain all seeds; the historical random-ablation divergence filter is preserved in code
  (no archived random-ablation seed was excluded).
- GlobeLand30 is represented by eight unstandardized binary channels wherever it is used.
  A–C retain six input slots with zero, one or two active raster channels. D uses ten slots.
  E and F1–F6 use thirteen. F3 masks all eight classes together. The same encoding applies
  to the full model in distance, uncertainty, permutation and regularization analyses.
- Use a fresh output directory for this version. Public configuration names are stable.
  Historical run identifiers ending in `_onehot` map to the corresponding unsuffixed names.
- `random_paper` in archived summaries corresponds to the portable output name `random`.
- The station table's `height` is the stored approximate ellipsoidal height **H + ζ**;
  TGF uses supplied orthometric H. The named source datum is unspecified; these steps
  do not establish an EGM96 or NAVD88 conversion.
- CNN REF is a moving-average DEM; the physical RTM reference is **MERIT_2160**.
- CUDA/TensorFlow reruns need not be bitwise identical. [Validation](docs/VALIDATION.md)
  states what was actually checked during packaging.

See the [paper mapping](docs/PAPER_CODE_MAP.md), [reviewer mapping](docs/REVIEWER_CODE_MAP.md)
and [third-party notices](THIRD_PARTY_NOTICES.md). The existing author-code MIT license is
preserved in [LICENSE](LICENSE); external software and data retain their own terms.
