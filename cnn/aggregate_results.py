#!/usr/bin/env python
"""Aggregate per-run metrics_row.csv files under --out into paper-ready tables.

JSTARS revision copy of Project7/experiments_ivb/aggregate_results.py. Writes
<out>/results_per_seed.csv and <out>/results_master.csv (same divergence rules as the
paper, plus all-seed columns). Permutation-importance summary is not part of this copy.
"""

import argparse
import os
import sys

sys.dont_write_bytecode = True
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

from experiment_config import DEFAULT_OUT_ROOT  # noqa: E402
from metrics_io import aggregate_master  # noqa: E402
from run_experiment import assert_safe_out_dir  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=DEFAULT_OUT_ROOT,
                        help='results root of one split, e.g. cnn_blocked/results/block')
    args = parser.parse_args()
    out = assert_safe_out_dir(args.out)
    master = aggregate_master(out)
    print(f'Wrote {os.path.join(out, "results_master.csv")}')
    if not master.empty:
        cols = ['config_name', 'n_valid_seeds', 'rmse_mean', 'rmse_std', 'r2_mean',
                'excluded_seeds', 'n_seeds_all', 'rmse_mean_all', 'rmse_std_all']
        print(master[cols].to_string(index=False))


if __name__ == '__main__':
    main()
