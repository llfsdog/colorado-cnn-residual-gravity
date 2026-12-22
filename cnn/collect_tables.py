#!/usr/bin/env python
"""Collect summary tables from a CNN results root (default $CRG_RESULTS/cnn).

Writes into <res>/:
  summary_master.csv  - results_master.csv of every run tree (random, block, ...)
  lambda_scan.csv     - test RMSE/R2 per (tree, lambda): mean, std, n over seeds (+ beta)
  tau_summary.csv     - one row per tau_report.json (tau_val, tau_val_nll, test coverage,
                        NLL and Pearson correlation under raw sigma and tau_val)
"""
import argparse
import glob
import json
import os
import sys

sys.dont_write_bytecode = True
import pandas as pd  # noqa: E402

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
from metrics_io import aggregate_master  # noqa: E402
from experiment_config import DEFAULT_OUT_ROOT  # noqa: E402
from run_experiment import ensure_out_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=DEFAULT_OUT_ROOT)
    res = ensure_out_dir(ap.parse_args().res)

    masters, rows = [], []
    for tree in sorted(d for d in glob.glob(os.path.join(res, '*')) if os.path.isdir(d)):
        if not glob.glob(os.path.join(tree, '**', 'metrics_row.csv'), recursive=True):
            continue
        m = aggregate_master(tree)
        m.insert(0, 'tree', os.path.basename(tree))
        masters.append(m)
        ps = pd.read_csv(os.path.join(tree, 'results_per_seed.csv'))
        ps.insert(0, 'tree', os.path.basename(tree))
        rows.append(ps)
    if masters:
        pd.concat(masters).to_csv(os.path.join(res, 'summary_master.csv'), index=False)
        per = pd.concat(rows, ignore_index=True)
        base = per[per['config_id'] == 'E_all'].assign(lambda_phys=0.0)
        phys = per[(per['lambda_phys'] > 0) & per['config_id'].str.startswith('E_all')]
        scan = pd.concat([base, phys])
        if not phys.empty:
            g = scan.groupby(['tree', 'lambda_phys'])
            tab = g.agg(rmse_mean=('rmse', 'mean'), rmse_std=('rmse', 'std'), r2_mean=('r2', 'mean'),
                        n=('rmse', 'size'), beta_mean=('beta', 'mean')).reset_index()
            tab.to_csv(os.path.join(res, 'lambda_scan.csv'), index=False)
            print(tab.to_string(index=False))

    taus = []
    for f in sorted(glob.glob(os.path.join(res, '**', 'tau_report.json'), recursive=True)):
        r = json.load(open(f))
        row = {'file': os.path.relpath(f, res), 'sigma_key': r['sigma_key'], 'n_val': r['n_val'],
               'n_test': r['n_test'], 'tau_val': r['tau_val'], 'tau_val_nll': r['tau_val_nll']}
        for k in ('test_raw', 'test_tau_val'):
            for m in ('coverage_68', 'coverage_95', 'nll', 'binned_objective', 'pearson_sigma_abs_error'):
                row[f'{k}_{m}'] = r[k][m]
        row['test_pearson_sigma_roughness'] = r.get('test_pearson_sigma_roughness')
        taus.append(row)
    if taus:
        pd.DataFrame(taus).to_csv(os.path.join(res, 'tau_summary.csv'), index=False)
        print(pd.DataFrame(taus)[['file', 'tau_val', 'test_tau_val_coverage_68']].to_string(index=False))
    print('tables ->', res)


if __name__ == '__main__':
    main()
