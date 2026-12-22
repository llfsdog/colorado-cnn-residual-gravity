#!/usr/bin/env python
"""Temperature scaling of the MC-Dropout sigma, fitted on the VALIDATION split.

tau_val minimises the mean squared gap between the per-bin RMSE and the per-bin mean
sigma (10 sigma-quantile bins) on <mc-dir>/mc_val.npz and is applied unchanged to
<mc-dir>/mc_test.npz; the test split is not used for any fitting. Also reported:
  * tau_val_nll : Gaussian-NLL-optimal scale on validation, tau^2 = mean(r^2 / sigma^2);
  * test metrics under raw / tau_val / tau_val_nll: binned-reliability objective,
    68.3% and 95.4% interval coverage, Gaussian NLL, mean sigma, Pearson/Spearman.
Outputs in <mc-dir>/calibration_val_<sigma-key>/: tau_report.json,
temperature_scaling_report.txt, reliability_plot_test_tauval.png (+ _bins.csv).
"""

import argparse
import json
import os
import sys

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
from run_experiment import ensure_out_dir  # noqa: E402

N_BINS = 10
TAU_BOUNDS = (0.05, 20.0)   # wide enough that no fitted factor reaches a bound


def configure_plot_style():
    # Prefer Arial for publication consistency; fallback if unavailable.
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
    plt.rcParams['axes.titlesize'] = 18
    plt.rcParams['axes.labelsize'] = 15
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['xtick.labelsize'] = 13
    plt.rcParams['ytick.labelsize'] = 13
    plt.rcParams['legend.fontsize'] = 12
    plt.rcParams['figure.titlesize'] = 18


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def reliability_bins(sigma, y_true, y_pred, n_bins=N_BINS):
    order = np.argsort(sigma)
    bin_indices = np.array_split(order, n_bins)

    x_sigma = []
    y_rmse = []
    y_se = []
    n_per_bin = []
    for idx in bin_indices:
        sig = sigma[idx]
        err2 = (y_pred[idx] - y_true[idx]) ** 2
        r = np.sqrt(np.mean(err2))
        x_sigma.append(float(np.mean(sig)))
        y_rmse.append(float(r))
        n_per_bin.append(len(idx))
        if r > 1e-12:
            se = np.std(err2, ddof=1) / (2.0 * r * np.sqrt(len(idx)))
        else:
            se = 0.0
        y_se.append(float(se))
    return np.array(x_sigma), np.array(y_rmse), np.array(y_se), np.array(n_per_bin)


def calibration_objective(tau, sigma, y_true, y_pred):
    sigma_cal = tau * sigma
    x, y, _, _ = reliability_bins(sigma_cal, y_true, y_pred, n_bins=N_BINS)
    return float(np.mean((y - x) ** 2))


def fit_line_with_ci(x, y, x_grid):
    slope, intercept, r, p, _ = stats.linregress(x, y)
    y_fit = intercept + slope * x_grid

    n = len(x)
    x_mean = np.mean(x)
    s_err = np.sqrt(np.sum((y - (intercept + slope * x)) ** 2) / max(n - 2, 1))
    sxx = np.sum((x - x_mean) ** 2)
    if sxx < 1e-12:
        ci = np.zeros_like(x_grid)
    else:
        t_val = stats.t.ppf(0.975, max(n - 2, 1))
        ci = t_val * s_err * np.sqrt(1.0 / n + (x_grid - x_mean) ** 2 / sxx)
    return y_fit, ci, float(r), float(p), float(slope), float(intercept)


def plot_reliability_pre_post(sigma_raw, sigma_cal, y_true, y_pred, out_path):
    x0, y0, se0, n0 = reliability_bins(sigma_raw, y_true, y_pred)
    x1, y1, se1, n1 = reliability_bins(sigma_cal, y_true, y_pred)
    max_axis = max(float(np.max(x1)), float(np.max(y1)), float(np.max(y0)))

    plt.figure(figsize=(8.5, 6.5))
    plt.errorbar(
        x0, y0, yerr=1.96 * se0, fmt='o-', color='tab:blue', capsize=3,
        label='Before calibration'
    )
    plt.errorbar(
        x1, y1, yerr=1.96 * se1, fmt='s-', color='tab:orange', capsize=3,
        label='After calibration'
    )
    plt.plot([0, max_axis], [0, max_axis], '--', color='gray', linewidth=1.5, label='Ideal y=x')
    plt.xlabel('Mean predicted uncertainty σ in bin (mGal)', fontweight='bold')
    plt.ylabel('Observed RMSE in bin (mGal)', fontweight='bold')
    plt.title('Reliability of MC Dropout uncertainty estimates', fontweight='bold')
    plt.grid(alpha=0.3)
    plt.legend(frameon=True)
    plt.text(
        0.02 * max_axis,
        0.92 * max_axis,
        'Curve above y=x indicates underestimation of uncertainty (overconfident)',
        fontsize=11,
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.8),
    )
    plt.xticks(fontweight='bold')
    plt.yticks(fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

    bin_csv = out_path.replace('.png', '_bins.csv')
    pd.DataFrame({
        'bin_id': np.arange(1, len(x0) + 1),
        'n_points': n0,
        'sigma_mean_raw': x0,
        'rmse_raw': y0,
        'rmse_raw_se': se0,
        'sigma_mean_cal': x1,
        'rmse_cal': y1,
        'rmse_cal_se': se1,
    }).to_csv(bin_csv, index=False)
    return x0, y0, x1, y1


def fit_tau_binned(sigma, y_true, y_pred):
    opt = minimize_scalar(calibration_objective, bounds=TAU_BOUNDS, method='bounded',
                          args=(sigma, y_true, y_pred), options={'xatol': 1e-6})
    return float(opt.x), float(opt.fun)


def fit_tau_nll(sigma, y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2 / np.maximum(sigma, 1e-12) ** 2)))


def calib_metrics(sigma, y_true, y_pred):
    r = y_true - y_pred
    s = np.maximum(sigma, 1e-12)
    z = np.abs(r) / s
    return {
        'binned_objective': calibration_objective(1.0, s, y_true, y_pred),
        'coverage_68': float(np.mean(z <= 1.0)),
        'coverage_95': float(np.mean(z <= 2.0)),
        'nll': float(np.mean(0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * z ** 2)),
        'sigma_mean': float(np.mean(s)),
        'rmse': rmse(y_true, y_pred),
        'pearson_sigma_abs_error': float(stats.pearsonr(s, np.abs(r))[0]),
        'spearman_sigma_abs_error': float(stats.spearmanr(s, np.abs(r))[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mc-dir', required=True, help='directory with mc_val.npz and mc_test.npz')
    ap.add_argument('--sigma-key', default='pred_sigma',
                    help='pred_sigma (default; epistemic, or total if hetero), sigma_epi, sigma_ale')
    args = ap.parse_args()
    mc_dir = os.path.abspath(args.mc_dir)
    out_dir = ensure_out_dir(os.path.join(mc_dir, f'calibration_val_{args.sigma_key}'))
    configure_plot_style()

    v = np.load(os.path.join(mc_dir, 'mc_val.npz'))
    t = np.load(os.path.join(mc_dir, 'mc_test.npz'))
    yv, mv, sv = v['y_true'].astype(float), v['pred_mean'].astype(float), v[args.sigma_key].astype(float)
    yt, mt, st = t['y_true'].astype(float), t['pred_mean'].astype(float), t[args.sigma_key].astype(float)

    tau_val, obj_val = fit_tau_binned(sv, yv, mv)
    tau_val_nll = fit_tau_nll(sv, yv, mv)
    if min(abs(tau_val - TAU_BOUNDS[0]), abs(tau_val - TAU_BOUNDS[1])) < 1e-3:
        print(f'WARNING: tau_val={tau_val} at optimiser bound {TAU_BOUNDS}')

    rep = {
        'mc_dir': mc_dir, 'sigma_key': args.sigma_key, 'n_val': int(len(yv)), 'n_test': int(len(yt)),
        'objective': 'mean_b (RMSE_b - mean sigma_b)^2 over 10 sigma-quantile bins',
        'tau_bounds': list(TAU_BOUNDS),
        'tau_val': tau_val, 'tau_val_objective_on_val': obj_val, 'tau_val_nll': tau_val_nll,
        'val_raw': calib_metrics(sv, yv, mv),
        'test_raw': calib_metrics(st, yt, mt),
        'test_tau_val': calib_metrics(tau_val * st, yt, mt),
        'test_tau_val_nll': calib_metrics(tau_val_nll * st, yt, mt),
    }
    if 'roughness' in t.files:
        rep['test_pearson_sigma_roughness'] = float(stats.pearsonr(st, t['roughness'])[0])
    with open(os.path.join(out_dir, 'tau_report.json'), 'w') as f:
        json.dump(rep, f, indent=2)
    with open(os.path.join(out_dir, 'temperature_scaling_report.txt'), 'w') as f:
        f.write(f"tau_val={tau_val:.8f}   # fitted on validation (n={len(yv)}), used for test\n")
        f.write(f"tau_val_nll={tau_val_nll:.8f}\n")
        for k in ('test_raw', 'test_tau_val', 'test_tau_val_nll'):
            f.write(f"{k}: " + ', '.join(f'{a}={b:.6f}' for a, b in rep[k].items()) + "\n")
    plot_reliability_pre_post(st, tau_val * st, yt, mt,
                              os.path.join(out_dir, 'reliability_plot_test_tauval.png'))
    print(json.dumps({k: rep[k] for k in ('tau_val', 'tau_val_nll')}, indent=1))
    print(json.dumps(rep['test_tau_val'], indent=1))
    print('report ->', out_dir)


if __name__ == '__main__':
    main()
