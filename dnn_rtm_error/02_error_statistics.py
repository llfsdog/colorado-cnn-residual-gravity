#!/usr/bin/env python
"""Step 2: point statistics and terrain correlation of the DNN-RTM error e = pred - true.

Primary set: the 20,000-point DNN_pro test set (saved predictions).
Robustness set: 99,494 points of Input_Data_Ground.txt never sampled for training
(predictions from the numpy re-implementation, see 01).
"""
import json
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import RESULTS  # noqa: E402
import numpy as np, pandas as pd
from scipy import stats

RES = str(RESULTS / 'dnn_rtm_error')


def summarize(t):
    e = t.e.values
    out = {'n': int(len(e)), 'mean': e.mean(), 'std': e.std(ddof=1), 'rmse': np.sqrt(np.mean(e ** 2)),
           'mae': np.mean(np.abs(e)), 'min': e.min(), 'max': e.max()}
    for p in [1, 5, 25, 50, 75, 95, 99]:
        out[f'p{p}'] = np.percentile(e, p)
    for p in [50, 68.27, 95, 99]:
        out[f'abs_p{p}'] = np.percentile(np.abs(e), p)
    out['frac_abs_gt_2mGal'] = np.mean(np.abs(e) > 2)
    out['frac_abs_gt_3mGal'] = np.mean(np.abs(e) > 3)
    out['skew'] = stats.skew(e); out['excess_kurtosis'] = stats.kurtosis(e)
    out['dg_true_mean'] = t.dg_true.mean(); out['dg_true_std'] = t.dg_true.std(ddof=1)
    out['dg_pred_std'] = t.dg_pred.std(ddof=1)
    out['var_ratio_e_over_dgtrue'] = e.var(ddof=1) / t.dg_true.var(ddof=1)
    out['mse_ratio_e_over_dgtrue_var'] = np.mean(e ** 2) / t.dg_true.var(ddof=1)
    # regression of truth on prediction (slope<1 -> predictions too spread; >1 -> too smooth)
    sl = stats.linregress(t.dg_pred, t.dg_true)
    out['slope_true_on_pred'] = sl.slope
    sl2 = stats.linregress(t.dg_true, t.dg_pred)
    out['slope_pred_on_true'] = sl2.slope
    return out


def correlations(t):
    t = t.copy()
    t['abs_e'] = t.e.abs(); t['abs_dh'] = t.dh.abs()
    pairs = [('e', 'rough'), ('abs_e', 'rough'), ('e', 'dh'), ('abs_e', 'abs_dh'), ('e', 'slope'),
             ('abs_e', 'slope'), ('e', 'h'), ('abs_e', 'h'), ('e', 'dg_true'), ('abs_e', 'dg_true'),
             ('e', 'dg_pred')]
    rows = []
    for a, b in pairs:
        pr = stats.pearsonr(t[a], t[b]); sr = stats.spearmanr(t[a], t[b])
        rows.append({'x': a, 'y': b, 'pearson_r': pr[0], 'pearson_p': pr[1],
                     'spearman_rho': sr[0], 'spearman_p': sr[1]})
    return pd.DataFrame(rows)


def binned(t, col, nb=10):
    q = pd.qcut(t[col], nb, labels=False, duplicates='drop')
    g = t.groupby(q)
    return pd.DataFrame({'bin': g[col].mean().index, f'{col}_lo': g[col].min().values, f'{col}_hi': g[col].max().values,
                         f'{col}_mean': g[col].mean().values, 'n': g.size().values,
                         'mean_e': g.e.mean().values, 'std_e': g.e.std().values,
                         'rmse_e': g.e.apply(lambda v: np.sqrt(np.mean(v ** 2))).values,
                         'std_dg_true': g.dg_true.std().values})


def main():
    allres = {}
    for tag in ['test20k', 'unsampled100k']:
        t = pd.read_csv(os.path.join(RES, f'error_table_{tag}.csv'))
        s = summarize(t); allres[tag] = s
        c = correlations(t); c.to_csv(os.path.join(RES, f'correlations_{tag}.csv'), index=False, float_format='%.4g')
        for col in ['rough', 'dh', 'slope', 'h', 'dg_true']:
            tt = t.copy()
            if col == 'dh':
                tt['dh'] = tt.dh.abs()  # bins on |h - ref|
            binned(tt, col).to_csv(os.path.join(RES, f'binned_{col}_{tag}.csv'), index=False, float_format='%.4f')
        print('=====', tag); print(json.dumps({k: round(float(v), 4) for k, v in s.items()}, indent=1))
        print(c.to_string(float_format=lambda v: f'{v:.3g}'))
        print(binned(t, 'rough').to_string(float_format=lambda v: f'{v:.3f}'))
    plain = pd.read_csv(os.path.join(RES, 'error_test20k_plainDNN.csv')).e_dnn_plain
    allres['plainDNN_test20k_rmse'] = float(np.sqrt(np.mean(plain ** 2)))
    json.dump({k: ({kk: float(vv) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in allres.items()},
              open(os.path.join(RES, 'summary_stats.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
