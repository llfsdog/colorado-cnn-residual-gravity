#!/usr/bin/env python
"""Ablation table on the random and blocked splits.

Per run: test RMSE and R2 from metrics_row.csv; ratio = RMSE / RMSE of the training-mean
predictor on the same test points (mean of the run's training labels; split indices from
split_indices.npz). All seeds are reported on the blocked split; on the random split the
divergence rule of metrics_io.py is applied (excluded seeds listed).
Writes <res>/ablation_table.csv and ablation_per_seed.csv.
"""
import argparse
import glob
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loading import load_samples  # noqa: E402

from experiment_config import DEFAULT_OUT_ROOT, DEFAULT_SAMPLE  # noqa: E402

CONFIGS = ['A_pos_only', 'B_dem', 'C_dem_ref', 'D_dem_ref_lc', 'E_all', 'F_drop_crsthk', 'F_drop_dem',
           'F_drop_landcover', 'F_drop_moho', 'F_drop_ref', 'F_drop_sediment']
SEEDS = [42, 123, 456, 789, 2024]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=DEFAULT_OUT_ROOT, help='CNN results root (holds random/ and block/)')
    ap.add_argument('--sample', default=DEFAULT_SAMPLE)
    a = ap.parse_args()
    _, y, _, _, _ = load_samples(a.sample)
    rows = []
    for split, sub in [('random', 'random'), ('block', 'block')]:
        for c in CONFIGS:
            for s in SEEDS:
                d = os.path.join(a.res, sub, c, f'seed_{s}', 'Uniform_Weights')
                f = os.path.join(d, 'metrics_row.csv')
                if not os.path.isfile(f):
                    rows.append(dict(split=split, config=c, seed=s, missing=True))
                    continue
                m = pd.read_csv(f).iloc[0]
                ix = np.load(os.path.join(d, 'split_indices.npz'))
                yt = y[ix['idx_test']]
                p = np.load(os.path.join(d, 'predictions.npz'))
                yp = p[[k for k in p.files if 'pred' in k][0]].ravel()
                assert len(yp) == len(yt)
                rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
                assert abs(rmse - m.rmse) < 1e-3, (c, s, rmse, m.rmse)
                rm = float(np.sqrt(np.mean((yt - y[ix['idx_train']].mean()) ** 2)))
                rows.append(dict(split=split, config=c, seed=s, missing=False, rmse=m.rmse, r2=m.r2,
                                 diverged=bool(m.diverged), reason=m.diverge_reason, rmse_trainmean=rm,
                                 ratio=m.rmse / rm, n_test=len(yt)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.res, 'ablation_per_seed.csv'), index=False)
    out = []
    for (split, c), g in df.groupby(['split', 'config'], sort=False):
        g = g[~g.missing.astype(bool)].copy()
        g["diverged"] = g.diverged.astype(bool)
        use = g[~g.diverged] if split == 'random' else g
        out.append(dict(split=split, config=c, n=len(g), n_used=len(use),
                        excluded=','.join(str(s) for s in g.seed[g.diverged]) if split == 'random' else '',
                        rmse=use.rmse.mean(), rmse_sd=use.rmse.std(ddof=1), r2=use.r2.mean(), r2_sd=use.r2.std(ddof=1),
                        ratio=use.ratio.mean(), ratio_sd=use.ratio.std(ddof=1)))
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(a.res, 'ablation_table.csv'), index=False)
    pd.set_option('display.width', 200)
    print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
