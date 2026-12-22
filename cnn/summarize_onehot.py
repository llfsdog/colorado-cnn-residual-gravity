#!/usr/bin/env python
"""Recompute one-hot metrics from predictions and audit paired comparisons.

All five seeds are retained, including negative R2, as in Table III blocked results.
No manuscript or baseline results are modified.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from data_loading import load_samples
from experiment_config import FIXED_SEEDS
from common.paths import RESULTS


def main():
    root = RESULTS
    old, new = root / 'cnn', root / 'cnn_onehot'
    (new / 'audit').mkdir(parents=True, exist_ok=True)
    configs = ['B_dem', 'C_dem_ref', 'D_dem_ref_lc', 'D_dem_ref_lc_onehot', 'E_all', 'E_all_onehot']
    reference = json.loads((old / 'block/C_dem_ref/seed_42/Uniform_Weights/run_config.json').read_text())
    sample = reference['sample']
    sample_md5 = hashlib.md5(Path(sample).read_bytes()).hexdigest()
    assert sample_md5 == reference['sample_md5']
    _, y, _, _, _ = load_samples(sample)
    audit, rows = [], []
    for split, folder in [('block', 'block'), ('random', 'random')]:
        for seed in FIXED_SEEDS:
            ref_dir = old / folder / 'C_dem_ref' / f'seed_{seed}' / 'Uniform_Weights'
            ref_cfg = json.loads((ref_dir / 'run_config.json').read_text())
            ref_ix = np.load(ref_dir / 'split_indices.npz')
            for config in configs:
                is_new = config.endswith('_onehot')
                d = (new if is_new else old) / folder / config / f'seed_{seed}' / 'Uniform_Weights'
                cfg = json.loads((d / 'run_config.json').read_text())
                for k in ['sample_md5', 'orientation', 'norm_stats', 'slice_wide', 'lr', 'num_epochs',
                          'patience', 'split', 'block_deg', 'buffer_deg', 'subset', 'hetero', 'use_physics']:
                    assert cfg[k] == ref_cfg[k], (config, seed, k)
                assert cfg['sample_md5'] == sample_md5
                ix, pred = np.load(d / 'split_indices.npz'), np.load(d / 'predictions.npz')
                for part in ['train', 'val', 'test']:
                    np.testing.assert_array_equal(ix[f'idx_{part}'], ref_ix[f'idx_{part}'])
                np.testing.assert_array_equal(pred['idx_test'], ix['idx_test'])
                yt, yp = y[ix['idx_test']], pred['y_pred'].ravel()
                np.testing.assert_array_equal(yt, pred['y_true'])
                assert np.isfinite(yp).all()
                rmse = float(np.sqrt(np.mean((yp - yt)**2)))
                r2 = float(r2_score(yt, yp))
                base = float(np.sqrt(np.mean((yt - y[ix['idx_train']].mean())**2)))
                m = pd.read_csv(d / 'metrics_row.csv').iloc[0]
                assert abs(rmse - m.rmse) < 1e-9 and abs(r2 - m.r2) < 1e-9
                if is_new:
                    assert cfg['in_channels'] == (10 if config.startswith('D_') else 13)
                    assert cfg['landcover'] == 'mode_onehot'
                    ns = np.load(d / 'norm_stats.npz')
                    np.testing.assert_array_equal(ns['skip_norm_channels'], np.arange(2, 10))
                    for part in ['train', 'val', 'test']:
                        np.testing.assert_array_equal(ns[f'ch_mean_{part}'][2:10], np.zeros(8))
                        np.testing.assert_array_equal(ns[f'ch_std_{part}'][2:10], np.ones(8))
                    # The actual split's continuous statistics should match the
                    # ordinal model's, not just the small preflight sample.
                    ordinal_dir = old / folder / config.replace('_onehot', '') / f'seed_{seed}' / 'Uniform_Weights'
                    old_ns = np.load(ordinal_dir / 'norm_stats.npz')
                    for part in ['train', 'val', 'test']:
                        for stat in ['mean', 'std']:
                            np.testing.assert_allclose(ns[f'ch_{stat}_{part}'][:2], old_ns[f'ch_{stat}_{part}'][:2], rtol=1e-13, atol=1e-13)
                            if config.startswith('E_'):
                                np.testing.assert_allclose(ns[f'ch_{stat}_{part}'][10:], old_ns[f'ch_{stat}_{part}'][3:], rtol=1e-13, atol=1e-13)
                            np.testing.assert_array_equal(ns[f'coord_{stat}_{part}'], old_ns[f'coord_{stat}_{part}'])
                    audit.append({'split': split, 'config': config, 'seed': seed,
                                  'indices_match': True, 'metrics_recomputed': True,
                                  'continuous_stats_match': True, 'binary_identity_stats': True,
                                  'rerun_needed': False,
                                  'review': 'Finite predictions and independently recomputed metrics; same labels, split indices, physical normalization and training settings. No implementation/data failure detected.'})
                rows.append(dict(split=split, config=config, seed=seed, rmse=rmse, r2=r2,
                                 constant_rmse=base, improvement_pct=100*(1-rmse/base),
                                 training_seconds=float(m.train_seconds), best_epoch=int(m.best_epoch),
                                 flagged_by_run_checks=bool(m.diverged), n_test=len(yt)))
    df = pd.DataFrame(rows)
    df.to_csv(new / 'comparison_per_seed.csv', index=False)
    summary = df.groupby(['split', 'config'], sort=False).agg(
        n=('seed', 'size'), rmse_mean=('rmse', 'mean'), rmse_sd=('rmse', 'std'),
        r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'),
        improvement_pct_mean=('improvement_pct', 'mean'), improvement_pct_sd=('improvement_pct', 'std'),
        positive_seeds=('improvement_pct', lambda a: int((a > 0).sum())),
        training_seconds_total=('training_seconds', 'sum')).reset_index()
    assert (summary.n == 5).all()
    summary.to_csv(new / 'comparison_summary.csv', index=False)
    pairs = []
    for split in ['block', 'random']:
        for treatment, control in [('D_dem_ref_lc_onehot', 'D_dem_ref_lc'),
                                   ('D_dem_ref_lc_onehot', 'C_dem_ref'),
                                   ('D_dem_ref_lc_onehot', 'B_dem'),
                                   ('E_all_onehot', 'E_all'),
                                   ('E_all_onehot', 'D_dem_ref_lc_onehot'),
                                   ('E_all_onehot', 'C_dem_ref')]:
            a = df[(df.split == split) & (df.config == treatment)].set_index('seed').loc[FIXED_SEEDS]
            b = df[(df.split == split) & (df.config == control)].set_index('seed').loc[FIXED_SEEDS]
            delta = a.rmse - b.rmse  # negative is better
            pp = a.improvement_pct - b.improvement_pct
            pairs.append(dict(split=split, treatment=treatment, control=control,
                              delta_rmse_mean=delta.mean(), delta_rmse_sd=delta.std(ddof=1),
                              gain_percentage_points_mean=pp.mean(), gain_percentage_points_sd=pp.std(ddof=1),
                              treatment_better_seeds=int((delta < 0).sum()), n=5))
    paired = pd.DataFrame(pairs)
    paired.to_csv(new / 'paired_comparisons.csv', index=False)
    review = dict(passed=True, n_new_runs=len(audit), original_results_unchanged='not inferred from timestamps in a portable rerun',
                  all_five_seeds_retained=True, sample_md5=sample_md5, checks=audit,
                  reporting_rule='Use all five prespecified seeds for both split schemes; no R2 or IQR exclusions. The legacy results_master.csv also exposes filtered means, but comparison_summary.csv is the primary all-seed comparison.',
                  design='Only land-cover encoding and the required input-channel dimension changed; D=10, E=13. Continuous normalization, training, split indices and labels match the reference settings.',
                  caveat='Input channel count also changes first-layer parameter count and seeded initialization; this is an encoding sensitivity control, not a bitwise identical initialization comparison.',
                  repeat_policy='Do not rerun or drop seeds because R2 is negative. Repeat only after a detected implementation/data failure; consider distance-bin follow-up only if the blocked D result shows a robust positive reversal.')
    (new / 'audit/experiment_review.json').write_text(json.dumps(review, indent=2))
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print('AUDIT PASSED:', len(audit), 'new runs; metric, pairing and normalization checks passed.')


if __name__ == '__main__':
    main()
