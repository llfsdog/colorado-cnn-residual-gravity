#!/usr/bin/env python3
"""Verify matched computations and quantify the joint residual change."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from settings import ROOT, DATA, SPLITS, CODE, INPUTS, REDUCTION, GGM_DATA, GRAFLAB, TGF



def stats(x):
    x = np.asarray(x, dtype=float)
    assert np.isfinite(x).all()
    return dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                rms=float(np.sqrt(np.mean(x*x))), min=float(x.min()), max=float(x.max()),
                median=float(np.median(x)), p95_abs=float(np.quantile(np.abs(x), .95)),
                max_abs=float(np.abs(x).max()))


def main():
    old = pd.read_csv(ROOT / 'outputs/heights_all_stations.csv').set_index('row_index')
    manuscript_sample = DATA / 'sample.csv'
    paper = pd.read_csv(manuscript_sample)
    assert hashlib.md5(manuscript_sample.read_bytes()).hexdigest() == '4c2ff5639965e7c11efacf4c18b365a4'
    np.testing.assert_allclose(paper.latitude, old.latitude, atol=1e-9, rtol=0)
    np.testing.assert_allclose(paper.longitude, old.longitude, atol=1e-9, rtol=0)
    np.testing.assert_allclose(paper.height, old.h_baseline, atol=1e-9, rtol=0)
    old['paper_rtm_baseline'] = paper.rtm_ga.values
    old['paper_residual_baseline'] = paper.res_g.values
    preparation = json.loads((ROOT / 'audit/preparation.json').read_text())
    cached_dir = ROOT / 'outputs/cached_rtm'
    use_cached = (cached_dir / 'SUCCESS').exists()
    cached_overlap = []
    if use_cached:
        equivalence = json.loads((ROOT / 'audit/cached_equivalence.json').read_text())
        assert equivalence['max_abs_difference_all_output_columns'] < 2e-5
        assert equivalence['baseline_max_error_mGal'] < 2e-5
        cp = np.loadtxt(ROOT / 'points/rtm_cached_full.dat')
        cr = np.loadtxt(cached_dir / 'rtm_all.dat')
        assert cp.shape == (2064,4) and cr.shape == (2064,7)
        np.testing.assert_allclose(cr[:,:2],cp[:,1:3],atol=1e-5,rtol=0)
        np.testing.assert_allclose(cr[:,2],cp[:,3],atol=5.1e-5,rtol=0)
        cached_lookup = pd.DataFrame(cr[64:],index=cp[64:,0].astype(int)-1)
        assert cached_lookup.index.is_unique
    tables, checks = [], []
    for chunk in range(8):
        out = ROOT / f'outputs/chunk_{chunk}'
        assert use_cached or (out / 'SUCCESS').exists(), f'Chunk {chunk} not completed'
        idx = np.loadtxt(ROOT / f'points/rows_{chunk}.txt', dtype=int)
        pts = np.loadtxt(ROOT / f'points/ggm_{chunk}.dat')
        g = np.loadtxt(out / 'ggm_all.txt')
        if use_cached:
            r = np.vstack([cr[chunk*8:(chunk+1)*8],cached_lookup.loc[idx].values])
            if (out / 'SUCCESS').exists():
                native = np.loadtxt(out / 'rtm_all.dat')
                err = float(np.max(np.abs(native-r)))
                assert err < 2e-5, ('Cached/native production overlap differs',chunk,err)
                cached_overlap.append(dict(chunk=chunk,n=len(r),max_error_all_columns=err))
        else:
            r = np.loadtxt(out / 'rtm_all.dat')
        rp = np.loadtxt(ROOT / f'points/rtm_{chunk}.dat')
        n = len(idx)
        assert g.shape == (3*n, 4) and r.shape == (n+8, 7)
        np.testing.assert_allclose(g[:, :3], pts, atol=1e-8, rtol=0)
        np.testing.assert_allclose(r[:, :2], rp[:, 1:3], atol=1e-5, rtol=0)
        np.testing.assert_allclose(r[:, 2], rp[:, 3], atol=5.1e-5, rtol=0)
        base = old.loc[idx].copy()
        dgcheck = g[:n, 3] - base.ggm_baseline.values
        drcheck = r[:8, 6] - base.rtm_baseline.values[:8]
        assert np.abs(dgcheck).max() < 1e-4, ('GGM reproduction failed', chunk, stats(dgcheck))
        assert np.abs(drcheck).max() < 2e-5, ('RTM reproduction failed', chunk, stats(drcheck))
        checks.append(dict(chunk=chunk, ggm_baseline=stats(dgcheck),
                           rtm_baseline=stats(drcheck)))
        base['ggm_reproduced'] = g[:n, 3]
        base['ggm_egm96'] = g[n:2*n, 3]
        base['ggm_navd88'] = g[2*n:, 3]
        base['rtm_egm96'] = base.rtm_baseline
        base['rtm_navd88'] = r[8:, 6]
        for label in ['egm96', 'navd88']:
            base[f'delta_ggm_{label}'] = base[f'ggm_{label}'] - base.ggm_reproduced
            base[f'delta_rtm_{label}'] = base[f'rtm_{label}'] - base.rtm_baseline
            base[f'delta_residual_{label}'] = -base[f'delta_ggm_{label}'] - base[f'delta_rtm_{label}']
            base[f'residual_{label}'] = base.g_observed-base[f'ggm_{label}']-base[f'rtm_{label}']
            base[f'delta_vs_paper_{label}'] = base[f'residual_{label}']-base.paper_residual_baseline
            base[f'ggm_gradient_remainder_{label}'] = (
                base[f'delta_ggm_{label}']+.3086*base[f'delta_h_{label}'])
        tables.append(base)
    df = pd.concat(tables).sort_index()
    assert len(df) == len(df.index.unique()) == 2000
    df.to_csv(ROOT / 'outputs/paired_results_2000.csv')
    summary = {}
    corr = []
    for label in ['egm96', 'navd88']:
        summary[label] = {metric:stats(df[f'{metric}_{label}']) for metric in
            ['delta_ggm','delta_rtm','delta_residual','delta_vs_paper','residual','ggm_gradient_remainder']}
        summary[label]['baseline_residual'] = stats(df.residual_baseline)
        # Correlations describe spatial structure, not statistical validation
        # that either assumed datum is the true one.
        for feature in ['H_original','roughness','latitude','longitude','H_minus_MERIT']:
            x, y = df[feature], df[f'delta_residual_{label}']
            corr.append(dict(scenario=label, feature=feature,
                pearson=float(np.corrcoef(x,y)[0,1]), spearman=float(spearmanr(x,y).statistic)))
    pd.DataFrame(corr).to_csv(ROOT / 'outputs/correlations.csv', index=False)
    strata = []
    for feature in ['H_original','roughness','longitude','latitude']:
        labels = pd.qcut(df[feature], 4, duplicates='drop')
        for label in ['egm96','navd88']:
            for band, part in df.groupby(labels, observed=True):
                strata.append(dict(scenario=label, feature=feature, band=str(band),
                                   **stats(part[f'delta_residual_{label}'])))
    pd.DataFrame(strata).to_csv(ROOT / 'outputs/stratified_results.csv', index=False)
    # Describe spatial effects in the actual manuscript's fixed split masks.
    # Subset statistics only: these are NOT CNN/LSC prediction errors or retraining.
    sys.path.insert(0, str(CODE.parent / 'common'))
    from spatial_split import remove_outliers_iteratively
    clean = remove_outliers_iteratively(paper, 'res_g')
    assert len(clean) == 57114
    retained = df.loc[df.index.isin(clean.index)]
    retained_summary = {s:{m:stats(retained[f'{m}_{s}']) for m in
        ['delta_ggm','delta_rtm','delta_residual','delta_vs_paper','residual']}
        for s in ['egm96','navd88']}
    retained_summary['baseline_residual'] = stats(retained.paper_residual_baseline)
    (ROOT / 'outputs/summary_original_cleaning.json').write_text(json.dumps(retained_summary, indent=2))
    split_summary = []
    for scheme in ['block','random_paper']:
        for seed in [42,123,456,789,2024]:
            split_name = 'random' if scheme == 'random_paper' else scheme
            with np.load(SPLITS / split_name / f'seed_{seed}.npz') as sp:
                masks = {name:df.index.isin(clean.index.values[sp[f'idx_{name}']])
                         for name in ['train','val','test']}
            for scenario in ['egm96','navd88']:
                train_shift = df.loc[masks['train'], f'delta_residual_{scenario}'].mean()
                for part, mask in masks.items():
                    delta = df.loc[mask, f'delta_residual_{scenario}'].values
                    split_summary.append(dict(scheme=scheme, seed=seed, scenario=scenario,
                        part=part, **stats(delta), train_mean_shift=float(train_shift),
                        rms_after_subtracting_subset_train_mean=float(np.sqrt(np.mean((delta-train_shift)**2)))))
    pd.DataFrame(split_summary).to_csv(ROOT / 'outputs/fixed_split_diagnostics.csv', index=False)
    original_files_unchanged = {}
    for p, h in preparation['source_sha256'].items():
        same = hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
        original_files_unchanged[p] = same
        assert same, f'Original file changed during experiment: {p}'
    audit = dict(reproduction_checks=checks, original_files_unchanged=original_files_unchanged,
        rtm_engine='validated invariant-interpolant cache' if use_cached else 'original TC_GUI',
        cached_native_production_overlap=cached_overlap,
        manuscript_sample=str(manuscript_sample), manuscript_sample_verified_md5='4c2ff5639965e7c11efacf4c18b365a4',
        recomputed_minus_paper_residual_all=stats(old.residual_baseline-old.paper_residual_baseline),
        recomputed_minus_paper_residual_subset=stats(df.residual_baseline-df.paper_residual_baseline),
        n_subset_retained_by_original_paper_cleaning=int(len(retained)),
        paired_identity_max_error={s:float(np.max(np.abs(
            df[f'delta_residual_{s}'] + df[f'delta_ggm_{s}'] + df[f'delta_rtm_{s}'])))
            for s in ['egm96','navd88']})
    (ROOT / 'audit/computation_checks.json').write_text(json.dumps(audit, indent=2))
    (ROOT / 'outputs/summary.json').write_text(json.dumps(summary, indent=2))
    flat = []
    for s, metrics in summary.items():
        for m, v in metrics.items(): flat.append(dict(scenario=s, metric=m, **v))
    pd.DataFrame(flat).to_csv(ROOT / 'outputs/summary.csv', index=False)
    print(json.dumps(summary, indent=2))
    print('All paired computations, baseline reproduction, and original-file checks passed.')


if __name__ == '__main__':
    main()
