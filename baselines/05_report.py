"""Step 5 - aggregate tables + figures for results.md.

Reads <out>/cov, <out>/knn, <out>/lsc/<tag>, <out>/grid and writes
<out>/report_tables.md, <out>/summary_*.csv and <out>/figs/*.png.
Usage: python 05_report.py --out DIR
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.paths import DATA, RESULTS  # noqa: E402
import glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--sample', default=None, help='unused; accepted for a uniform CLI')
ap.add_argument('--out', default=str(RESULTS / 'baselines'))
ap.add_argument('--primary', default='covfit')
a = ap.parse_args()
O = a.out
FIG = os.path.join(O, 'figs')
os.makedirs(FIG, exist_ok=True)
C = {'blue': '#2a78d6', 'orange': '#eb6834', 'aqua': '#1baf7a', 'yellow': '#eda100',
     'magenta': '#e87ba4', 'gray': '#6b6b66', 'ink': '#222222'}
MODEL_NAME = {'covfit': 'TR4 + scaled EIGEN-6C4 error deg. var. (COVFIT-like)',
              'tr4': 'TR4, n >= 2160 only', 'gm2': '2nd-order Gauss-Markov', 'hirvonen': 'Hirvonen'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e4e4e0', 'grid.linewidth': 0.6})
md = []


def pm(s, f='{:.2f}'):
    s = pd.Series(s).dropna()
    if len(s) == 0:
        return 'n/a'
    return (f + ' ± ' + f).format(s.mean(), s.std(ddof=1) if len(s) > 1 else 0.0)


# ------------------------------------------------------------------ covariance parameters
covs = []
for fn in sorted(glob.glob(os.path.join(O, 'cov', 'cov_*_*.json'))):
    if 'trainonly' in fn:
        continue
    j = json.load(open(fn))
    r = {'scheme': j['scheme'], 'seed': j['seed'], 'n_data': j['n_data'], 'mean_removed': j['mean_removed'],
         'emp_C0': j['empirical']['C0'], 'emp_C_bin1': j['empirical']['C_first_bin'],
         'emp_xi': j['empirical']['xi_km'], 'emp_zero': j['empirical']['first_zero_km'], 'fit_range': j['fit_range_km']}
    for m, v in j['models'].items():
        r[f'{m}_C0'] = v['C0_model']; r[f'{m}_xi'] = v['xi_km']; r[f'{m}_zero'] = v['first_zero_km']
        r[f'{m}_rms'] = v['rms_misfit']; r[f'{m}_nugget'] = v['implied_nugget_var']
        for p, pv in v['params'].items():
            if isinstance(pv, (int, float)) and not isinstance(pv, bool):
                r[f'{m}_{p}'] = pv
    covs.append(r)
cv = pd.DataFrame(covs)
cv.to_csv(os.path.join(O, 'summary_covariance_per_seed.csv'), index=False)
md.append('## Covariance parameters (mean ± SD over 5 seeds; training data = train+val)\n')
md.append('| quantity | random | block |\n|---|---|---|')
rowsdef = [('N data', 'n_data', '{:.0f}'), ('mean removed [mGal]', 'mean_removed', '{:.3f}'),
           ('empirical C0 = var [mGal²]', 'emp_C0', '{:.2f}'), ('empirical C, first bin (0–0.5 km) [mGal²]', 'emp_C_bin1', '{:.2f}'),
           ('empirical ξ (C=C0/2) [km]', 'emp_xi', '{:.2f}'), ('empirical first zero [km]', 'emp_zero', '{:.1f}'),
           ('fit range [km]', 'fit_range', '{:.1f}')]
for m in ['covfit', 'tr4', 'gm2', 'hirvonen']:
    rowsdef += [(f'**{m}** C(0) [mGal²]', f'{m}_C0', '{:.2f}'), (f'{m} ξ (C=C(0)/2) [km]', f'{m}_xi', '{:.2f}'),
                (f'{m} first zero [km]', f'{m}_zero', '{:.1f}'), (f'{m} RMS misfit to bins [mGal²]', f'{m}_rms', '{:.3f}'),
                (f'{m} implied nugget C0_emp − C(0) [mGal²]', f'{m}_nugget', '{:.2f}')]
    if m in ('covfit', 'tr4'):
        rowsdef += [(f'{m} Bjerhammar depth R−R_B [km]', f'{m}_depth_km', '{:.3f}'), (f'{m} A [mGal²]', f'{m}_A', '{:.2f}')]
    if m == 'covfit':
        rowsdef += [('covfit α (scale of EIGEN-6C4 error deg. var.)', 'covfit_alpha', '{:.3f}')]
    if m == 'gm2':
        rowsdef += [('gm2 α [km]', 'gm2_alpha_km', '{:.2f}')]
    if m == 'hirvonen':
        rowsdef += [('hirvonen d0 [km]', 'hirvonen_d0_km', '{:.2f}')]
for lab, col, f in rowsdef:
    if col in cv:
        md.append(f'| {lab} | ' + ' | '.join(pm(cv[cv.scheme == s][col], f) for s in ['random', 'block']) + ' |')
md.append('')

# ------------------------------------------------------------------ accuracy
kn = pd.read_csv(os.path.join(O, 'knn', 'knn_per_seed.csv'))
kn['noise_setting'] = '–'
lsc_runs = []
for tag in ['main', 'nugget', 'trainonly', 'k100', 'k200', 'k800']:
    f = os.path.join(O, 'lsc', tag, 'metrics_per_run.csv')
    if os.path.exists(f):
        x = pd.read_csv(f); x['tag'] = tag; lsc_runs.append(x)
ls = pd.concat(lsc_runs, ignore_index=True)
ls.to_csv(os.path.join(O, 'summary_lsc_all_runs.csv'), index=False)
main = ls[ls.tag.isin(['main', 'nugget'])].copy()
main['method'] = 'LSC ' + main.model
acc = pd.concat([kn[['method', 'scheme', 'seed', 'noise_setting', 'rmse', 'r2', 'n']],
                 main[['method', 'scheme', 'seed', 'noise_setting', 'rmse', 'r2', 'n']].astype({'noise_setting': str})])
g = acc.groupby(['method', 'noise_setting', 'scheme'])
summ = g.agg(rmse_mean=('rmse', 'mean'), rmse_std=('rmse', 'std'), r2_mean=('r2', 'mean'), r2_std=('r2', 'std'),
             n_seeds=('rmse', 'size'), n_test=('n', 'mean')).reset_index()
summ.to_csv(os.path.join(O, 'summary_accuracy.csv'), index=False)
md.append('## Test accuracy (identical test points; mean ± SD over 5 seeds; trained on train+val)\n')
md.append('| method | noise σ [mGal] | random RMSE | random R² | block RMSE | block R² |\n|---|---|---|---|---|---|')
order = ['train-mean', 'kNN-5 (IDW)', 'kNN-20 (IDW)'] + [f'LSC {m}' for m in ['covfit', 'tr4', 'gm2', 'hirvonen']]
for meth in order:
    for ns in sorted(acc[acc.method == meth].noise_setting.unique(), key=str):
        cells = []
        for s in ['random', 'block']:
            x = acc[(acc.method == meth) & (acc.noise_setting == ns) & (acc.scheme == s)]
            cells += [pm(x.rmse), pm(x.r2)]
        md.append(f'| {meth} | {ns} | ' + ' | '.join(cells) + ' |')
md.append('')
if 'nugget' in set(ls.tag):
    nn_ = ls[ls.tag == 'nugget']
    md.append('Empirical nugget SD (co-located <10 m training pairs): ' +
              ', '.join(f"{s}: {pm(nn_[nn_.scheme == s].noise, '{:.3f}')} mGal" for s in ['random', 'block']) + '\n')

# per-seed table for primary
md.append(f'### Per-seed RMSE, primary LSC ({a.primary}) and kNN-5\n')
md.append('| scheme | seed | n_test | train-mean | kNN-5 | LSC σn=0.9 | LSC σn=0.3 |\n|---|---|---|---|---|---|---|')
for s in ['random', 'block']:
    for seed in sorted(acc.seed.unique()):
        def get(meth, ns='–'):
            x = acc[(acc.method == meth) & (acc.scheme == s) & (acc.seed == seed) & (acc.noise_setting == ns)]
            return f'{x.rmse.iloc[0]:.3f}' if len(x) else 'n/a'
        ntest = acc[(acc.scheme == s) & (acc.seed == seed)].n.iloc[0]
        md.append(f'| {s} | {seed} | {ntest:.0f} | {get("train-mean")} | {get("kNN-5 (IDW)")} | '
                  f'{get("LSC " + a.primary, "0.9")} | {get("LSC " + a.primary, "0.3")} |')
md.append('')

# ------------------------------------------------------------------ sigma calibration
md.append('## Formal error σ_LSC vs realised error (mean ± SD over seeds)\n')
md.append('σ_tot = sqrt(σ_LSC² + σ_n²) is the predicted SD of (prediction − observation).\n')
md.append('| scheme | model | σn | mean σ_LSC | RMS σ_tot | RMSE | Pearson r(σ_LSC,|e|) | Spearman | |e|≤σ_tot | |e|≤2σ_tot | SD(e/σ_tot) |\n|---|---|---|---|---|---|---|---|---|---|---|')
for s in ['random', 'block']:
    for m in ['covfit', 'tr4', 'gm2', 'hirvonen']:
        for ns in ['0.9', '0.3', 'nugget']:
            x = main[(main.scheme == s) & (main.model == m) & (main.noise_setting.astype(str) == ns)]
            if len(x) == 0:
                continue
            md.append(f'| {s} | {m} | {ns} | {pm(x.sigma_lsc_mean)} | {pm(x.sigma_tot_rms)} | {pm(x.rmse)} | '
                      f'{pm(x.pearson_sig_abserr)} | {pm(x.spearman_sig_abserr)} | {pm(x.cover_1sig)} | '
                      f'{pm(x.cover_2sig)} | {pm(x.z_std)} |')
md.append('')
md.append(f'### Decile-binned RMSE vs σ_LSC deciles (primary {a.primary}, mean over seeds)\n')
md.append('| scheme | σn | ' + ' | '.join(f'D{i+1}' for i in range(10)) + ' |\n|---|---|' + '---|' * 10)
for s in ['random', 'block']:
    for ns in ['0.9', '0.3']:
        x = main[(main.scheme == s) & (main.model == a.primary) & (main.noise_setting.astype(str) == ns)]
        if len(x) == 0:
            continue
        dr = np.nanmean(np.array([json.loads(v) for v in x.decile_rmse]), axis=0)
        dsg = np.nanmean(np.array([json.loads(v) for v in x.decile_sigtot_rms]), axis=0)
        md.append(f'| {s} | {ns} RMSE | ' + ' | '.join(f'{v:.2f}' for v in dr) + ' |')
        md.append(f'| {s} | {ns} RMS σ_tot | ' + ' | '.join(f'{v:.2f}' for v in dsg) + ' |')
md.append('')

# ------------------------------------------------------------------ error vs distance to nearest training point
edges = [0, 0.1, 0.5, 1, 2, 5, 10, 30, 50, 80, 1e9]
md.append(f'## RMSE vs distance to nearest training point (primary {a.primary}, σn=0.9, all seeds pooled)\n')
md.append('| scheme | ' + ' | '.join(f'{edges[i]:g}–{edges[i+1]:g} km' if edges[i+1] < 1e8 else f'>{edges[i]:g} km'
                                      for i in range(len(edges) - 1)) + ' |\n|---|' + '---|' * (len(edges) - 1))
for s in ['random', 'block']:
    fs = sorted(glob.glob(os.path.join(O, 'lsc', 'main', f'pred_{s}_*_{a.primary}_0.9.npz')))
    if not fs:
        continue
    zz = [np.load(f) for f in fs]
    dn = np.concatenate([z['dist_nn_train_km'] for z in zz]); e = np.concatenate([z['pred'] - z['y'] for z in zz])
    cells = []
    for i in range(len(edges) - 1):
        m = (dn >= edges[i]) & (dn < edges[i + 1])
        cells.append(f'{np.sqrt(np.mean(e[m]**2)):.2f} (n={m.sum()})' if m.sum() else '–')
    md.append(f'| {s} | ' + ' | '.join(cells) + ' |')
md.append('')

# ------------------------------------------------------------------ sensitivity
md.append('## Sensitivity (primary model)\n')
md.append('| run | scheme | σn | k | RMSE | R² | median window radius [km] |\n|---|---|---|---|---|---|---|')
for tag in ['main', 'trainonly', 'k100', 'k200', 'k800']:
    x = ls[(ls.tag == tag) & (ls.model == a.primary)]
    if tag == 'main':
        x = x[x.seed == 42]
    for (s, ns, k), y in x.groupby(['scheme', 'noise_setting', 'k']):
        if tag != 'trainonly' and str(ns) != '0.9':
            continue
        lab = tag if tag != 'main' else 'main (seed 42)'
        md.append(f'| {lab} | {s} | {ns} | {k} | {pm(y.rmse, "{:.3f}")} | {pm(y.r2, "{:.3f}")} | {pm(y.win_radius_med_km, "{:.1f}")} |')
kt = os.path.join(O, 'knn', 'knn_summary_trainonly.csv')
if os.path.exists(kt):
    md.append('\nkNN trained on train only (72 %): ' + '; '.join(
        f"{r.method} {r.scheme}: {r.rmse_mean:.3f}±{r.rmse_std:.3f}" for r in pd.read_csv(kt).itertuples()))
md.append('')

# ------------------------------------------------------------------ timing
md.append('## Full-grid LSC timing\n')
for fn in sorted(glob.glob(os.path.join(O, 'grid', 'timing_*.json'))):
    t = json.load(open(fn))
    md.append(f"- `{os.path.basename(fn)}`: {t['n_nodes_timed']} of {t['n_nodes_total']} nodes, {t['n_data']} data, "
              f"model {t['model']}, σn={t['noise']}, k={t['k']}, worker processes={t['n_jobs']} "
              f"(os.cpu_count={t['cpu_count']}, {t.get('cpu_model', '?')}): prediction wall-clock "
              f"{t['t_predict_s']:.1f} s ({t['ms_per_node_wall']:.3f} ms/node); "
              f"extrapolated full grid {t['t_predict_extrapolated_full_grid_s']/60:.1f} min; covariance table {t['t_table_s']:.1f} s")
md.append('')
open(os.path.join(O, 'report_tables.md'), 'w').write('\n'.join(md))

# ------------------------------------------------------------------ figures
# 1. empirical vs fitted covariance
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
for i, s in enumerate(['random', 'block']):
    f = os.path.join(O, 'cov', f'cov_{s}_42.npz')
    if not os.path.exists(f):
        continue
    z = np.load(f)
    for j, xmax in enumerate([15, 100]):
        ax = axs[i, j]
        m = z['d_emp'] <= xmax
        ax.plot(np.r_[0, z['d_emp'][m]], np.r_[z['C0'], z['c_emp'][m]], 'o', ms=3, color=C['ink'],
                label='empirical (0.5-km bins; d=0: variance)')
        for k, col in [('covfit', C['blue']), ('tr4', C['orange']), ('gm2', C['aqua']), ('hirvonen', C['yellow'])]:
            mg = z['dgrid'] <= xmax
            ax.plot(z['dgrid'][mg], z[f'model_{k}'][mg], '-', lw=1.6, color=col, label=MODEL_NAME[k])
        ax.axhline(0, color=C['gray'], lw=0.8)
        ax.set_xlim(0, xmax)
        ax.set_xlabel('spherical distance [km]')
        ax.set_ylabel('C(ψ) [mGal²]')
        ax.set_title(f'{s} split, seed 42 (0–{xmax} km)', fontsize=9)
axs[0, 1].legend(fontsize=6.5, frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig_covariance_fit.png'), dpi=300)
plt.close(fig)

# 2. RMSE comparison bar chart
bars = [('train-mean', '–', 'mean'), ('kNN-5 (IDW)', '–', 'kNN-5'), ('kNN-20 (IDW)', '–', 'kNN-20'),
        (f'LSC {a.primary}', '0.9', 'LSC σn=0.9'), (f'LSC {a.primary}', '0.3', 'LSC σn=0.3')]
fig, ax = plt.subplots(figsize=(6.6, 3.7))
w = 0.38
for i, s in enumerate(['random', 'block']):
    vals, errs = [], []
    for meth, ns, _ in bars:
        x = acc[(acc.method == meth) & (acc.noise_setting.astype(str) == ns) & (acc.scheme == s)]
        vals.append(x.rmse.mean()); errs.append(x.rmse.std(ddof=1))
    xs = np.arange(len(bars)) + (i - 0.5) * w
    ax.bar(xs, vals, w * 0.92, yerr=errs, color=[C['blue'], C['orange']][i], label=f'{s} split',
           capsize=2, error_kw={'lw': 0.8})
    for xx, v, e_ in zip(xs, vals, errs):
        ax.text(xx, v + (e_ if np.isfinite(e_) else 0) + 0.06, f'{v:.2f}', ha='center', va='bottom', fontsize=7, color=C['ink'])
ax.set_xticks(np.arange(len(bars)))
ax.set_xticklabels([b[2] for b in bars])
ax.set_ylabel('test RMSE [mGal]')
ax.legend(frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
ax.set_ylim(0, 4.8)
ax.grid(axis='x', visible=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig_rmse_comparison.png'), dpi=300)
plt.close(fig)

# 3. sigma calibration (decile plot)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2))
for ax, s in zip(axs, ['random', 'block']):
    for ns, col in [('0.9', C['blue']), ('0.3', C['orange'])]:
        x = main[(main.scheme == s) & (main.model == a.primary) & (main.noise_setting.astype(str) == ns)]
        if len(x) == 0:
            continue
        dr = np.nanmean(np.array([json.loads(v) for v in x.decile_rmse]), axis=0)
        dsg = np.nanmean(np.array([json.loads(v) for v in x.decile_sigtot_rms]), axis=0)
        ax.plot(dsg, dr, 'o-', ms=4, lw=1.6, color=col, label=f'σn = {ns} mGal')
    lim = ax.get_xlim()[1], ax.get_ylim()[1]
    mx = max(lim)
    ax.plot([0, mx], [0, mx], color=C['gray'], lw=0.8, ls='--', label='1:1')
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel('RMS predicted σ_tot per σ_LSC decile [mGal]')
    ax.set_ylabel('realised RMSE per decile [mGal]')
    ax.set_title(f'{s} split ({a.primary})', fontsize=9)
    ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig_sigma_calibration.png'), dpi=300)
plt.close(fig)

# 4. grid map (if produced)
gf = sorted(glob.glob(os.path.join(O, 'grid', 'lsc_grid_*.npz')))
if gf:
    z = np.load(gf[0])
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0))
    ext = [z['lons'].min(), z['lons'].max(), z['lats'].min(), z['lats'].max()]
    for ax, key, lab, cmap in [(axs[0], 'res_pred', 'LSC residual anomaly [mGal]', 'viridis'),
                               (axs[1], 'sigma_lsc', 'σ_LSC [mGal]', 'magma_r')]:
        im = ax.imshow(z[key], origin='lower', extent=ext, cmap=cmap, aspect='auto')
        fig.colorbar(im, ax=ax, label=lab)
        ax.set_xlabel('longitude [°]'); ax.set_ylabel('latitude [°]')
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_lsc_grid.png'), dpi=200)
    plt.close(fig)
print('\n'.join(md))
