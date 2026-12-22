"""Distance study, step 2: combine CNN + baseline per-point predictions, bin RMSE by the
distance to the nearest TRAINING point, cluster-bootstrap CIs, tables and figure.

CNN layout (--cnn-root):
  dist_b<B>/<cfg>/seed_<s>/Uniform_Weights/{predictions.npz,split_indices.npz,metrics_row.csv}
  random/<cfg>/seed_<s>/...
For every CNN run we ASSERT that its train/val/test index sets equal those in splits/ for that split, that
predictions.npz idx_test equals split_indices idx_test, and that y_true equals res_g[idx_test].
Diverged runs are kept (flag reported).

Usage: python 02_combine.py --sample sample.csv --cnn-root DIR --out DIR [--suffix ''|'_trval'] [--nboot 2000]
"""
import argparse, os, sys, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import DATA, RESULTS  # noqa: E402
from lsc_lib import load_clean_sample, load_split  # noqa: E402
from common.spatial_split import block_ids  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--sample', default=str(DATA / 'sample.csv'))
ap.add_argument('--cnn-root', default=str(RESULTS / 'cnn'), help='root of the CNN result tree')
ap.add_argument('--out', default=str(RESULTS / 'baselines' / 'distance'))
ap.add_argument('--blocks', default='0.1,0.25,0.5,1.0')
ap.add_argument('--seeds', default='42,123,456,789,2024')
ap.add_argument('--configs', default='A_pos_only,B_dem,E_all')
ap.add_argument('--suffix', default='', help="'' = baselines trained on train only; '_trval' = train+val")
ap.add_argument('--edges', default='0,2,4,6,10,15,25,40,1e9')
ap.add_argument('--min-n', type=int, default=500)
ap.add_argument('--nboot', type=int, default=2000)
ap.add_argument('--random-cell-deg', type=float, default=0.25, help='bootstrap cluster size for the random split')
a = ap.parse_args()
O = a.out
FIG = os.path.join(O, 'figs')
os.makedirs(FIG, exist_ok=True)
d = load_clean_sample(a.sample)
lon, lat, Y = d.longitude.values, d.latitude.values, d.res_g.values
seeds = list(map(int, a.seeds.split(',')))
cfgs = a.configs.split(',')
log = []


def P(*s):
    msg = ' '.join(str(x) for x in s)
    print(msg, flush=True)
    log.append(msg)


def find_run(base, cfg, seed):
    f = os.path.join(base, cfg, f'seed_{seed}', 'Uniform_Weights')
    return f if os.path.exists(os.path.join(f, 'predictions.npz')) and os.path.exists(os.path.join(f, 'split_indices.npz')) else None


def load_cnn(run, sp):
    pr = np.load(os.path.join(run, 'predictions.npz'))
    si = np.load(os.path.join(run, 'split_indices.npz'))
    for k in ('train', 'val', 'test'):
        assert np.array_equal(np.sort(si[f'idx_{k}']), np.sort(sp[k])), f'{run}: idx_{k} differs from splits/'
    assert np.array_equal(pr['idx_test'], si['idx_test']), f'{run}: predictions idx_test != split_indices idx_test'
    assert np.allclose(pr['y_true'], Y[pr['idx_test']], atol=1e-6), f'{run}: y_true != res_g[idx_test]'
    div = None
    mr = os.path.join(run, 'metrics_row.csv')
    if os.path.exists(mr):
        r = pd.read_csv(mr).iloc[0]
        div = (bool(r.get('diverged')), str(r.get('diverge_reason', '')), float(r.get('rmse', np.nan)))
    return pr['idx_test'], pr['y_pred'].astype(float), div


rows, status = [], []
split_list = [('block', float(B)) for B in a.blocks.split(',')] + [('random', None)]
for scheme, B in split_list:
    for seed in seeds:
        name = f'b{B:g}' if scheme == 'block' else 'random'
        f = os.path.join(O, 'preds', f'{name}_s{seed}{a.suffix}.npz')
        if not os.path.exists(f):
            P(f'MISSING baseline predictions {f}')
            continue
        z = np.load(f)
        te = z['test_idx']
        sp = load_split(f'dist_b{B}' if scheme == 'block' else 'random', seed)
        assert np.array_equal(te, sp['test'])
        df = pd.DataFrame({'split': name, 'scheme': scheme, 'B': B if B else np.nan, 'seed': seed, 'idx': te,
                           'd_km': z['d_train_km'], 'y': z['y']})
        cell = B if scheme == 'block' else a.random_cell_deg
        df['cluster'] = [f'{name}|{seed}|{c}' for c in block_ids(lon[te], lat[te], cell)]
        for m in ['train_mean', 'knn5', 'knn20', 'lsc_0.9', 'lsc_0.3']:
            if m in z.files:
                df[m] = z[m]
        pos = pd.Series(np.arange(len(te)), index=te)
        cnn_sets = ([(f'dist_b{B:g}', c, c) for c in cfgs] if scheme == 'block'
                    else [('random', c, c) for c in cfgs])
        for sub, cfg, col in cnn_sets:
            cands = [os.path.join(a.cnn_root, sub)] + ([os.path.join(a.cnn_root, f'dist_b{B}')] if scheme == 'block' else [])
            run = next((r for r in (find_run(c, cfg, seed) for c in cands) if r), None)
            if run is None:
                status.append({'split': name, 'seed': seed, 'config': col, 'status': 'missing'})
                continue
            idx, yp, div = load_cnn(run, sp)
            v = np.full(len(te), np.nan)
            v[pos[idx].values] = yp
            df['cnn_' + col] = v
            status.append({'split': name, 'seed': seed, 'config': col, 'status': 'ok', 'run': run,
                           'diverged': div[0] if div else None, 'reason': div[1] if div else None,
                           'rmse_reported': div[2] if div else None,
                           'rmse_recomputed': float(np.sqrt(np.mean((yp - Y[idx]) ** 2)))})
        rows.append(df)
pts = pd.concat(rows, ignore_index=True)
st = pd.DataFrame(status)
st.to_csv(os.path.join(O, f'cnn_run_status{a.suffix}.csv'), index=False)
pts.to_csv(os.path.join(O, f'points{a.suffix}.csv.gz'), index=False)
P('CNN runs found:', int((st.status == 'ok').sum()) if len(st) else 0, '/', len(st), '; missing:',
  st[st.status == 'missing'][['split', 'seed', 'config']].values.tolist() if len(st) else [])

METHODS = [('train_mean', 'training mean'), ('knn5', 'kNN-5 (IDW)'), ('knn20', 'kNN-20 (IDW)'),
           ('lsc_0.9', 'LSC σn=0.9'), ('lsc_0.3', 'LSC σn=0.3'),
           ('cnn_A_pos_only', 'CNN A_pos_only'), ('cnn_B_dem', 'CNN B_dem'), ('cnn_E_all', 'CNN E_all')]
METHODS = [(m, l) for m, l in METHODS if m in pts and pts[m].notna().any()]


def make_bins(dv, edges, min_n):
    e = list(edges)
    while True:
        cnt = np.histogram(dv, bins=e)[0]
        bad = [i for i, c in enumerate(cnt) if c < min_n]
        if not bad or len(e) <= 2:
            return e
        i = bad[-1]
        if i == len(cnt) - 1:
            e.pop(-2)        # merge last bin into previous
        else:
            e.pop(i + 1)     # merge bin i with the next one


def binned(sub, methods, edges, nboot, rng):
    """RMSE, bias, ratio to train-mean per bin with cluster-bootstrap 95 % CI."""
    out = []
    for i in range(len(edges) - 1):
        b = sub[(sub.d_km >= edges[i]) & (sub.d_km < edges[i + 1])]
        if len(b) == 0:
            continue
        cl, inv = np.unique(b.cluster.values, return_inverse=True)
        ncl = len(cl)
        cnt = np.bincount(inv, minlength=ncl).astype(float)
        draws = rng.integers(0, ncl, size=(nboot, ncl))
        W = np.zeros((nboot, ncl))
        for r in range(nboot):
            W[r] = np.bincount(draws[r], minlength=ncl)
        n_b = W @ cnt
        sse_ref = np.bincount(inv, weights=(b.train_mean - b.y).values ** 2, minlength=ncl)
        rm_ref_b = np.sqrt(W @ sse_ref / n_b)
        rec = {'bin': f'{edges[i]:g}–{edges[i+1]:g}' if edges[i + 1] < 1e8 else f'>{edges[i]:g}',
               'lo': edges[i], 'hi': edges[i + 1], 'n': len(b), 'n_clusters': ncl, 'd_median': float(b.d_km.median())}
        for m, _ in methods:
            e = (b[m] - b.y).values
            sse = np.bincount(inv, weights=e ** 2, minlength=ncl)
            se = np.bincount(inv, weights=e, minlength=ncl)
            rmse = np.sqrt(sse.sum() / cnt.sum())
            rb = np.sqrt(W @ sse / n_b)
            ratio_b = rb / rm_ref_b
            rec.update({f'{m}_rmse': rmse, f'{m}_lo': np.percentile(rb, 2.5), f'{m}_hi': np.percentile(rb, 97.5),
                        f'{m}_bias': se.sum() / cnt.sum(),
                        f'{m}_ratio': rmse / np.sqrt(sse_ref.sum() / cnt.sum()),
                        f'{m}_ratio_lo': np.percentile(ratio_b, 2.5), f'{m}_ratio_hi': np.percentile(ratio_b, 97.5)})
        out.append(rec)
    return pd.DataFrame(out)


rng = np.random.default_rng(0)
edges0 = [float(x) for x in a.edges.split(',')]
md = [f'# Distance study tables (baselines trained on {"train+val" if a.suffix else "train only"})\n']
md.append('CNN run status: ' + (st.groupby('status').size().to_dict().__repr__() if len(st) else 'none'))
if len(st) and (st.status == 'missing').any():
    md.append('Missing CNN runs: ' + ', '.join(f'{r.split}/s{r.seed}/{r.config}' for r in st[st.status == 'missing'].itertuples()))
if len(st) and 'diverged' in st:
    dv = st[st.diverged == True]
    md.append(f'Runs flagged diverged by the training criteria (KEPT): {len(dv)} — ' +
              ', '.join(f'{r.split}/s{r.seed}/{r.config} ({r.reason})' for r in dv.itertuples()))
md.append('')

results = {}
for pool, sel in [('block_pooled', pts.scheme == 'block'), ('random', pts.scheme == 'random'), ('all_pooled', pts.index >= 0)]:
    # methods with a prediction for (essentially) every point of this pool; others are reported in the per-split table
    meths = [(m, l) for m, l in METHODS if pts.loc[sel, m].notna().mean() > 0.999]
    # common subset: points where every method in this pool has a prediction
    sub = pts[sel].dropna(subset=[m for m, _ in meths])
    dropped = int(sel.sum() - len(sub))
    edges = make_bins(sub.d_km.values, edges0, a.min_n)
    tb = binned(sub, meths, edges, a.nboot, rng)
    tb.to_csv(os.path.join(O, f'binned_{pool}{a.suffix}.csv'), index=False)
    results[pool] = (tb, meths)
    md.append(f'## {pool}: RMSE [mGal] per distance bin (95 % cluster-bootstrap CI)\n')
    md.append(f'Points: {len(sub)} (dropped {dropped} without a prediction from every method); '
              f'splits: {sorted(sub.split.unique())}; seeds: {sorted(sub.seed.unique())}\n')
    md.append('| d to nearest train [km] | n | median d | ' + ' | '.join(l for _, l in meths) + ' |')
    md.append('|---|---|---|' + '---|' * len(meths))
    for _, r in tb.iterrows():
        md.append(f"| {r['bin']} | {r['n']} | {r['d_median']:.1f} | " + ' | '.join(
            f"{r[f'{m}_rmse']:.2f} [{r[f'{m}_lo']:.2f}, {r[f'{m}_hi']:.2f}]" for m, _ in meths) + ' |')
    md.append('\n**Skill ratio RMSE_method / RMSE_train-mean (95 % CI)**\n')
    md.append('| bin | ' + ' | '.join(l for m, l in meths if m != 'train_mean') + ' |')
    md.append('|---|' + '---|' * (len(meths) - 1))
    for _, r in tb.iterrows():
        md.append(f"| {r['bin']} | " + ' | '.join(f"{r[f'{m}_ratio']:.2f} [{r[f'{m}_ratio_lo']:.2f}, {r[f'{m}_ratio_hi']:.2f}]"
                                                for m, _ in meths if m != 'train_mean') + ' |')
    md.append('\n**Mean bias (prediction − observation) [mGal]**\n')
    md.append('| bin | ' + ' | '.join(l for _, l in meths) + ' |')
    md.append('|---|' + '---|' * len(meths))
    for _, r in tb.iterrows():
        md.append(f"| {r['bin']} | " + ' | '.join(f"{r[f'{m}_bias']:+.2f}" for m, _ in meths) + ' |')
    md.append('')

# overall RMSE per split type and seed (unbinned), all available methods
ov = []
for (split, seed), g in pts.groupby(['split', 'seed']):
    r = {'split': split, 'seed': seed, 'n_test': len(g), 'd_median_km': g.d_km.median()}
    for m, _ in METHODS:
        if g[m].notna().all():
            r[m + '_predsd'] = float(g[m].std())
            r[m + '_corr'] = float(np.corrcoef(g[m], g.y)[0, 1])
    for m, _ in METHODS:
        if g[m].notna().all():
            r[m] = float(np.sqrt(np.mean((g[m] - g.y) ** 2)))
    ov.append(r)
ov = pd.DataFrame(ov)
ov.to_csv(os.path.join(O, f'overall_per_split{a.suffix}.csv'), index=False)
md.append('## Overall test RMSE per split (mean over seeds; unbinned)\n')
cols = [m for m, _ in METHODS if m in ov]
md.append('| split | median d [km] | ' + ' | '.join(dict(METHODS)[m] for m in cols) + ' |')
md.append('|---|---|' + '---|' * len(cols))
for split, g in ov.groupby('split', sort=False):
    md.append(f'| {split} | {g.d_median_km.mean():.1f} | ' + ' | '.join(
        (f'{g[m].mean():.2f} ± {g[m].std(ddof=1):.2f}' if g[m].notna().sum() > 1 else (f'{g[m].mean():.2f}' if g[m].notna().any() else '–'))
        for m in cols) + ' |')
md.append('')
md.append('## Prediction spread SD(pred) [mGal] and corr(pred, obs), mean over seeds (SD of observations ≈ 3.1)\n')
md.append('| split | ' + ' | '.join(dict(METHODS)[m] for m in cols) + ' |')
md.append('|---|' + '---|' * len(cols))
for split, g in ov.groupby('split', sort=False):
    md.append(f'| {split} | ' + ' | '.join((f"{g[m + '_predsd'].mean():.2f} / {g[m + '_corr'].mean():.2f}" if m + '_predsd' in g and g[m + '_predsd'].notna().any() else '–') for m in cols) + ' |')
md.append('')
if len(st) and (st.status == 'ok').any():
    md.append('## CNN runs (reported vs recomputed RMSE, divergence flag)\n')
    md.append('| split | seed | config | diverged | reason | RMSE reported | RMSE recomputed |\n|---|---|---|---|---|---|---|')
    for r in st[st.status == 'ok'].itertuples():
        md.append(f'| {r.split} | {r.seed} | {r.config} | {r.diverged} | {r.reason if r.reason and r.reason != "nan" else ""} | '
                  f'{r.rmse_reported:.3f} | {r.rmse_recomputed:.3f} |')
open(os.path.join(O, f'tables{a.suffix}.md'), 'w').write('\n'.join(log + [''] + md))

# ---------------------------------------------------------------- figure
COL = {'train_mean': '#6b6b66', 'knn5': '#eda100', 'knn20': '#c98500', 'lsc_0.9': '#2a78d6', 'lsc_0.3': '#86b6ef',
       'cnn_A_pos_only': '#e87ba4', 'cnn_B_dem': '#eb6834', 'cnn_E_all': '#1baf7a'}
LS = {'knn20': '--', 'lsc_0.3': '--', 'cnn_A_pos_only': ':'}
tb, meths = results['block_pooled']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e4e4e0', 'grid.linewidth': 0.6})
fig, axs = plt.subplots(1, 3, figsize=(10.0, 3.9))
handles = {}


def draw(ax, t, ms, key):
    x = t.d_median.values
    for m, l in ms:
        if m not in COL or (key == 'ratio' and m == 'train_mean'):
            continue
        c = COL[m]
        y, lo, hi = (t[f'{m}_rmse'], t[f'{m}_lo'], t[f'{m}_hi']) if key == 'rmse' else \
                    (t[f'{m}_ratio'], t[f'{m}_ratio_lo'], t[f'{m}_ratio_hi'])
        h, = ax.plot(x, y, ls=LS.get(m, '-'), marker='o', ms=3.5, lw=1.6, color=c, label=l)
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        handles[l] = h


draw(axs[0], tb, meths, 'rmse')
draw(axs[1], tb, meths, 'ratio')
if 'random' in results:
    draw(axs[2], *results['random'], 'ratio')
for ax in axs[1:]:
    ax.axhline(1, color='#6b6b66', lw=1)
for ax in axs:
    ax.set_xscale('log')
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50'])
    ax.set_xlabel('distance to nearest training point [km]')
    for xv, t_ in [(3.2, 'ξ'), (9.6, '3ξ')]:
        ax.axvline(xv, color='#999999', lw=0.8, ls=':')
        ax.text(xv, 0.02, t_, transform=ax.get_xaxis_transform(), fontsize=7, ha='center', color='#555555')
axs[0].set_ylabel('test RMSE [mGal]')
axs[1].set_ylabel('RMSE / RMSE(training mean)')
axs[0].set_title('(a) blocked splits B=0.1–1.0°, 5 seeds: RMSE', fontsize=9)
axs[1].set_title('(b) blocked splits: skill vs training mean', fontsize=9)
axs[2].set_title('(c) random split, 5 seeds: skill vs training mean', fontsize=9)
axs[2].set_xlim(0.3, 12)
fig.legend(list(handles.values()), list(handles.keys()), loc='lower center', ncol=5, fontsize=7.5, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1))
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(O, f'fig_rmse_vs_distance{a.suffix}.{ext}'), dpi=300)
plt.close(fig)
P('wrote', os.path.join(O, f'tables{a.suffix}.md'))
