#!/usr/bin/env python3
"""Fig. 7 - MC-Dropout uncertainty (v2 labels, tau fitted on validation) + LSC formal-error comparison.

(a) sigma map on the 576k grid: random_paper/B_dem/seed_42 mc_grid.npz (job 233456) - if not yet present,
    the panel is drawn as a labelled placeholder and README flags it.
(b) sigma vs terrain roughness (std of the 30" DEM in a 0.6 deg window; north-up DEM flipped to south-first)
(c) sigma vs |error|  (test points of the same model)
(d,e) binned RMSE vs sigma deciles: raw sigma and calibrated sigma' = tau_val * sigma, pooled over 5 seeds
    (each seed with its own tau_val), random (d) and blocked (e) splits; LSC: sigma_tot = sqrt(sigma_lsc^2 + sigma_n^2).
Also performs an independent orientation check of the roughness raster.
"""
from pathlib import Path
import os
import json
import numpy as np
try:
    import tifffile
except ImportError:
    tifffile = None
from scipy.ndimage import uniform_filter
from scipy import stats
from matplotlib.colors import LogNorm
from figstyle import plt, C, DOUBLE, panel, save, geo_axes, ROOT, stats_dict
from inputs import DATA, RESULTS, GRID, SAMPLE, COVARIANCE, DISTANCE, CNN_RANDOM, CNN_BLOCK, BASELINES
from figstyle import FIG

R = str(RESULTS / 'cnn')
LSC = str(BASELINES / 'lsc/main')
SEEDS = [42, 123, 456, 789, 2024]
MAIN = os.path.join(R, 'random/B_dem/seed_42/Uniform_Weights/mc_dropout')
out = {}

# ------------------------------------------------ roughness orientation check (independent)
te = np.load(os.path.join(MAIN, 'mc_test.npz'))
if tifffile is not None:
    with tifffile.TiffFile(DATA / 'terrain/Terrain.tiff') as t:
        dem = t.pages[0].asarray()[::10, ::10].astype(np.float64)    # 3" -> 30"
    chk = {}
    for name, D in [('north_first_as_stored', dem), ('flipud_south_first', np.flipud(dem))]:
        i = np.floor((te['longitude'] + 112) * 120).astype(int)
        j = np.floor((te['latitude'] - 33) * 120).astype(int)
        r = np.sqrt(np.maximum(uniform_filter(D * D, 72, mode='nearest') - uniform_filter(D, 72, mode='nearest') ** 2, 0))
        chk[name] = dict(corr_centre_dem_vs_station_height=float(np.corrcoef(D[j, i], te['height'])[0, 1]),
                         max_abs_diff_vs_npz_roughness=float(np.abs(r[j, i] - te['roughness']).max()))
    out['roughness_orientation_check'] = chk
    print(json.dumps(chk, indent=1))


def load_cnn(split, cfg):
    P = []
    for s in SEEDS:
        d = os.path.join(R, split, cfg, f'seed_{s}', 'Uniform_Weights', 'mc_dropout')
        z = np.load(os.path.join(d, 'mc_test.npz'))
        tau = json.load(open(os.path.join(d, 'calibration_val_pred_sigma', 'tau_report.json')))['tau_val']
        P.append(dict(err=z['pred_mean'] - z['y_true'], sig=z['pred_sigma'].astype(float), tau=tau))
    return P


def load_lsc(scheme):
    P = []
    for s in SEEDS:
        z = np.load(os.path.join(LSC, f'pred_{scheme}_{s}_covfit_0.9.npz'))
        P.append(dict(err=z['pred'] - z['y'], sig=np.sqrt(z['sigma_lsc'] ** 2 + 0.9 ** 2), tau=1.0))
    return P


def binned(P, cal, nb=10):
    """Decile bins of sigma formed WITHIN each seed (each seed has its own sigma scale / tau_val);
    bin mean sigma averaged and bin MSE averaged over seeds (RMSE = sqrt of the mean MSE).
    Coverages are pooled over all test points of all seeds."""
    XS, MS = [], []
    for p in P:
        e, s = p['err'], p['sig'] * (p['tau'] if cal else 1.0)
        q = np.quantile(s, np.linspace(0, 1, nb + 1))
        b = np.clip(np.searchsorted(q, s, side='right') - 1, 0, nb - 1)
        XS.append([s[b == k].mean() for k in range(nb)])
        MS.append([np.mean(e[b == k] ** 2) for k in range(nb)])
    xs, ys = np.mean(XS, 0), np.sqrt(np.mean(MS, 0))
    e = np.concatenate([p['err'] for p in P])
    s = np.concatenate([p['sig'] * (p['tau'] if cal else 1.0) for p in P])
    cov68 = float(np.mean(np.abs(e) <= s))
    cov95 = float(np.mean(np.abs(e) <= 1.96 * s))
    return xs, ys, dict(sigma_mean=float(s.mean()), rmse=float(np.sqrt(np.mean(e ** 2))), coverage_1sigma=cov68,
                        coverage_1p96sigma=cov95, n=int(len(e)), bin_sigma=xs.round(3).tolist(), bin_rmse=ys.round(3).tolist())


fig = plt.figure(figsize=(DOUBLE, 4.75))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.38, wspace=0.42)
# ---------------- (a) map
ax = fig.add_subplot(gs[0, :2])
ax_a = ax
gpath = os.path.join(MAIN, 'mc_grid.npz')
if os.path.exists(gpath):
    g = np.load(gpath)
    sh = tuple(g['grid_shape'])
    S = g['pred_sigma'].reshape(sh)
    tau42 = json.load(open(os.path.join(MAIN, 'calibration_val_pred_sigma/tau_report.json')))['tau_val']
    ext = [g['lon_vals'][0], g['lon_vals'][-1] + 1 / 120, g['lat_vals'][0], g['lat_vals'][-1] + 1 / 120]
    im = ax.imshow(S * tau42, origin='lower', extent=ext, cmap='viridis', interpolation='nearest', aspect='auto',
                   vmin=np.percentile(S * tau42, 0.5), vmax=np.percentile(S * tau42, 99.5))
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label(r"Calibrated $\sigma' = \tau_{val}\,\sigma$ (mGal)")
    out['grid_sigma_raw'] = stats_dict(S)
    out['grid_sigma_cal'] = stats_dict(S * tau42)
    out['grid_tau_val'] = tau42
    out['grid_pearson_sigma_roughness'] = float(stats.pearsonr(g['pred_sigma'], g['roughness'])[0])
    ax.text(0.98, 0.96, f"min {(S*tau42).min():.2f}, max {(S*tau42).max():.2f}\nmean {(S*tau42).mean():.2f} mGal",
            transform=ax.transAxes, ha='right', va='top', fontsize=6.5, color='black',
            bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.8))
else:
    ax.text(0.5, 0.5, 'σ grid pending\n(job 233456, mc_grid.npz not yet written)', transform=ax.transAxes,
            ha='center', va='center', fontsize=8, color='0.4')
    out['grid_sigma'] = 'PENDING'
geo_axes(ax)
ax.set_aspect('auto')   # fill the width of the (c)+(d) columns
panel(ax, 'a', x=-0.08)

# ---------------- (b) sigma vs roughness, (c) sigma vs |error|  (main model, test points)
tj = json.load(open(os.path.join(MAIN, 'calibration_val_pred_sigma/tau_report.json')))
tau = tj['tau_val']
sig = te['pred_sigma'] * tau
err = np.abs(te['pred_mean'] - te['y_true'])
for k, (xv, xl, yv, yl, key) in enumerate([
        (te['roughness'], 'Terrain roughness (m)', sig, r"$\sigma'$ (mGal)", 'b'),
        (sig, r"$\sigma'$ (mGal)", err, '|error| (mGal)', 'c')]):
    ax = fig.add_subplot(gs[0, 2]) if key == 'b' else fig.add_subplot(gs[1, 0])
    if key == 'c':
        ax_c = ax
    hb = ax.hexbin(xv, yv, gridsize=40, mincnt=1, cmap='Greys', norm=LogNorm(), linewidths=0.1)
    q = np.quantile(xv, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(q, xv, side='right') - 1, 0, 9)
    xm = [xv[b == i].mean() for i in range(10)]
    ym = [np.median(yv[b == i]) for i in range(10)]
    ax.plot(xm, ym, 'o-', color=C['lsc'], ms=3, lw=1.2, label='decile median')
    if key == 'c':
        yr = [np.sqrt(np.mean(yv[b == i] ** 2)) for i in range(10)]
        ax.plot(xm, yr, 's--', color=C['knn'], ms=3, lw=1.0, label='decile RMSE')
        ax.plot([0, xv.max()], [0, xv.max()], ':', color='0.4', lw=0.8, label='1:1')
        ax.set_ylim(0, 1.15 * np.percentile(yv, 99.5))
    r_p = stats.pearsonr(xv, yv)[0]
    r_s = stats.spearmanr(xv, yv)[0]
    txt_r = f'r = {r_p:.2f}, ρ = {r_s:.2f}' if key == 'b' else f'r = {r_p:.2f}\nρ = {r_s:.2f}'
    ax.text(0.04 if key == 'b' else 0.96, 0.96, txt_r,
            transform=ax.transAxes, ha='left' if key == 'b' else 'right', va='top',
            fontsize=6.5, color='0.15')
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.legend(loc='lower right' if key == 'b' else 'upper left', fontsize=5.5, handlelength=1.6)
    if key == 'b':
        cb = fig.colorbar(hb, ax=ax, pad=0.02)
        cb.set_label('Points per hexagon (count)', fontsize=6.5)
        cb.ax.tick_params(labelsize=6)

    panel(ax, key, x=-0.12)
    out[f'panel_{key}'] = dict(pearson=float(r_p), spearman=float(r_s), n=int(len(xv)))
out['main_model'] = dict(tau_val=tau, test_rmse=float(np.sqrt(np.mean(err ** 2))), sigma_raw_mean=float(te['pred_sigma'].mean()),
                         sigma_cal_mean=float(sig.mean()), coverage_68_cal=tj['test_tau_val']['coverage_68'],
                         coverage_95_cal=tj['test_tau_val']['coverage_95'])

# ---------------- (d,e) binned RMSE vs sigma deciles
for k, (split, scheme, key) in enumerate([('random', 'random', 'd'), ('block', 'block', 'e')]):
    ax = fig.add_subplot(gs[1, 1 + k])
    res = {}
    mx = 0
    cfg_lab = {'B_dem': 'B (DEM)', 'E_all': 'E (all)'}
    for cfg, col, mk in [('B_dem', C['B'], 'D'), ('E_all', C['E'], 'P')]:
        P = load_cnn(split, cfg)
        for cal in (False, True):
            xs, ys, st = binned(P, cal)
            ax.plot(xs, ys, ('-' if cal else '--'), marker=mk, ms=3, color=col, lw=1.1 if cal else 0.8,
                    mfc=col if cal else 'none', label=f'CNN {cfg_lab[cfg]} ' + ("σ′=τσ" if cal else 'σ raw'))
            res[f'{cfg}_{"cal" if cal else "raw"}'] = st
            mx = max(mx, xs.max(), ys.max())
        res[f'{cfg}_tau_val_per_seed'] = [p['tau'] for p in P]
    xs, ys, st = binned(load_lsc(scheme), False)
    ax.plot(xs, ys, '-', marker='o', ms=3, color=C['lsc'], lw=1.1, label=r'LSC $\sigma_{tot}$ (formal)')
    res['LSC_formal'] = st
    mx = max(mx, xs.max(), ys.max())
    ax.plot([0, mx * 1.05], [0, mx * 1.05], ':', color='0.4', lw=0.8, label='1:1')
    ax.set_xlim(0, mx * 1.05)
    ax.set_ylim(0, mx * 1.05)
    ax.set_xlabel('Mean σ in decile bin (mGal)')
    ax.set_ylabel('RMSE in bin (mGal)')
    if key == 'e':
        ax.legend(loc='lower right', fontsize=5.8, handlelength=2.0, frameon=True,
                  facecolor='white', edgecolor='0.8', framealpha=0.7)
    panel(ax, key, x=-0.12)
    out[f'panel_{key}_{scheme}'] = res
# (a) spans the full width of the (c)+(d) columns (map stretched horizontally, aspect='auto'); put the
# '(a)' label at the same figure x as '(c)'
pa, pc = ax_a.get_position(), ax_c.get_position()
lab_a = [t for t in ax_a.texts if t.get_text() == '(a)'][0]
lab_a.set_x((pc.x0 - 0.12 * pc.width - pa.x0) / pa.width)
save(fig, 'fig7_mc_dropout_uncertainty')
json.dump(out, open(str(FIG / 'fig7_stats.json'), 'w'), indent=1)
for kk in ['panel_d_random', 'panel_e_block']:
    for m, v in out[kk].items():
        if isinstance(v, dict):
            print(kk, m, {x: round(v[x], 3) for x in ['sigma_mean', 'rmse', 'coverage_1sigma', 'coverage_1p96sigma']})
