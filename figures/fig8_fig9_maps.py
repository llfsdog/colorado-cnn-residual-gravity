#!/usr/bin/env python3
"""Fig. 8 (LSC residual, LSC formal error, CNN B_dem - LSC) and Fig. 9 (restored gravity disturbance).

All grids on the canonical exact-30" nodes (lat 35 + i/120, lon -110 + j/120; cell-corner registered).
imshow extent uses node +- 15" (pixel-centred display of node values).
"""
from pathlib import Path
import os
import sys
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from figstyle import plt, DOUBLE, panel, save, geo_axes, ROOT, stats_dict
from inputs import DATA, RESULTS, GRID, SAMPLE, COVARIANCE, DISTANCE, CNN_RANDOM, CNN_BLOCK, BASELINES
from figstyle import FIG

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from spatial_split import load_clean_sample  # noqa: E402

D = str(GRID)
SAMPLE = str(SAMPLE)
CNN_GRID = str(CNN_RANDOM / 'B_dem/seed_42/Uniform_Weights/mc_dropout/mc_grid.npz')
L = np.load(os.path.join(D, 'lsc_nodes_alldata.npz'))  # final product: LSC from all 57,114 stations
lat, lon = L['lat'], L['lon']
res, sig = L['res_pred'].astype(float), L['sigma_lsc'].astype(float)
EXT = [lon[0] - 1 / 240, lon[-1] + 1 / 240, lat[0] - 1 / 240, lat[-1] + 1 / 240]
LON, LAT = np.meshgrid(lon, lat)
out = {}


def sd(a):
    s = stats_dict(a)
    s['rms'] = float(np.sqrt(np.nanmean(np.asarray(a, float) ** 2)))
    return s


# consistency with the out_v2 LSC grid (linspace nodes), bilinearly interpolated to our nodes
o = np.load(BASELINES / 'grid/lsc_grid_covfit_0.9_k400_j24.npz')
fo = RegularGridInterpolator((o['lats'], o['lons']), o['res_pred'].astype(float))
out['lsc_outv2_interp_minus_nodes'] = sd(fo(np.column_stack([LAT.ravel(), LON.ravel()])).reshape(LAT.shape) - res)

st = load_clean_sample(SAMPLE)


def mapax(fig, pos, F, cmap, label, letter, norm=None, vmin=None, vmax=None, stations=False, left=True, extend='neither'):
    ax = fig.add_subplot(pos)
    im = ax.imshow(F, origin='lower', extent=EXT, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, interpolation='nearest',
                   rasterized=True)
    if stations:
        ax.scatter(st.longitude, st.latitude, s=0.006, c='k', alpha=0.18, lw=0, rasterized=True)
    geo_axes(ax, left=left, xt=[-109, -106, -103])
    cb = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.10, fraction=0.05, aspect=30, extend=extend)
    cb.set_label(label)
    cb.ax.tick_params(labelsize=6.5)
    s = stats_dict(F)
    ax.text(0.98, 0.96, f'min {s["min"]:.2f}, max {s["max"]:.2f}\nmean {s["mean"]:.2f}, std {s["std"]:.2f} mGal',
            transform=ax.transAxes, ha='right', va='top', fontsize=5.5, color='black',
            bbox=dict(fc='white', ec='none', alpha=0.78, pad=1.5), zorder=6)
    panel(ax, letter, x=0.0, y=1.02)
    ax.texts[-1].set_ha('left')
    return ax, s


# ------------------------------------------------------------------ Fig. 8
fig = plt.figure(figsize=(DOUBLE, 2.75))
gs = fig.add_gridspec(1, 3, wspace=0.12)
_, out['fig8a_res_lsc'] = mapax(fig, gs[0], res, 'viridis', 'LSC residual gravity (mGal)', 'a', stations=True,
                                vmin=np.percentile(res, 0.5), vmax=np.percentile(res, 99.5), extend='both')
_, out['fig8b_sigma_lsc'] = mapax(fig, gs[1], sig, 'cividis', r'LSC formal error $\sigma_{LSC}$ (mGal)', 'b', left=False)
if os.path.exists(CNN_GRID):
    g = np.load(CNN_GRID)
    assert np.allclose(g['lat_vals'], lat, atol=1e-9) and np.allclose(g['lon_vals'], lon, atol=1e-9)
    cnn = g['pred_mean'].reshape(tuple(g['grid_shape'])).astype(float)
    diff = cnn - res
    v = np.percentile(np.abs(diff), 99.5)
    _, out['fig8c_cnn_minus_lsc'] = mapax(fig, gs[2], diff, 'RdBu_r', 'CNN B_dem − LSC (mGal)', 'c', vmin=-v, vmax=v,
                                          left=False, extend='both')
    out['fig8c_cnn_minus_lsc']['rms'] = float(np.sqrt(np.mean(diff ** 2)))
    out['cnn_grid'] = sd(cnn)
    np.savez_compressed(os.path.join(D, 'cnn_bdem_s42_nodes.npz'), lat=lat, lon=lon, pred_mean=cnn.astype(np.float32),
                        pred_sigma=g['pred_sigma'].reshape(cnn.shape).astype(np.float32))
else:
    ax = fig.add_subplot(gs[2])
    geo_axes(ax, left=False, xt=[-109, -106, -103])
    ax.text(0.5, 0.5, 'CNN grid pending\n(job 233456)', transform=ax.transAxes, ha='center', va='center', color='0.4')
    panel(ax, 'c', x=0.0, y=1.02)
    ax.texts[-1].set_ha('left')
    out['fig8c_cnn_minus_lsc'] = 'PENDING'
save(fig, 'fig8_lsc_residual_error_cnn_diff')

# ------------------------------------------------------------------ Fig. 9 (skip regenerating already-finalized Fig. 9 & Fig. S3)
if os.environ.get('REGENERATE_FIG9') == '1':
    R = os.path.join(D, 'restored_grid.npz')
else:
    R = '__skip__'
if os.path.exists(R):
    r = np.load(R)
    dg = r['dg'].astype(float)
    fig = plt.figure(figsize=(3.5, 2.9))
    v = np.percentile(np.abs(dg), 99.8)
    ax, out['fig9_dg'] = mapax(fig, fig.add_gridspec(1, 1)[0], dg, 'RdBu_r', r'Gravity disturbance $\delta g$ (mGal)', '',
                               vmin=-v, vmax=v, extend='both')
    ax.texts[-1].set_text('')
    out['fig9_dg']['rms'] = float(np.sqrt(np.mean(dg ** 2)))
    save(fig, 'fig9_restored_gravity_disturbance')

    # ---- Fig. S3: restore components on the nodes
    fig = plt.figure(figsize=(DOUBLE, 5.2))
    gs = fig.add_gridspec(2, 3, wspace=0.12, hspace=0.30)
    comp = [('H_merit', 'terrain', 'MERIT height $H$ (m)', None),
            ('zeta', 'viridis', r'Height anomaly $\zeta$ (m)', None),
            ('dg_ggm', 'RdBu_r', r'EIGEN-6C4 $\delta g$ at $h$ (mGal)', 'sym'),
            ('rtm_dnn', 'RdBu_r', 'DNN-RTM at $H$ (mGal)', 'sym'),
            ('res_lsc', 'viridis', 'LSC residual (mGal)', None),
            ('dg', 'RdBu_r', r'Restored $\delta g$ (mGal)', 'sym')]
    out['figS3'] = {}
    for k, (key, cm, lab, mode) in enumerate(comp):
        F = r[key].astype(float)
        kw = {}
        if mode == 'sym':
            v = np.percentile(np.abs(F), 99.8)
            kw = dict(vmin=-v, vmax=v, extend='both')
        ax, s = mapax(fig, gs[k], F, cm, lab, 'abcdef'[k], left=(k % 3 == 0), **kw)
        if key in ('H_merit', 'zeta'):
            ax.set_title(ax.get_title(loc='right').replace('mGal', 'm'), fontsize=6, loc='right', pad=2)
        out['figS3'][key] = s
    save(fig, 'figS3_restore_components')
else:
    out['fig9_dg'] = 'PENDING'
json.dump(out, open(str(FIG / 'fig8_9_stats.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
