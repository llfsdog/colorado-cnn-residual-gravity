#!/usr/bin/env python3
"""Supplementary figures: (S1) empirical vs fitted covariance, (S2) the five blocked splits."""
from pathlib import Path
import os
import sys
import json
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from figstyle import plt, C, DOUBLE, panel, save, geo_axes, ROOT
from inputs import DATA, RESULTS, GRID, SAMPLE, COVARIANCE, DISTANCE, CNN_RANDOM, CNN_BLOCK, BASELINES
from figstyle import FIG

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from spatial_split import load_clean_sample, make_split, block_ids, DEFAULT_BLOCK_DEG, DEFAULT_BUFFER_DEG, LON0, LAT0  # noqa

COV = str(COVARIANCE)
SAMPLE = str(SAMPLE)
SEEDS = [42, 123, 456, 789, 2024]
stats = {}

# ------------------------------------------------------------------ S1 covariance
MODELS = [('covfit', 'COVFIT-type (used by LSC)', C['lsc'], '-'),
          ('tr4', 'Tscherning–Rapp (n ≥ 2160)', C['knn'], '--'),
          ('gm2', 'Gauss–Markov 2nd order', C['B'], '-.'),
          ('hirvonen', 'Hirvonen', C['E2'], ':')]
fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.35), gridspec_kw=dict(wspace=0.32, width_ratios=[1.25, 1, 1]))
for col, (scheme, xmax) in enumerate([('random', 75), ('random', 12), ('block', 12)]):
    ax = axs[col]
    seeds_plot = [42] if col < 2 else SEEDS
    for s in ([42] if col < 2 else []):
        z = np.load(os.path.join(COV, f'cov_{scheme}_{s}.npz'))
        j = json.load(open(os.path.join(COV, f'cov_{scheme}_{s}.json')))
        m = z['d_emp'] <= xmax
        ax.plot(z['d_emp'][m], z['c_emp'][m], 'o', ms=2.2, mfc='none', mec='0.25', mew=0.6, label='Empirical (0.5 km bins)')
        ax.plot([0], [float(z['C0'])], 's', ms=3.5, color='0.25', label='$C_0$ = var. of data (incl. noise)')
        for key, lab, col_, ls in MODELS:
            mm = z['dgrid'] <= xmax
            ax.plot(z['dgrid'][mm], z[f'model_{key}'][mm], ls, color=col_, lw=1.2, label=lab)
        stats[f'{scheme}_{s}'] = {'C0': float(z['C0']), 'xi_emp_km': j['empirical']['xi_km'],
                                   'first_zero_km': j['empirical']['first_zero_km'],
                                   **{k: {'xi_km': j['models'][k]['xi_km'], 'rms_misfit': j['models'][k]['rms_misfit'],
                                          'C0_model': j['models'][k]['C0_model']} for k, *_ in MODELS}}
        xi = j['empirical']['xi_km']
        ax.axvline(xi, color='0.5', lw=0.7, ls=':')
        if col == 1:
            ax.text(xi + 0.30, 0.80, rf'$\xi_{{emp}}$ = {xi:.2f} km', transform=ax.get_xaxis_transform(), fontsize=6.5, color='0.3')
    if col == 2:   # block scheme: all seeds, empirical + covfit
        for i, s in enumerate(SEEDS):
            z = np.load(os.path.join(COV, f'cov_block_{s}.npz'))
            j = json.load(open(os.path.join(COV, f'cov_block_{s}.json')))
            m = z['d_emp'] <= xmax
            sh = 0.25 + 0.12 * i
            ax.plot(z['d_emp'][m], z['c_emp'][m], 'o', ms=1.8, mfc='none', mec=str(sh), mew=0.5)
            mm = z['dgrid'] <= xmax
            ax.plot(z['dgrid'][mm], z['model_covfit'][mm], '-', color=C['lsc'], lw=0.9, alpha=0.4 + 0.12 * i)
            stats[f'block_{s}'] = {'C0': float(z['C0']), 'xi_emp_km': j['empirical']['xi_km'],
                                   'covfit_xi_km': j['models']['covfit']['xi_km'],
                                   'covfit_rms_misfit': j['models']['covfit']['rms_misfit']}
    ax.axhline(0, color='0.6', lw=0.5)
    ax.set_xlim(-0.02 * xmax, xmax)
    ax.set_xlabel('Spherical distance (km)')
    ax.set_ylabel('Covariance (mGal$^2$)' if col == 0 else '')
    ax.grid(True, color='0.92', lw=0.5)
    panel(ax, 'abc'[col])
h, l = axs[0].get_legend_handles_labels()
axs[0].legend(h, l, ncol=1, loc='upper right', fontsize=6.2, handlelength=2.0,
              borderpad=0.45, frameon=True, facecolor='white', edgecolor='0.75', framealpha=0.5)
save(fig, 'figS1_covariance')

# ------------------------------------------------------------------ S2 blocked splits
d = load_clean_sample(SAMPLE)
lon, lat, y = d.longitude.values, d.latitude.values, d.res_g.values
fig, axs = plt.subplots(2, 3, figsize=(DOUBLE, 3.45), gridspec_kw=dict(wspace=0.16, hspace=0.24))
axs = axs.ravel()
bid = block_ids(lon, lat)
split_stats = {}
for i, s in enumerate(SEEDS):
    ax = axs[i]
    sp = make_split(lon, lat, y, s, scheme='block')
    lab = np.full(len(y), 'buffer', dtype=object)
    for k in ['train', 'val', 'test']:
        lab[sp[k]] = k
    # test blocks (as rectangles)
    te_b = np.unique(bid[sp['test']])
    for b in te_b:
        bx, by = b // 1000, b % 1000
        ax.add_patch(Rectangle((LON0 + bx * DEFAULT_BLOCK_DEG, LAT0 + by * DEFAULT_BLOCK_DEG), DEFAULT_BLOCK_DEG, DEFAULT_BLOCK_DEG,
                               fc='#e34948', alpha=0.10, ec='#e34948', lw=0.5))
    for k, colr, sz, z in [('train', '#2a78d6', 0.4, 1), ('val', '#1baf7a', 0.6, 2), ('buffer', '0.65', 0.4, 1), ('test', '#e34948', 0.4, 3)]:
        m = lab == k
        ax.scatter(lon[m], lat[m], s=sz, c=colr, lw=0, rasterized=True, zorder=z)
    for xg in np.arange(LON0, -102 + 1e-9, DEFAULT_BLOCK_DEG):
        ax.axvline(xg, color='0.85', lw=0.3, zorder=0)
    for yg in np.arange(LAT0, 40 + 1e-9, DEFAULT_BLOCK_DEG):
        ax.axhline(yg, color='0.85', lw=0.3, zorder=0)
    geo_axes(ax, left=(i % 3 == 0), bottom=(i >= 2), xt=[-109, -107, -105, -103])
    n = {k: int((lab == k).sum()) for k in ['train', 'val', 'test', 'buffer']}
    split_stats[s] = n
    ax.set_title(f'({"abcde"[i]}) Seed {s}', fontsize=7, loc='left', pad=3)
axs[5].axis('off')
hl = [Line2D([], [], ls='', marker='o', ms=4, color=c) for c in ['#2a78d6', '#1baf7a', '#e34948', '0.65']]
hl.append(Rectangle((0, 0), 1, 1, fc='#e34948', alpha=0.10, ec='#e34948', lw=0.5))
axs[5].legend(hl, ['training', 'validation', 'test', f'removed (buffer < {DEFAULT_BUFFER_DEG}°)',
                   f'test block ({DEFAULT_BLOCK_DEG}° × {DEFAULT_BLOCK_DEG}°)'], loc='center', fontsize=7)
save(fig, 'figS2_blocked_splits')
stats['block_split_counts'] = split_stats
json.dump(stats, open(str(FIG / 'figS_stats.json'), 'w'), indent=1)
print(json.dumps(split_stats))
