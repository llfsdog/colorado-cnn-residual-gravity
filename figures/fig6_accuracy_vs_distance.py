#!/usr/bin/env python3
"""Fig. 6 - accuracy vs distance to the nearest training point (train-only baselines version)."""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from figstyle import plt, C, MK, DOUBLE, panel, save, ROOT
from inputs import DATA, RESULTS, GRID, SAMPLE, COVARIANCE, DISTANCE, CNN_RANDOM, CNN_BLOCK, BASELINES
from figstyle import FIG

D = str(DISTANCE)
blk = pd.read_csv(os.path.join(D, 'binned_block_pooled.csv'))
rnd = pd.read_csv(os.path.join(D, 'binned_random.csv'))
cv = pd.read_csv(BASELINES / 'summary_covariance_per_seed.csv')
xi = cv.loc[cv.scheme == 'random', 'emp_xi']
XI, XI_SD = float(xi.mean()), float(xi.std(ddof=1))

M = [('train_mean', 'Constant baseline', 'train'), ('knn5', 'kNN-5 (IDW)', 'knn'), ('lsc_0.9', r'LSC $\sigma_n$=0.9', 'lsc'),
     ('cnn_A_pos_only', 'CNN A (pos only)', 'A'), ('cnn_B_dem', 'CNN B (DEM)', 'B'), ('cnn_E_all', 'CNN E (all)', 'E')]

fig, axs = plt.subplots(2, 2, figsize=(DOUBLE, 4.4), sharex='col', gridspec_kw=dict(height_ratios=[1.35, 1], width_ratios=[1.6, 1],
                                                                                  hspace=0.08, wspace=0.22))
out = {'xi_km_mean': XI, 'xi_km_sd': XI_SD, 'xi_seeds': xi.tolist()}
for col, (tab, name) in enumerate([(blk, 'Blocked splits (pooled, b = 0.1–1.0°, 5 seeds)'), (rnd, 'Random split (5 seeds)')]):
    x = tab.d_median.values
    a, r = axs[0, col], axs[1, col]
    for key, lab, ck in M:
        if f'{key}_rmse' not in tab:
            continue
        a.fill_between(x, tab[f'{key}_lo'].to_numpy(), tab[f'{key}_hi'].to_numpy(), color=C[ck], alpha=0.15, lw=0)
        ls = '--' if ck == 'train' else '-'
        a.plot(x, tab[f'{key}_rmse'].to_numpy(), ls, color=C[ck], marker=MK[ck], ms=3.5, label=lab, lw=1.2)
        if ck != 'train':
            red = (1.0 - tab[f'{key}_ratio'].to_numpy()) * 100.0
            red_lo = (1.0 - tab[f'{key}_ratio_hi'].to_numpy()) * 100.0
            red_hi = (1.0 - tab[f'{key}_ratio_lo'].to_numpy()) * 100.0
            r.fill_between(x, red_lo, red_hi, color=C[ck], alpha=0.15, lw=0)
            r.plot(x, red, '-', color=C[ck], marker=MK[ck], ms=3.5, lw=1.2)
    r.axhline(0.0, color=C['train'], ls='--', lw=1.0)
    for ax in (a, r):
        ax.set_xscale('log')
        ax.axvline(XI, color='0.35', lw=0.8, ls=':')
        ax.grid(True, which='major', color='0.9', lw=0.5)
    if col == 0:
        a.text(XI * 1.06, 0.04, rf'$\xi$ = {XI:.2f} km', transform=a.get_xaxis_transform(), fontsize=7, color='0.3')
    a.set_ylabel('RMSE (mGal)' if col == 0 else '')
    r.set_ylabel('RMSE reduction (%)' if col == 0 else '')
    ticks = [0.5, 1, 2, 5, 10, 20, 50] if col == 0 else [0.5, 1, 2, 5]
    r.set_xticks(ticks)
    r.set_xticklabels([f'{t:g}' for t in ticks])
    r.xaxis.set_minor_formatter(plt.NullFormatter())
    panel(a, 'ab'[col], y=1.0)
    panel(r, 'cd'[col], y=1.0)
    out[['block', 'random'][col]] = {
        'bins': tab['bin'].tolist(), 'n': tab['n'].tolist(), 'd_median_km': x.round(3).tolist(),
        **{k: tab[f'{k}_rmse'].round(3).tolist() for k, _, _ in M if f'{k}_rmse' in tab}}
axs[0, 0].set_ylim(1.3, 4.2)
axs[0, 1].set_ylim(1.3, 4.2)
axs[1, 0].set_ylim(-35, 65)
axs[1, 1].set_ylim(-35, 65)
axs[1, 0].set_yticks([-20, 0, 20, 40, 60])
axs[1, 1].set_yticks([-20, 0, 20, 40, 60])
axs[0, 1].set_xlim(0.35, 8.2)
axs[1, 1].set_xlim(0.35, 8.2)
axs[0, 0].set_xlim(1.0, 60)
fig.supxlabel('Median distance of the bin to the nearest training point (km, log scale)', y=0.02, fontsize=8)
h, l = axs[0, 0].get_legend_handles_labels()
leg = axs[1, 0].legend(h, l, ncol=2, loc='upper right', bbox_to_anchor=(0.985, 0.97),
                       fontsize=6.5, handlelength=1.8, columnspacing=1.0, borderpad=0.45,
                       frameon=True, facecolor='white', edgecolor='0.75', framealpha=0.5)
save(fig, 'fig6_accuracy_vs_distance')
json.dump(out, open(str(FIG / 'fig6_stats.json'), 'w'), indent=1)
print(json.dumps({k: out[k] for k in ['xi_km_mean', 'xi_km_sd']}))
