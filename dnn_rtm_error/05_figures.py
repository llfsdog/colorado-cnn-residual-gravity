#!/usr/bin/env python
"""Step 5: publication figures (PNG 300 dpi + PDF) for the DNN-RTM error analysis."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATA, RESULTS
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__))
RES = str(RESULTS / 'dnn_rtm_error')
FIG = str(RESULTS / 'dnn_rtm_error/figures')
os.makedirs(FIG, exist_ok=True)
C_E, C_DG, C_DH = '#2a78d6', '#eb6834', '#1baf7a'   # error, RTM signal, residual topography
INK2 = '#52514e'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
EXT = [-110, -102, 35, 40]
WIN_LO, WIN_HI = 0.5 * 111.195 * np.cos(np.radians(37.5)), 0.6 * 111.195   # 44-67 km: 0.5-0.6 deg window


def save(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), bbox_inches='tight')
    plt.close(fig)


def geo_axes(ax):
    ax.set_xlim(EXT[:2]); ax.set_ylim(EXT[2:]); ax.set_aspect(1 / np.cos(np.radians(37.5)))
    ax.set_xlabel('Longitude (°)'); ax.set_ylabel('Latitude (°)')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(True)


def fig_maps(t20):
    g = np.load(os.path.join(RES, 'grids_all120k_0p05deg.npz'))
    e_w = uniform_filter(g['e'], size=12, mode='nearest')  # 12 x 0.05 deg = 0.6 deg moving average
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.6), constrained_layout=True)
    o = np.argsort(np.abs(t20.dg_true.values))
    sc = axs[0].scatter(t20.lon.values[o], t20.lat.values[o], c=t20.dg_true.values[o], s=1.2, cmap='RdBu_r',
                        vmin=-40, vmax=40, linewidths=0, rasterized=True)
    fig.colorbar(sc, ax=axs[0], shrink=0.85, extend='both').set_label('RTM gravity (mGal)')
    axs[0].set_title('(a) Classical RTM signal, test points (n = 20,000)')
    o = np.argsort(np.abs(t20.e.values))
    sc = axs[1].scatter(t20.lon.values[o], t20.lat.values[o], c=t20.e.values[o], s=1.2, cmap='RdBu_r',
                        vmin=-3, vmax=3, linewidths=0, rasterized=True)
    fig.colorbar(sc, ax=axs[1], shrink=0.85, extend='both').set_label('DNN-RTM error (mGal)')
    axs[1].set_title('(b) DNN-RTM error e, test points')
    im = axs[2].imshow(e_w, origin='lower', extent=EXT, cmap='RdBu_r', vmin=-0.6, vmax=0.6, interpolation='nearest',
                       aspect=1 / np.cos(np.radians(37.5)))
    fig.colorbar(im, ax=axs[2], shrink=0.85, extend='both').set_label('Window-mean error (mGal)')
    axs[2].set_title('(c) e averaged over 0.6° windows (n = 119,494)')
    for ax in axs:
        geo_axes(ax)
    save(fig, 'fig1_error_maps')


def fig_terrain(t20):
    b = pd.read_csv(os.path.join(RES, 'binned_rough_test20k.csv'))
    bh = pd.read_csv(os.path.join(RES, 'binned_dh_test20k.csv'))
    c = pd.read_csv(os.path.join(RES, 'correlations_test20k.csv')).set_index(['x', 'y'])
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.3), constrained_layout=True)
    ax = axs[0]
    hb = ax.hexbin(t20.rough, t20.e, gridsize=60, bins='log', cmap='Greys', extent=(0, 620, -5, 5), mincnt=1, linewidths=0)
    ax.plot(b.rough_mean, b.mean_e, '-o', color=C_E, ms=3.5, lw=1.5, label='decile mean')
    ax.plot(b.rough_mean, b.rmse_e, '-s', color=C_DG, ms=3.5, lw=1.5, label='decile RMSE')
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_ylim(-5, 5); ax.set_xlabel('Terrain roughness, 0.6° std (m)'); ax.set_ylabel('e (mGal)')
    r = c.loc[('e', 'rough')]; ra = c.loc[('abs_e', 'rough')]
    ax.set_title(f'(a) e vs roughness  r(e)={r.pearson_r:.2f}, r(|e|)={ra.pearson_r:.2f}')
    ax.legend(loc='upper left', frameon=False)
    fig.colorbar(hb, ax=ax, shrink=0.8).set_label('points per cell')
    ax = axs[1]
    ax.plot(b.rough_mean, b.rmse_e / b.std_dg_true * 100, '-o', color=C_E, ms=3.5, lw=1.5)
    ax.set_xlabel('Terrain roughness, 0.6° std (m)'); ax.set_ylabel('RMSE(e) / std(RTM signal) (%)')
    ax.set_title('(b) Relative error per roughness decile'); ax.set_ylim(0, None)
    ax = axs[2]
    ax.plot(bh.dh_mean, bh.rmse_e, '-s', color=C_DG, ms=3.5, lw=1.5, label='RMSE')
    ax.plot(bh.dh_mean, bh.mean_e, '-o', color=C_E, ms=3.5, lw=1.5, label='mean')
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xlabel('|h − h_ref| decile mean (m)'); ax.set_ylabel('e (mGal)')
    ax.set_title(f'(c) e vs residual topography  r(|e|,|Δh|)={c.loc[("abs_e", "abs_dh")].pearson_r:.2f}')
    ax.legend(frameon=False)
    ax = axs[3]
    hb = ax.hexbin(t20.dg_true, t20.e, gridsize=60, bins='log', cmap='Greys', extent=(-80, 80, -5, 5), mincnt=1, linewidths=0)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xlabel('Classical RTM signal (mGal)'); ax.set_ylabel('e (mGal)'); ax.set_ylim(-5, 5)
    ax.set_title(f'(d) e vs RTM signal  r={c.loc[("e", "dg_true")].pearson_r:.2f}')
    fig.colorbar(hb, ax=ax, shrink=0.8).set_label('points per cell')
    save(fig, 'fig2_error_vs_terrain')


def fig_cov():
    c20 = pd.read_csv(os.path.join(RES, 'covariance_test20k.csv'))
    c120 = pd.read_csv(os.path.join(RES, 'covariance_all120k.csv'))
    t20 = pd.read_csv(os.path.join(RES, 'error_table_test20k.csv'))
    t120 = pd.concat([t20, pd.read_csv(os.path.join(RES, 'error_table_unsampled100k.csv'))])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, xmax in zip(axs, [300, 60]):
        ax.axvspan(WIN_LO, WIN_HI, color='#f0efec', zorder=0)
        for key, col, lab, C in [('e', 'e_e', 'DNN-RTM error e', C_E), ('dg_true', 'dg_dg', 'RTM signal', C_DG),
                                 ('dh', 'dh_dh', 'h − h_ref', C_DH)]:
            ax.plot(np.r_[0, c20.d_km], np.r_[1, c20[col] / t20[key].var()], '-', color=C, lw=1.5, label=f'{lab} (20k)')
            ax.plot(np.r_[0, c120.d_km], np.r_[1, c120[col] / t120[key].var()], 'o', color=C, ms=2.5, mfc='none', mew=0.8,
                    label=f'{lab} (119k)')
        ax.plot(c20.d_km, c20.e_dg / np.sqrt(t20.e.var() * t20.dg_true.var()), '--', color=INK2, lw=1.2, label='cross e × RTM signal (20k)')
        ax.axhline(0.5, color=INK2, lw=0.6, ls=':'); ax.axhline(0, color=INK2, lw=0.5)
        ax.set_xlim(0, xmax); ax.set_xlabel('Spherical distance (km)'); ax.set_ylabel('Normalised covariance C(d)/C(0)')
        ax.set_ylim(-0.25, 1.02)
    axs[0].set_title('(a) Empirical covariance, 0–300 km (shaded: CNN window 0.5–0.6°)')
    axs[1].set_title('(b) Short lags, 0–60 km')
    axs[1].legend(frameon=False, loc='upper right', fontsize=7)
    save(fig, 'fig3_covariance')


def fig_spec():
    r1 = pd.read_csv(os.path.join(RES, 'spectrum_ring_all120k_0p05deg.csv')).dropna(subset=['P_e'])
    r1 = r1[r1.n_modes >= 10]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
    for ax in axs:
        ax.axvspan(WIN_LO, WIN_HI, color='#f0efec', zorder=0)
        ax.axvline(18.5, color=INK2, lw=0.8, ls='--')
        ax.set_xscale('log'); ax.set_xlabel('Wavelength (km)'); ax.set_xlim(330, 10.5)
        ax.set_xticks([300, 200, 100, 67, 44, 30, 20, 15]); ax.set_xticklabels(['300', '200', '100', '67', '44', '30', '20', '15'])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax = axs[0]
    ax.plot(r1.lambda_km, r1.P_dg, '-o', color=C_DG, lw=1.5, ms=3, label='Classical RTM signal')
    ax.plot(r1.lambda_km, r1.P_e, '-o', color=C_E, lw=1.5, ms=3, label='DNN-RTM error e')
    ax.axhline(r1.Pnoise_dg.iloc[0], color=C_DG, lw=0.8, ls=':', label='sampling-noise floor (RTM)')
    ax.axhline(r1.Pnoise_e.iloc[0], color=C_E, lw=0.8, ls=':', label='sampling-noise floor (e)')
    ax.set_yscale('log'); ax.set_ylabel('Radially averaged PSD (mGal² km²)')
    ax.text(18.0, 2.5e4, 'n = 2160', fontsize=7, color=INK2, ha='left', va='top')
    ax.set_title('(a) Power spectra (119,494 pts, 0.05° cells)'); ax.set_ylim(1, 2e5); ax.legend(frameon=False, fontsize=7, loc='upper center', ncol=2)
    ax = axs[1]
    ok = (r1.Pcorr_dg > 0) & (r1.Pcorr_e > 0)
    ax.plot(r1.lambda_km[ok], 100 * np.sqrt(r1.Pcorr_e[ok] / r1.Pcorr_dg[ok]), '-o', color=C_E, lw=1.5, ms=3)
    ax.set_ylabel('√(P_e / P_RTM), noise-floor removed (%)'); ax.set_ylim(0, None)
    ax.set_title('(b) Error-to-signal amplitude ratio')
    ax = axs[2]
    m1 = r1.n_modes >= 20
    ax.plot(r1.lambda_km[m1], r1.corr_e_dg[m1], '-o', color=C_DG, lw=1.5, ms=3, label='e vs RTM signal')
    ax.plot(r1.lambda_km[m1], r1.corr_e_dh[m1], '-o', color=C_DH, lw=1.5, ms=3, label='e vs h − h_ref')
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_ylabel('Spectral correlation Re(γ)'); ax.set_ylim(-1, 1)
    ax.set_title('(c) Band-wise correlation (rings with ≥ 20 modes)'); ax.legend(frameon=False, fontsize=7)
    save(fig, 'fig4_spectrum')


def main():
    t20 = pd.read_csv(os.path.join(RES, 'error_table_test20k.csv'))
    fig_maps(t20); fig_terrain(t20); fig_spec()
    if os.path.exists(os.path.join(RES, 'covariance_all120k.csv')):
        fig_cov()


if __name__ == '__main__':
    main()
