"""Shared matplotlib style for the figures (IEEE: single column 3.5 in, double 7.16 in)."""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import RESULTS  # noqa: E402

FIG = Path(os.environ.get('CRG_FIGURES', RESULTS / 'figures'))
ROOT = RESULTS  # compatibility name for the archived plotting entry points
SINGLE, DOUBLE = 3.5, 7.16

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'lines.linewidth': 1.2, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
})

# categorical slots (fixed order) + neutral reference
C = dict(train='#6b6b6b', knn='#eb6834', lsc='#2a78d6', A='#e87ba4', B='#1baf7a', E='#eda100', E2='#4a3aa7')
MK = dict(train='s', knn='v', lsc='o', A='^', B='D', E='P')

LON_EXT = (-110.0, -102.0)
LAT_EXT = (35.0, 40.0)


def lonfmt(x, _=None):
    return f'{abs(x):.0f}°W' if x < 0 else f'{x:.0f}°E'


def latfmt(y, _=None):
    return f'{y:.0f}°N'


def geo_axes(ax, left=True, bottom=True, xt=None):
    ax.set_xlim(*LON_EXT)
    ax.set_ylim(*LAT_EXT)
    ax.set_xticks(np.arange(-110, -101, 2) if xt is None else xt)
    ax.set_yticks(np.arange(35, 40.1, 1))
    ax.xaxis.set_major_formatter(FuncFormatter(lonfmt))
    ax.yaxis.set_major_formatter(FuncFormatter(latfmt))
    if not left:
        ax.set_yticklabels([])
    if not bottom:
        ax.set_xticklabels([])
    ax.set_aspect(1.0 / np.cos(np.radians(37.5)))
    for s in ['top', 'right']:
        ax.spines[s].set_visible(True)


def panel(ax, letter, x=-0.02, y=1.02, inside=False):
    if inside:
        ax.text(0.02, 0.97, f'({letter})', transform=ax.transAxes, fontweight='bold', va='top', ha='left',
                bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.8))
    else:
        ax.text(x, y, f'({letter})', transform=ax.transAxes, fontweight='bold', va='bottom', ha='right')


def stats_str(a, unit='mGal'):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return f'min {a.min():.2f}, max {a.max():.2f}, mean {a.mean():.2f}, std {a.std():.2f} {unit}'


def stats_dict(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return dict(min=float(a.min()), max=float(a.max()), mean=float(a.mean()), std=float(a.std()), n=int(a.size))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=600 if name in ('fig6_accuracy_vs_distance', 'fig7_mc_dropout_uncertainty') else 300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('saved', FIG / name)
