#!/usr/bin/env python3
"""Fig. 1 — Remove–compute–restore workflow (revised for AC-1).

Classical RTM (TC_GUI/TGF) at stations in the remove step;
DNN-RTM only on the 30″ grid in the restore step.
Residual predicted by LSC (grid product) or CNN (comparison).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figstyle import plt, DOUBLE, save
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
from matplotlib.lines import Line2D

fig = plt.figure(figsize=(DOUBLE, 5.6))
ax = fig.add_axes([0.02, 0.04, 0.96, 0.94])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# colors
C_IN = '#F5F5F5'
C_BOX = '#FFFFFF'
C_CNN = '#EEF5FB'
C_LSC = '#F3F8F0'
C_SEC = '#1B7A4E'
C_RM = '#C0392B'
C_RS = '#2471A3'
C_EDGE = '#333333'
C_DN = '#FDF2E9'


def para(cx, cy, w, h, text, fs=7.5):
    dx, dy = w / 2, h / 2
    # parallelogram skewed right
    sk = 1.2
    pts = [(cx - dx + sk, cy - dy), (cx + dx + sk, cy - dy),
           (cx + dx - sk, cy + dy), (cx - dx - sk, cy + dy)]
    ax.add_patch(Polygon(pts, closed=True, fc=C_IN, ec=C_EDGE, lw=0.8, zorder=2))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs, fontweight='bold', zorder=3)


def box(cx, cy, w, h, text, fc=C_BOX, fs=6.5, fw='normal', ec=C_EDGE, ls='-', lw=0.8):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle='round,pad=0.15,rounding_size=0.4',
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs, fontweight=fw,
            zorder=3, linespacing=1.25)


def sec(x, y, s):
    ax.text(x, y, s, color=C_SEC, fontsize=6, fontstyle='italic', ha='left', va='bottom', zorder=4)


def arrow(x1, y1, x2, y2, color=C_EDGE, lw=1.0, style='-|>', connectionstyle='arc3,rad=0'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9,
                                 color=color, lw=lw, connectionstyle=connectionstyle, zorder=1,
                                 shrinkA=0, shrinkB=0))


def vlabel(x, y1, y2, text, color):
    ax.annotate('', xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=1.2, mutation_scale=9))
    ax.text(x + 0.7, (y1 + y2) / 2, text, color=color, fontsize=6.5, rotation=90,
            va='center', ha='left', fontweight='bold')


# ---------- legend ----------
ax.add_patch(Rectangle((78, 94.5), 2.2, 1.6, fc=C_RM, ec='none'))
ax.text(81, 95.3, 'Remove', fontsize=7, va='center')
ax.add_patch(Rectangle((89, 94.5), 2.2, 1.6, fc=C_RS, ec='none'))
ax.text(92, 95.3, 'Restore', fontsize=7, va='center')

# ---------- inputs ----------
para(14, 90, 14, 5.5, 'GGM')
para(38, 90, 16, 5.5, 'Terrestrial gravity')
para(62, 90, 12, 5.5, 'DEM')
para(86, 90, 14, 5.5, 'Multi-source\nrasters', fs=6.5)

ax.text(14, 84.8, 'spherical harmonic\nsynthesis', ha='center', va='top', fontsize=5.5, color='#555555')
ax.text(38, 84.8, 'preprocessing', ha='center', va='top', fontsize=5.5, color='#555555')
ax.text(62, 84.8, 'classical forward\nmodeling (TC_GUI / TGF)', ha='center', va='top', fontsize=5.5, color='#555555')
ax.text(86, 84.8, 'preprocess, interpolate,\nslice 72×72 windows', ha='center', va='top', fontsize=5.5, color='#555555')

arrow(14, 87.2, 14, 78.8)
arrow(38, 87.2, 38, 78.8)
arrow(62, 87.2, 62, 78.8)
arrow(86, 87.2, 86, 72.5)

# ---------- station-level components (remove) ----------
box(14, 73, 18, 8.5,
    'GGM-based long-wavelength\ngravity disturbance\nat survey stations', fs=6)
sec(5.2, 77.8, 'Sec. II-A-1')

box(38, 73, 18, 8.5,
    'Terrestrial gravity\ndisturbance\nat survey stations', fs=6)

box(62, 73, 20, 8.5,
    'Classical RTM effect\nat survey stations\n(TC_GUI / TGF)', fs=6, fc='#FCF6F5')
sec(52.2, 77.8, 'Sec. II-A-2')

# Remove arrows into residual
arrow(14, 68.5, 38, 60.8, color=C_RM, lw=1.3)
arrow(38, 68.5, 38, 60.8, color=C_RM, lw=1.3)
arrow(62, 68.5, 42, 60.8, color=C_RM, lw=1.3)
ax.text(24, 64.5, 'Remove', color=C_RM, fontsize=6.5, fontweight='bold', ha='center')

# ---------- residual ----------
box(38, 55.5, 28, 7.5,
    'Residual gravity  δg_res\n(labels at stations)', fs=7, fw='bold')
sec(24.2, 59.8, 'Sec. II-A-4')

# dataset
box(86, 68, 16, 6.5, 'CNN / LSC\ninput dataset', fs=6.5)
arrow(86, 64.5, 86, 49.5)

# ---------- compute: LSC + CNN ----------
arrow(38, 51.5, 28, 45.2)
arrow(38, 51.5, 52, 45.2)

box(24, 39.5, 18, 9.5,
    'Least-squares\ncollocation (LSC)\n→ grid product', fs=6.5, fc=C_LSC, fw='bold')
sec(15.2, 44.8, 'Sec. II-E')

box(52, 39.5, 20, 9.5,
    'Convolutional Neural\nNetwork (CNN)\n→ comparison method', fs=6.5, fc=C_CNN, fw='bold')
sec(42.2, 44.8, 'Sec. II-B')

arrow(86, 64.5, 61, 44.5, color='#666666', lw=0.9, connectionstyle='arc3,rad=-0.15')
arrow(86, 64.5, 32, 44.5, color='#666666', lw=0.9, connectionstyle='arc3,rad=0.15')

# predicted residual
arrow(24, 34.5, 38, 29.2)
arrow(52, 34.5, 38, 29.2)
box(38, 25.5, 30, 6.5,
    'Predicted residual gravity  δĝ_res\n(LSC on 30″ grid; CNN for comparison)', fs=6.5, fw='bold')

# ---------- restore side ----------
# GGM restore from left branch
arrow(14, 68.5, 14, 25.5, color=C_RS, lw=1.15, connectionstyle='arc3,rad=0.05')
ax.text(8.5, 47, 'Restore\nGGM\n(grid)', color=C_RS, fontsize=6, ha='center', va='center',
        fontweight='bold', linespacing=1.2)

# DNN-RTM only on restore
box(72, 25.5, 22, 7.5,
    'DNN-RTM on 30″ grid nodes\n(restore only)', fs=6.2, fc=C_DN, fw='bold')
sec(61.2, 29.8, 'Sec. II-A-2')
# DEM to DNN-RTM
arrow(62, 68.5, 72, 29.5, color='#888888', lw=0.9, connectionstyle='arc3,rad=-0.2')
ax.text(78, 48, 'surrogate\nfor grid RTM', fontsize=5.5, color='#666666', ha='center')

arrow(38, 22.0, 50, 15.8, color=C_RS, lw=1.2)
arrow(14, 22.0, 42, 15.8, color=C_RS, lw=1.2)
arrow(72, 21.5, 58, 15.8, color=C_RS, lw=1.2)
ax.text(64, 18.2, 'Restore', color=C_RS, fontsize=6.5, fontweight='bold')

box(50, 10.5, 36, 7.5,
    'Restored gravity disturbance on 30″ grid\n'
    'ĝ = g_GGM + δg_RTM^DNN + δĝ_res^(LSC)', fs=6.5, fw='bold')
sec(32.5, 14.8, 'Sec. IV-F')

# footnote
ax.text(50, 2.5,
        'AC-1: station labels use classical RTM only; DNN-RTM error is confined to the restore step.',
        ha='center', va='center', fontsize=5.5, color='#555555', style='italic')

save(fig, 'fig1_workflow')
print('fig1 done')
