#!/usr/bin/env python3
"""Fig. 2 — CNN architecture for residual gravity (revised labels + optional log-variance head)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figstyle import plt, DOUBLE, save
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

fig = plt.figure(figsize=(DOUBLE, 2.85))
ax = fig.add_axes([0.01, 0.06, 0.98, 0.90])
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis('off')

# palette matching the original slide
COL = {
    'conv1': '#5E988C',
    'conv2': '#2E6B8A',
    'bn': '#A8C5E2',
    'tanh': '#C4A35A',
    'pool': '#0070C0',
    'drop': '#9A9A9A',
    'flat': '#B0A8B9',
    'fc': '#D4A84B',
    'out': '#D4A84B',
    'pos': '#D4A84B',
}


def block(x, y, w, h, text, fc, fs=6.5, rotation=90):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0',
                                fc=fc, ec='white', lw=0.6, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            color='white', fontweight='bold', rotation=rotation, zorder=3)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8,
                                 color='#222222', lw=0.9, zorder=1))


def dim(x, text):
    ax.text(x, 3.2, text, ha='center', va='center', fontsize=5.5, color='#333333')


# legend
lx, ly = 72, 36.5
for i, (name, c) in enumerate([('Conv1', 'conv1'), ('Pooling', 'pool'), ('Conv2', 'conv2')]):
    ax.add_patch(Rectangle((lx + i * 9, ly), 1.6, 1.6, fc=COL[c], ec='none'))
    ax.text(lx + i * 9 + 2.0, ly + 0.8, name, va='center', fontsize=6)

# input stack cartoon
for i in range(6):
    ax.add_patch(Rectangle((1.2 + i * 0.35, 12 + i * 0.9), 4.2, 8.5,
                           fc='#E8E8E8', ec='#888888', lw=0.5, zorder=2))
ax.text(4.5, 28.5, '72×72×6', ha='center', fontsize=6)
ax.text(4.5, 8.5, '• Terrain\n• REF\n• Land cover\n• Crust / Sed / Moho',
        ha='center', va='top', fontsize=5, linespacing=1.25)
arrow(6.5, 20, 8.8, 20)

# Conv1-BN-Tanh
x = 9.0
for lab, c, w in [('Conv1', 'conv1', 2.0), ('BN', 'bn', 1.6), ('Tanh', 'tanh', 1.8)]:
    block(x, 11, w, 18, lab, COL[c])
    x += w
dim(11.5, '72×72×16')
arrow(x, 20, x + 1.2, 20)
x += 1.4

# Pool + Dropout
block(x, 11, 2.0, 18, 'Pooling', COL['pool']); x += 2.0
block(x, 11, 2.2, 18, 'Dropout\n(0.2)', COL['drop'], fs=5.5); x += 2.2
dim(x - 2.1, '36×36×16')
arrow(x, 20, x + 1.0, 20)
x += 1.2

# residual block 1 (dashed)
rb_x0 = x - 0.4
for lab, c, w in [('Conv1', 'conv1', 1.8), ('BN', 'bn', 1.4), ('Tanh', 'tanh', 1.6),
                  ('Conv1', 'conv1', 1.8), ('BN', 'bn', 1.4)]:
    block(x, 11, w, 18, lab, COL[c], fs=6)
    x += w
# skip path Conv2
block(rb_x0 + 1.5, 30.2, 1.8, 5.5, 'Conv2', COL['conv2'], fs=5.5, rotation=0)
block(rb_x0 + 3.4, 30.2, 1.4, 5.5, 'BN', COL['bn'], fs=5.5, rotation=0)
ax.annotate('', xy=(x - 0.2, 29.5), xytext=(rb_x0 + 1.5, 30.2),
            arrowprops=dict(arrowstyle='-', color='#444', lw=0.7,
                            connectionstyle='angle,angleA=0,angleB=90,rad=0'))
block(x, 11, 1.6, 18, 'Tanh', COL['tanh'], fs=6); x += 1.6
ax.add_patch(FancyBboxPatch((rb_x0 - 0.3, 10.2), x - rb_x0 + 0.1, 26.2,
                            boxstyle='round,pad=0.15,rounding_size=0.5',
                            fc='none', ec='#2E86C1', lw=1.0, ls='--', zorder=4))
ax.text((rb_x0 + x) / 2, 37.2, 'residual block', ha='center', fontsize=6, color='#2E86C1')
dim((rb_x0 + x) / 2, '36×36×32')
arrow(x, 20, x + 1.0, 20)
x += 1.2

# pool drop
block(x, 11, 1.8, 18, 'Pooling', COL['pool'], fs=6); x += 1.8
block(x, 11, 1.8, 18, 'Dropout', COL['drop'], fs=5.5); x += 1.8
dim(x - 1.8, '18×18×32')
arrow(x, 20, x + 0.9, 20)
x += 1.1

# residual block 2 (compact)
rb2 = x - 0.2
block(x, 11, 1.6, 18, '…', COL['conv1'], fs=8); x += 1.6
ax.add_patch(FancyBboxPatch((rb2 - 0.25, 10.2), 2.2, 19.5,
                            boxstyle='round,pad=0.1,rounding_size=0.4',
                            fc='none', ec='#2E86C1', lw=0.9, ls='--', zorder=4))
arrow(x, 20, x + 0.9, 20)
x += 1.1

block(x, 11, 1.8, 18, 'Pooling', COL['pool'], fs=6); x += 1.8
block(x, 11, 1.8, 18, 'Dropout', COL['drop'], fs=5.5); x += 1.8
dim(x - 1.8, '9×9×64')
arrow(x, 20, x + 0.9, 20)
x += 1.1

# Flatten + Position
block(x, 11, 2.0, 18, 'Flatten', COL['flat'], fs=6); x += 2.0
# position encoding
ax.add_patch(FancyBboxPatch((x - 1.2, 30.5), 3.6, 5.0, boxstyle='square,pad=0',
                            fc=COL['pos'], ec='white', lw=0.5, zorder=2))
ax.text(x + 0.6, 33.0, 'Position (3)', ha='center', va='center', fontsize=5.5,
        color='white', fontweight='bold', zorder=3)
ax.annotate('', xy=(x - 1.0, 29), xytext=(x - 1.0, 20.5),
            arrowprops=dict(arrowstyle='-|>', color='#222', lw=0.8, mutation_scale=7))
dim(x - 1.0, '5184+3')
arrow(x, 20, x + 0.9, 20)
x += 1.1

# FC head
fc0 = x - 0.25
for lab, c, w in [('FC1 (256)', 'fc', 2.2), ('Tanh', 'tanh', 1.5), ('Dropout\n(0.2)', 'drop', 2.0)]:
    block(x, 11, w, 18, lab, COL[c], fs=5.5)
    x += w
ax.add_patch(FancyBboxPatch((fc0, 10.2), x - fc0 + 0.15, 19.5,
                            boxstyle='round,pad=0.1,rounding_size=0.4',
                            fc='none', ec='#E67E22', lw=0.9, ls='--', zorder=4))
dim((fc0 + x) / 2, '(5184+3)×256')
arrow(x, 20, x + 1.0, 20)
x += 1.2

# FC 128 (implied)
ax.add_patch(FancyBboxPatch((x, 14), 1.5, 12, boxstyle='round,pad=0.05,rounding_size=0.3',
                            fc='none', ec='#E67E22', lw=0.8, ls='--', zorder=2))
ax.text(x + 0.75, 20, '128', ha='center', va='center', fontsize=6, rotation=90, color='#E67E22')
arrow(x + 1.5, 20, x + 2.4, 20)
x += 2.6

# outputs
block(x, 14.5, 2.2, 14, 'residual\ngravity', COL['out'], fs=6.5)
ax.text(x + 1.1, 11.5, r'$\hat\mu$', ha='center', fontsize=7)
# optional log-variance head (dashed)
ax.add_patch(FancyBboxPatch((x + 2.6, 14.5), 2.2, 14,
                            boxstyle='square,pad=0', fc='none', ec='#C0392B', lw=1.1, ls='--', zorder=2))
ax.text(x + 3.7, 21.5, 'log-variance\n(optional)', ha='center', va='center', fontsize=5.5,
        color='#C0392B', fontstyle='italic', rotation=90)
ax.text(x + 3.7, 11.5, r'$s=\log\hat\sigma_a^{2}$', ha='center', fontsize=6, color='#C0392B')
ax.text(x + 2.4, 7.5, 'heteroscedastic head (Sec. II-D)', ha='center', fontsize=5.5,
        color='#C0392B', style='italic')
dim(x + 1.1, '128→1')
dim(x + 3.7, '128→1')

save(fig, 'fig2_cnn_architecture')
print('fig2 done')
