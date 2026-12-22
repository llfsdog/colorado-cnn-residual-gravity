#!/usr/bin/env python3
"""Fig. 3 (study area: location + MERIT topography with the gravity stations) and Fig. 4 (CNN input channels).

The rasters are those the CNN reads (inputs.load_rasters: 30" subsample of the 3" grids, rows south to north,
land cover = majority-resampled GlobeLand30). Boundaries: Natural Earth 1:50m (inputs.NATURAL_EARTH).
Stations: inputs.GRAVITY.
Land-cover palette checked for colour-vision deficiency (OKLab, Machado 2009): normal-vision min dE 15.7; the four
major classes >= 19.7 under deutan/protan; minor-class pairs >= 7.6 (legend labels give the secondary encoding).
"""
import json
import os
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb
from matplotlib.patches import Rectangle
from figstyle import plt, DOUBLE, panel, save, geo_axes, FIG, C
from inputs import NATURAL_EARTH as NE, GRAVITY as GRAV, load_rasters

RASTER_EXT = [-112.0, -100.0, 33.0, 42.0]          # 1080 x 1440 at 30", row 0 = 33 N
ASPECT = 1.0 / np.cos(np.radians(37.5))
ELEV_CMAP = 'YlOrBr'
LC = [(30, 'Grassland', '#DCEB8E'), (40, 'Shrubland', '#D4913A'), (20, 'Forest', '#1B5E3B'),
      (10, 'Cropland', '#B07CC6'), (90, 'Bare land', '#BDBDBD'), (80, 'Artificial surface', '#000000'),
      (50, 'Wetland', '#35978F'), (60, 'Water body', '#0B2C6B')]
out = {}


# ------------------------------------------------------------------ helpers
def rings(geom):
    if geom['type'] == 'Polygon':
        return [np.asarray(r) for r in geom['coordinates']]
    if geom['type'] == 'MultiPolygon':
        return [np.asarray(r) for p in geom['coordinates'] for r in p]
    return []


def load_ne(name, keep=None):
    feats = json.load(open(os.path.join(NE, name + '.geojson')))['features']
    return [f for f in feats if keep is None or keep(f['properties'])]


def outer_rings(geom):
    if geom['type'] == 'Polygon':
        return [np.asarray(geom['coordinates'][0])]
    return [np.asarray(p[0]) for p in geom['coordinates']]


def crop_box(ax, lon, lat):
    ax.set_xlim(*lon)
    ax.set_ylim(*lat)
    ax.set_aspect(ASPECT)


lonfmt = lambda x, _=None: f'{abs(x):.0f}°W' if x < 0 else f'{x:.0f}°E'  # noqa: E731
latfmt = lambda y, _=None: f'{y:.0f}°N'  # noqa: E731

# ------------------------------------------------------------------ data
REF, DEM, LCV, CRS, SED, MOHO = (c.astype(float) for c in load_rasters())
iy = slice(int((35 - 33) * 120), int((40 - 33) * 120))
ix = slice(int((-110 + 112) * 120), int((-102 + 112) * 120))
EXT = [-110.0, -102.0, 35.0, 40.0]


def crop(a):
    return a[iy, ix]


sta = np.loadtxt(GRAV, usecols=(0, 1))
slat, slon = sta[:, 0], sta[:, 1] - 360.0
out['n_stations'] = int(len(sta))
states = load_ne('ne_50m_admin_1_states_provinces_lakes', lambda p: p.get('adm0_a3') in ('USA', 'CAN', 'MEX'))
countries = load_ne('ne_50m_admin_0_countries_lakes')
land = load_ne('ne_50m_land')
lakes = load_ne('ne_50m_lakes')

# ------------------------------------------------------------------ Fig. 3
fig = plt.figure(figsize=(DOUBLE, 2.55))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.22)

# (a) location
ax = fig.add_subplot(gs[0])
LONA, LATA = (-126, -66), (23.5, 50)
ax.add_patch(Rectangle((LONA[0], LATA[0]), LONA[1] - LONA[0], LATA[1] - LATA[0], fc='#DCEBF5', ec='none', zorder=0))
ax.add_collection(PolyCollection([r[:, :2] for f in land for r in outer_rings(f['geometry'])],
                                 fc='#E9E9E9', ec='none', zorder=1))
ax.add_collection(PolyCollection([r[:, :2] for f in lakes for r in outer_rings(f['geometry'])],
                                 fc='#DCEBF5', ec='none', zorder=2))
ax.add_collection(LineCollection([r[:, :2] for f in states for r in rings(f['geometry'])],
                                 colors='#9A9A9A', linewidths=0.3, zorder=3))
ax.add_collection(LineCollection([r[:, :2] for f in countries for r in rings(f['geometry'])],
                                 colors='#4D4D4D', linewidths=0.5, zorder=4))
ax.add_patch(Rectangle((EXT[0], EXT[2]), EXT[1] - EXT[0], EXT[3] - EXT[2], fc='none', ec='k', lw=1.0, ls='--',
                       zorder=5))
crop_box(ax, LONA, LATA)
ax.set_xticks([-120, -110, -100, -90, -80, -70])
ax.set_yticks([25, 30, 35, 40, 45, 50])
ax.xaxis.set_major_formatter(plt.FuncFormatter(lonfmt))
ax.yaxis.set_major_formatter(plt.FuncFormatter(latfmt))
for s in ['top', 'right']:
    ax.spines[s].set_visible(True)
ax.text(-106.0, 40.6, 'Study area', ha='center', va='bottom', fontsize=6.5, zorder=6)
panel(ax, 'a', x=0.0, y=1.02)
ax.texts[-1].set_ha('left')

# (b) topography + stations (no admin boundaries / state labels)
ax = fig.add_subplot(gs[1])
im = ax.imshow(crop(DEM), origin='lower', extent=EXT, cmap=ELEV_CMAP, interpolation='nearest', rasterized=True,
               vmin=900, vmax=4300)
ax.scatter(slon, slat, s=0.15, c=C['lsc'], alpha=0.5, lw=0, rasterized=True, label='Gravity station')
geo_axes(ax)
ax.set_aspect(ASPECT * 0.88)  # slightly widen horizontal axis vs geographic aspect
cb = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02, extend='max')
cb.set_label('MERIT elevation (m)')
ax.legend(handles=[plt.Line2D([], [], ls='none', marker='o', ms=2.5, mfc=C['lsc'], mec='none',
                              label=f'Gravity station (n = {len(sta):,})')],
          loc='lower right', bbox_to_anchor=(1.0, 1.0), fontsize=6, frameon=False, borderpad=0.1, handletextpad=0.2)
panel(ax, 'b', x=0.0, y=1.02)
ax.texts[-1].set_ha('left')
save(fig, 'fig3_study_area')

# ------------------------------------------------------------------ Fig. 4 (2×3, colorbars below)
# Nested gridspec keeps every map box identical; colorbars live in a fixed cax row.
fig = plt.figure(figsize=(DOUBLE, 5.1))
outer = fig.add_gridspec(2, 1, hspace=0.36)
elev_lim = (900, 4300)
specs = [('a', crop(DEM), 'MERIT DEM (m)', ELEV_CMAP, elev_lim),
         ('b', crop(REF), 'REF (m)', ELEV_CMAP, elev_lim),
         ('c', None, None, None, None),
         ('d', crop(CRS), 'Crustal thickness (km)', 'magma', None),
         ('e', crop(SED), 'Sediment thickness (km)', 'magma', None),
         ('f', -crop(MOHO), 'Moho depth (km)', 'magma', None)]
map_axes, mappables = {}, {}
for row in range(2):
    # leave room under maps for lon labels (bottom row) + narrow colorbars
    hs = 0.38 if row == 1 else 0.28
    inner = outer[row].subgridspec(1, 3, wspace=0.22)
    for col in range(3):
        k = row * 3 + col
        letter, F, lab, cm, lim = specs[k]
        ax = fig.add_subplot(inner[col])
        map_axes[letter] = ax
        if letter == 'c':
            L = crop(LCV).astype(int)
            codes = [c for c, _, _ in LC]
            lut = np.full(256, -1, int)
            for i, c in enumerate(codes):
                lut[c] = i
            idx = lut[L]
            assert (idx >= 0).all(), np.unique(L[idx < 0])
            # RGB array (not ListedColormap): avoids blank panel (c) in some PDF viewers
            # after axes.set_position; colorbar still uses a discrete ScalarMappable.
            rgb = np.asarray([to_rgb(col) for _, _, col in LC], float)[idx]
            im = ax.imshow(rgb, origin='lower', extent=EXT, interpolation='nearest',
                           rasterized=True)
            pct = {name: 100 * (L == c).mean() for c, name, _ in LC}
            out['fig4c_class_pct'] = {n: round(v, 2) for n, v in pct.items()}
            sm = plt.cm.ScalarMappable(
                cmap=ListedColormap([col for _, _, col in LC]),
                norm=BoundaryNorm(np.arange(-0.5, len(LC)), len(LC)))
            sm.set_array([])
            mappables[letter] = (sm, 'c', pct)
        else:
            kw = dict(vmin=lim[0], vmax=lim[1]) if lim else {}
            im = ax.imshow(F, origin='lower', extent=EXT, cmap=cm, interpolation='nearest',
                           rasterized=True, **kw)
            mappables[letter] = (im, lab, lim)
            out[f'fig4{letter}'] = dict(min=float(F.min()), max=float(F.max()), mean=float(F.mean()))
        # avoid 102°W|110°W clash between adjacent bottom panels; minor ticks every 1°
        geo_axes(ax, left=(col == 0), bottom=(row == 1), xt=[-109, -106, -103])
        ax.set_xticks(np.arange(-110, -101.9, 1), minor=True)
        ax.tick_params(axis='x', which='minor', length=1.8, width=0.5)
        panel(ax, letter, x=0.0, y=1.02)
        ax.texts[-1].set_ha('left')
# lock map boxes, then add narrow colorbars in figure coordinates
fig.canvas.draw()
for ref, others in (('a', 'bc'), ('d', 'ef')):
    p0 = map_axes[ref].get_position()
    for letter in others:
        p = map_axes[letter].get_position()
        map_axes[letter].set_position([p.x0, p0.y0, p0.width, p0.height])
# refresh clip paths so rasterized images are not blank in PDF after set_position
for ax in map_axes.values():
    for artist in ax.get_images():
        artist.set_clip_path(ax.patch)
fig.canvas.draw()
# full map width, thin vertical thickness
CB_H, CB_GAP = 0.012, 0.050
for letter, ax in map_axes.items():
    mp = ax.get_position()
    cax = fig.add_axes([mp.x0, mp.y0 - CB_GAP - CB_H, mp.width, CB_H])
    im, lab, extra = mappables[letter]
    if letter == 'c':
        cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=np.arange(len(LC)))
        short = ['Grass', 'Shrub', 'Forest', 'Crop', 'Bare', 'Artif.', 'Wet', 'Water']
        pct = extra
        cb.ax.set_xticklabels([f'{s}\n{pct[LC[i][1]]:.0f}%' for i, s in enumerate(short)], fontsize=4.0)
        cb.set_label('GlobeLand30 class (area)', fontsize=7)
    else:
        cb = fig.colorbar(im, cax=cax, orientation='horizontal',
                          extend='max' if extra else 'neither')
        cb.set_label(lab, fontsize=7)
        cb.ax.tick_params(labelsize=6)
save(fig, 'fig4_input_channels')
json.dump(out, open(FIG / 'fig3_fig4_stats.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
