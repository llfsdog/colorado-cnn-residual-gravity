#!/usr/bin/env python
"""GlobeLand30 (2010) 30 m mosaic -> 3" grid by MODE (majority) resampling.

Target grid: origin 112 W / 42 N, 1/1200 deg, 10800 rows x 14399 columns, north-up, EPSG:4326
(the grid of the other 3" input rasters). Each 3" cell takes the most frequent class among the
source pixels whose centres fall inside it; ties go to the class of the source pixel nearest to
the cell centre, then to the smaller code; nodata (0) only if all source pixels are nodata.
Class codes are kept as they are (10 cultivated land, 20 forest, 30 grassland, 40 shrubland,
50 wetland, 60 water, 70 tundra, 80 artificial surfaces, 90 bare land, 100 snow and ice).

Input : $CRG_DATA/GlobeLand30/globeland30_mosaic_30m.tif  (mosaic of the GlobeLand30 2010 tiles
        covering 112-102 W, 33-42 N, pure class codes, EPSG:4326)
Output: $CRG_DATA/GlobeLand30/globeland30_mode3s.tif (+ _report.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATA  # noqa: E402

SRC = DATA / 'GlobeLand30' / 'globeland30_mosaic_30m.tif'
OUT = DATA / 'GlobeLand30' / 'globeland30_mode3s.tif'
CODES = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

D = 1 / 1200                      # 3 arc seconds
NY, NX = 10800, 14399
PROFILE = {'driver': 'GTiff', 'dtype': 'uint8', 'nodata': None, 'width': NX, 'height': NY,
           'count': 1, 'crs': CRS.from_epsg(4326), 'transform': from_origin(-112.0, 42.0, D, D),
           'blockysize': 1, 'tiled': False, 'interleave': 'band'}

with rasterio.open(SRC) as s:
    a = s.read(1)
    st = s.transform
assert (st.c, st.f) == (-112.0, 42.0)
dx, dy = st.a, -st.e
lut = np.full(256, -1, np.int64)
for k, c in enumerate(CODES):
    lut[c] = k
assert (lut[np.unique(a)] >= 0).all()
K = len(CODES)

jcol = np.floor((np.arange(a.shape[1]) + 0.5) * dx / D).astype(np.int64)   # target column of each source column
keep = jcol < NX
cn = np.minimum(np.floor((np.arange(NX) + 0.5) * D / dx).astype(np.int64), a.shape[1] - 1)  # nearest source col
out = np.zeros((NY, NX), np.uint8)
nsrc = []
for i in range(NY):
    r0 = int(np.ceil(i * D / dy - 0.5))
    r1 = int(np.ceil((i + 1) * D / dy - 0.5))
    sub = lut[a[r0:r1][:, keep]]
    nsrc.append(r1 - r0)
    cnt = np.bincount((jcol[keep][None, :] * K + sub).ravel(), minlength=NX * K).reshape(NX, K)
    valid = cnt[:, 1:]
    mx = valid.max(1)
    best = valid.argmax(1) + 1
    rn = min(int(np.floor((i + 0.5) * D / dy)), a.shape[0] - 1)
    near = lut[a[rn, cn]]
    tie_near = (near > 0) & (cnt[np.arange(NX), near] == mx)
    best = np.where(tie_near, near, best)
    best = np.where(mx == 0, 0, best)
    out[i] = np.asarray(CODES, np.uint8)[best]

with rasterio.open(OUT, 'w', **PROFILE) as d:
    d.write(out, 1)

sub_area = (slice(2 * 1200, 7 * 1200), slice(2 * 1200, 10 * 1200))   # 35-40 N, 110-102 W (north-up rows)
rep = {'src_rows_per_target_row': [int(min(nsrc)), int(max(nsrc))],
       'codes': sorted(int(v) for v in np.unique(out)),
       'study_area_class_pct': {str(c): float(100 * (out[sub_area] == c).mean()) for c in CODES[1:]}}
json.dump(rep, open(str(OUT).replace('.tif', '_report.json'), 'w'), indent=1)
print(json.dumps(rep, indent=1))
