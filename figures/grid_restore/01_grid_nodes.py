#!/usr/bin/env python3
"""Step 1 - canonical 30" grid nodes + orthometric MERIT heights + GrafLab input chunks.

Grid (exact 30", cell-corner registered, identical to the CNN inference grid np.arange):
    lat_i = 35 + i/120  (i = 0..599)  -> 35.000000 .. 39.991667 N
    lon_j = -110 + j/120 (j = 0..959) -> -110.000000 .. -102.008333 (= 250..257.991667 E)
Node order: row-major, lat ascending (south first), lon ascending within a row  (k = i*960 + j).

H_grid  = MERIT_2017R1 3" (EGM96 orthometric, 5° tiles), bilinear at the node.
Href    = MERIT_2160 (RTM reference surface), bilinear at the node (only used for the RTM interpolation).

Writes (inputs.GRID)
  grid_nodes.npz                            lat, lon (1-D), H, Href (600x960)
  graflab/in/zeta_cNN.dat                   lat  lon(0..360)  H   (GrafLab load-data format, 24 chunks)
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from reduction import merit_io  # noqa: E402  (MERIT_2017R1 / MERIT_2160 tile reader)
from inputs import GRID, GRAFLAB  # noqa: E402

NCHUNK = 24
os.makedirs(GRAFLAB / 'in', exist_ok=True)

lat = 35.0 + np.arange(600) / 120.0
lon = -110.0 + np.arange(960) / 120.0
LON, LAT = np.meshgrid(lon, lat)

mlat, mlon, Z3 = merit_io.merit3_mosaic(34.9, 40.1, -110.1, -101.9)
H = merit_io.interp(mlat, mlon, Z3, LAT.ravel(), LON.ravel()).reshape(LAT.shape)
rlat, rlon, Z2 = merit_io.merit2160_mosaic(34.9, 40.1, -110.1, -101.9)
Href = merit_io.interp(rlat, rlon, Z2, LAT.ravel(), LON.ravel()).reshape(LAT.shape)
print('H   : min %.1f max %.1f mean %.1f' % (H.min(), H.max(), H.mean()))
print('Href: min %.1f max %.1f mean %.1f' % (Href.min(), Href.max(), Href.mean()))
np.savez_compressed(os.path.join(GRID, 'grid_nodes.npz'), lat=lat, lon=lon, H=H, Href=Href)

pts = np.column_stack([LAT.ravel(), LON.ravel() + 360.0, H.ravel()])
for c, idx in enumerate(np.array_split(np.arange(len(pts)), NCHUNK)):
    np.savetxt(os.path.join(GRAFLAB, f'in/zeta_c{c:02d}.dat'), pts[idx], fmt='%.8f %.8f %.3f')
print('chunks written:', NCHUNK, 'points:', len(pts))
