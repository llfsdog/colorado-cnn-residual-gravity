#!/usr/bin/env python3
"""Step 4 - collect zeta (GrafLab Height_anomaly_ell, d/o 2190, at (lat, lon, H)) and write the
Gravity_sa input chunks at the ellipsoidal height h = H + zeta.
Checks that every output row matches its input node (lat, lon, H) before use."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from inputs import GRID, GRAFLAB  # noqa: E402

NCHUNK = 24
zin, zout = [], []
for c in range(NCHUNK):
    zin.append(np.loadtxt(os.path.join(GRAFLAB, f'in/zeta_c{c:02d}.dat')))
    zout.append(np.loadtxt(os.path.join(GRAFLAB, f'out/zeta_c{c:02d}.txt')))
zin, zout = np.vstack(zin), np.vstack(zout)
assert zin.shape[0] == zout.shape[0] == 576000, (zin.shape, zout.shape)
dpos = np.abs(zout[:, :3] - zin).max(0)
print('max |out - in| lat, lon, H:', dpos)
assert dpos[0] < 1e-6 and dpos[1] < 1e-6 and dpos[2] < 1e-3
zeta = zout[:, 3]
print('zeta: min %.3f max %.3f mean %.3f m' % (zeta.min(), zeta.max(), zeta.mean()))
h = zin[:, 2] + zeta
pts = np.column_stack([zin[:, 0], zin[:, 1], h])
np.save(os.path.join(GRID, 'zeta_nodes.npy'), zeta.reshape(600, 960))
for c, idx in enumerate(np.array_split(np.arange(len(pts)), NCHUNK)):
    np.savetxt(os.path.join(GRAFLAB, f'in/gsa_c{c:02d}.dat'), pts[idx], fmt='%.8f %.8f %.4f')
print('gsa chunks written')
