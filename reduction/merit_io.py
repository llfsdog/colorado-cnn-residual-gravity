"""Read-only access to the MERIT tiles used by the TGF RTM ($CRG_DATA/merit/MERIT_2017R1, MERIT_2160).

MERIT_2017R1: 5x5 deg tiles, 6000x6000 int16 big-endian, row 0 = north, cell-centred,
              then shifted by -1.5" in lat and lon (shift_lat/shift_lon in the TGF DEM reader), so the
              node of file row i / col j is at  lat = top - (i+1)*3",  lon = left + j*3".
              Values <= -19999 are sea -> 0 (sea=0 in the TGF driver).
MERIT_2160:   10x10 deg tiles, 1200x1200 float32 big-endian, row 0 = north, cell-centred,
              no shift: lat = top - (i+0.5)*30", lon = left + (j+0.5)*30".
"""
import os
import sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import DATA  # noqa: E402

MERIT_ROOT = str(DATA / 'merit')


def _name(lat0, lon0):
    return f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}"


def _region(lat0, lon0):
    return _name(int(np.floor(lat0 / 30) * 30), int(np.floor(lon0 / 30) * 30))


def merit3_mosaic(lat_min, lat_max, lon_min, lon_max):
    """Return (lat_vec ascending, lon_vec ascending, Z[lat, lon]) for MERIT_2017R1 3"."""
    res = 3.0 / 3600
    tiles_lat = range(int(np.floor(lat_min / 5) * 5), int(np.floor(lat_max / 5) * 5) + 1, 5)
    tiles_lon = range(int(np.floor(lon_min / 5) * 5), int(np.floor(lon_max / 5) * 5) + 1, 5)
    rows = []
    for la in tiles_lat:
        cols = []
        for lo in tiles_lon:
            f = os.path.join(MERIT_ROOT, 'MERIT_2017R1', _region(la, lo), _name(la, lo) + '.MER')
            a = np.fromfile(f, dtype='>i2').reshape(6000, 6000)[::-1].astype(np.float32)  # south first
            cols.append(a)
        rows.append(np.hstack(cols))
    Z = np.vstack(rows)
    Z[Z <= -19999] = 0.0
    lat0 = min(tiles_lat)
    lon0 = min(tiles_lon)
    # south-first row k corresponds to file row i = 5999-k of its tile -> lat = tile_bottom + k*res
    lat = lat0 + np.arange(Z.shape[0]) * res
    lon = lon0 + np.arange(Z.shape[1]) * res
    return lat, lon, Z


def merit2160_mosaic(lat_min, lat_max, lon_min, lon_max):
    res = 30.0 / 3600
    tiles_lat = range(int(np.floor(lat_min / 10) * 10), int(np.floor(lat_max / 10) * 10) + 1, 10)
    tiles_lon = range(int(np.floor(lon_min / 10) * 10), int(np.floor(lon_max / 10) * 10) + 1, 10)
    rows = []
    for la in tiles_lat:
        cols = []
        for lo in tiles_lon:
            f = os.path.join(MERIT_ROOT, 'MERIT_2160', _region(la, lo), _name(la, lo) + '.bin')
            a = np.fromfile(f, dtype='>f4').reshape(1200, 1200)[::-1].astype(np.float64)
            cols.append(a)
        rows.append(np.hstack(cols))
    Z = np.vstack(rows)
    Z[Z <= -19999] = 0.0
    lat = min(tiles_lat) + (np.arange(Z.shape[0]) + 0.5) * res
    lon = min(tiles_lon) + (np.arange(Z.shape[1]) + 0.5) * res
    return lat, lon, Z


def interp(lat_v, lon_v, Z, lat, lon, method='linear'):
    f = RegularGridInterpolator((lat_v, lon_v), Z, method=method, bounds_error=True)
    return f(np.column_stack([lat, lon]))


def local_std(lat_v, lon_v, Z, lat, lon, half=5):
    """Std of the 3" DEM in a (2*half+1)^2 window centred on the nearest node (~0.8 km for half=5)."""
    res = lat_v[1] - lat_v[0]
    i = np.rint((lat - lat_v[0]) / res).astype(int)
    j = np.rint((lon - lon_v[0]) / res).astype(int)
    off = np.arange(-half, half + 1)
    ii = i[:, None, None] + off[None, :, None]
    jj = j[:, None, None] + off[None, None, :]
    w = Z[ii, jj]
    return w.reshape(len(lat), -1).std(axis=1)
