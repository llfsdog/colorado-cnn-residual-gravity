#!/usr/bin/env python3
"""Computation-point file for the RTM run with TGF at the orthometric station heights.

Output: $CRG_RESULTS/reduction/points/stations_H.txt, 59,303 rows in the order of the gravity file
(= row order of sample.csv), 4 columns read by the TGF driver:
  row_id(1-based)  lon[-180,180] (deg)  lat (deg)  H (m, NGS orthometric height)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import DATA, RESULTS  # noqa: E402

GRAV = DATA / 'gravity' / 'Colorado_gravity_data.dat'
SAMPLE = DATA / 'sample.csv'
OUT = RESULTS / 'reduction' / 'points'


def write_points(path, rid, lon, lat, hgt, header):
    with open(path, 'w') as f:
        # MATLAB load() accepts '%' comment lines
        for line in header:
            f.write('% ' + line + '\n')
        for i, x, y, z in zip(rid, lon, lat, hgt):
            f.write(f'{i:d} {x:.6f} {y:.6f} {z:.4f}\n')


def main():
    os.makedirs(OUT, exist_ok=True)
    g = np.loadtxt(GRAV)              # lat, lon(0-360), H, g, ...
    n = g.shape[0]

    lat, lon, H = g[:, 0], g[:, 1] - 360.0, g[:, 2]
    if SAMPLE.exists():
        s = pd.read_csv(SAMPLE)
        assert len(s) == n
        # row alignment checks against sample.csv
        dlat = np.abs(lat - s.latitude.values).max()
        dlon = np.abs(lon - s.longitude.values).max()
        print(f'max|lat_grav - lat_sample| = {dlat:.2e}, max|lon_grav - lon_sample| = {dlon:.2e}')
        assert dlat < 1e-9 and dlon < 1e-9
    print(f'H range {H.min():.2f} .. {H.max():.2f} m; region lon {lon.min()} .. {lon.max()}, '
          f'lat {lat.min()} .. {lat.max()}')
    print('integer bounds used by the TGF driver: '
          f'lon [{np.floor(lon.min()):.0f}, {np.ceil(lon.max()):.0f}], '
          f'lat [{np.floor(lat.min()):.0f}, {np.ceil(lat.max()):.0f}]')

    rid = np.arange(1, n + 1)
    hdr = ['Colorado NGS gravity stations for the TGF RTM (orthometric height H, NGS col3)',
           'source: Colorado_gravity_data.dat',
           'cols: row_id(1-based, = sample.csv row+1) lon(deg,-180..180) lat(deg) H(m)']
    write_points(OUT / 'stations_H.txt', rid, lon, lat, H, hdr)
    print('wrote', OUT / 'stations_H.txt')


if __name__ == '__main__':
    main()
