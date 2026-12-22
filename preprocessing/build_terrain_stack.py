#!/usr/bin/env python3
"""Portable extraction of the MERIT mosaic/REF cells in data_preprocessing.ipynb.

The published terrain stack remains the numerical reference. REF is the original
100 x 100 scipy uniform_filter (including input dtype and reflect boundaries).
This CNN covariate is distinct from the MERIT_2160 reference used by TGF.
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import uniform_filter


def build(tile_dir, output):
    tiles = [tifffile.imread(tile_dir / f'n{lat}w{lon}_dem.tif')
             for lon in (105, 110, 115) for lat in (30, 35, 40)]
    if any(a.shape != (6000, 6000) for a in tiles):
        raise ValueError('Expected nine native 3-arcsecond, 5-degree MERIT tiles')
    south = np.concatenate([tiles[6][:2400, 3600:], tiles[3][:2400], tiles[0][:2400]], axis=1)
    middle = np.concatenate([tiles[7][:, 3600:], tiles[4], tiles[1]], axis=1)
    north = np.concatenate([tiles[8][3600:, 3600:], tiles[5][3600:], tiles[2][3600:]], axis=1)
    dem = np.concatenate([north, middle, south], axis=0)
    assert dem.shape == (10800, 14400)
    ref = uniform_filter(dem, size=100)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    # Page 2 is the height residual; it is not the gravity RTM used in the labels.
    tifffile.imwrite(output, np.stack([dem, ref, dem-ref]),
                     photometric='minisblack', metadata={'axes': 'ZYX'})
    print(output)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tiles', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    build(args.tiles, args.output)
