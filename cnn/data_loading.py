"""Load grids, clean samples, and split data (JSTARS revision copy).

Changes vs Project7/experiments_ivb/data_loading.py:
  * load_samples(sample_path) takes the label table path (default data/sample.csv) and
    uses the shared iterative 3-sigma cleaning from revision_jstars/common/spatial_split.py
    (verified identical output).
  * split_data(..., scheme) delegates to spatial_split.make_split. scheme='random'
    reproduces the original two-stage stratified split exactly (ordered arrays; see
    verify_random_split.py); scheme='block' is the spatially blocked hold-out.
"""

import os
import netCDF4 as nc
import numpy as np
import pandas as pd
import tifffile as tiff
import sys

from experiment_config import COMMON_DIR, DEFAULT_SAMPLE

sys.path.insert(0, COMMON_DIR)
from spatial_split import (  # noqa: E402
    DEFAULT_BLOCK_DEG,
    DEFAULT_BUFFER_DEG,
    make_split,
    remove_outliers_iteratively as _shared_remove_outliers,
)

from experiment_config import (
    CLASSES,
    DATA_DIR,
    LON_LAT_ORIGIN,
    LANDCOVER_ONEHOT_CODES,
    RES,
)


def _read_nc_variable(path):
    """Read 2D array from netCDF with variable name fallbacks."""
    with nc.Dataset(path) as ds:
        if 'depthtomoho' in ds.variables:
            return ds.variables['depthtomoho'][:]
        if '__xarray_dataarray_variable__' in ds.variables:
            return ds.variables['__xarray_dataarray_variable__'][:]
        # last resort: first data variable
        for name, var in ds.variables.items():
            if len(var.dimensions) >= 2:
                return var[:]
    raise KeyError(f'No recognized variable in {path}')


def remove_outliers_iteratively(df, column_name, threshold=3):
    """Shared implementation (identical algorithm to the original)."""
    return _shared_remove_outliers(df, column_name, threshold)


ORIENTATIONS = ('legacy', 'fixed')
ORIENTATION_MIN_CORR = 0.9


# land-cover raster on the 3" grid: 'legacy' = the original file, whose resampling interpolated class codes
# (~21% intermediate codes); 'mode' = majority resampling of the 30 m mosaic (revision_jstars/landcover/resample_mode.py)
LANDCOVER_TIFS = {
    'legacy': os.path.join(DATA_DIR, 'GlobeLand30/mosaic_result_resampled.tif'),
    'mode': os.path.join(DATA_DIR, 'GlobeLand30/globeland30_mode3s.tif'),
}


def load_raster_data(orientation='fixed', landcover='mode'):
    """Load 6 ordinal channels or 13 channels with binary mode-resampled land cover.

    orientation='fixed' flips the north-up GeoTIFF arrays (DEM, REF, land cover) so that
    row index = (lat - 33 N) * 3600 / res, the convention used by all indexing code.
    """
    if orientation not in ORIENTATIONS:
        raise ValueError(f'orientation must be one of {ORIENTATIONS}: {orientation}')
    m = RES // 3
    lon_start, lat_start = LON_LAT_ORIGIN

    onehot = landcover == 'mode_onehot'
    raster_key = 'mode' if onehot else landcover
    landcover = tiff.imread(LANDCOVER_TIFS[raster_key])[::m, ::m]

    crsthk = _read_nc_variable(
        os.path.join(DATA_DIR, 'Crust1.0/Colorado3s_crsthk.nc')
    )[::m, ::m]

    sediment = _read_nc_variable(
        os.path.join(DATA_DIR, 'Crust1.0/Colorado3s_sedthk.nc')
    )[::m, ::m]

    dpth2mh = _read_nc_variable(
        os.path.join(DATA_DIR, 'Crust1.0/Colorado3s_depthtomoho.nc')
    )[::m, ::m]

    with tiff.TiffFile(os.path.join(DATA_DIR, 'terrain/Terrain.tiff')) as tif:
        dem = tif.pages[0].asarray()[::m, ::m]
        reference = tif.pages[1].asarray()[::m, ::m]

    if orientation == 'fixed':
        landcover = np.ascontiguousarray(np.flipud(landcover))
        dem = np.ascontiguousarray(np.flipud(dem))
        reference = np.ascontiguousarray(np.flipud(reference))
        # crsthk / sediment / dpth2mh (CRUST1.0 netCDF, latitude ascending) unchanged

    data_configs = [
        (RES, reference, lon_start, lat_start),
        (RES, dem, lon_start, lat_start),
        (RES, landcover, lon_start, lat_start),
        (RES, crsthk, lon_start, lat_start),
        (RES, sediment, lon_start, lat_start),
        (RES, dpth2mh, lon_start, lat_start),
    ]

    shapes = {
        'landcover': landcover.shape,
        'crsthk': crsthk.shape,
        'sediment': sediment.shape,
        'moho': dpth2mh.shape,
        'dem': dem.shape,
        'reference': reference.shape,
    }
    if onehot:
        unexpected = set(np.unique(landcover)) - {0, *LANDCOVER_ONEHOT_CODES}
        if unexpected:
            raise ValueError(f'Unexpected GlobeLand30 codes: {sorted(unexpected)}')
        binary_configs = [
            (RES, (landcover == code).astype(np.uint8), lon_start, lat_start)
            for code in LANDCOVER_ONEHOT_CODES
        ]
        data_configs = data_configs[:2] + binary_configs + data_configs[3:]
    return data_configs, shapes


def check_orientation(points_xyz, data_configs, orientation, log=print):
    """corr(DEM value of the 30" cell containing each point, point height column).

    Uses the same floor indexing as ChannelProcessor / phys_constraints (the centre
    pixel of each input window). Asserts > ORIENTATION_MIN_CORR under 'fixed'.
    """
    res, dem, lon0, lat0 = data_configs[1]
    i = np.floor((points_xyz[:, 0] - lon0) * 3600.0 / res).astype(np.int64)
    j = np.floor((points_xyz[:, 1] - lat0) * 3600.0 / res).astype(np.int64)
    h_dem = dem[j, i].astype(np.float64)
    h = points_xyz[:, 2].astype(np.float64)
    r = float(np.corrcoef(h_dem, h)[0, 1])
    med = float(np.median(np.abs(h_dem - h)))
    log(f'[orientation={orientation}] corr(centre-pixel DEM, height)={r:.4f} '
        f'median|DEM-height|={med:.1f} m (n={len(h)})')
    if orientation == 'fixed' and not r > ORIENTATION_MIN_CORR:
        raise AssertionError(f'DEM/height correlation {r:.4f} <= {ORIENTATION_MIN_CORR} '
                             f'under orientation=fixed: raster rows are mis-ordered')
    return r, med


def load_samples(sample_path=DEFAULT_SAMPLE):
    """Load CSV, remove outliers, return x, y, stratify bins (same as original).

    x columns: longitude, latitude, height, RTM (row order of the cleaned table).
    """
    df = pd.read_csv(sample_path)
    df1 = remove_outliers_iteratively(df, 'res_g')

    min_val = df1['res_g'].min()
    max_val = df1['res_g'].max()
    interval_width = (max_val - min_val) / CLASSES
    bins = [min_val + i * interval_width for i in range(CLASSES + 1)]

    x = df1[['longitude', 'latitude', 'height', 'RTM']].values
    y = df1['res_g'].values
    return x, y, bins, df.shape[0], df1.shape[0]


def split_data(x, y, seed, scheme='random', block_deg=DEFAULT_BLOCK_DEG,
               buffer_deg=DEFAULT_BUFFER_DEG, subset=None, split_file=None):
    """Split via spatial_split.make_split; returns the same dict as the original.

    Extra keys: idx_train/idx_val/idx_test (row indices into the cleaned table).
    subset: optional int, keep at most `subset` points per part (CPU smoke tests only).
    """
    if split_file:
        with np.load(split_file) as f:
            sp = {k: f[f'idx_{k}'].copy() for k in ('train', 'val', 'test')}
    else:
        sp = make_split(x[:, 0], x[:, 1], y, seed, scheme=scheme,
                        block_deg=block_deg, buffer_deg=buffer_deg)
    if subset:
        rng = np.random.default_rng(seed)
        for k in ('train', 'val', 'test'):
            if len(sp[k]) > subset:
                keep = np.sort(rng.choice(len(sp[k]), size=subset, replace=False))
                sp[k] = sp[k][keep]
    out = {}
    for part in ('train', 'val', 'test'):
        idx = sp[part]
        out[f'x_{part}'] = x[idx, :3]
        out[f'x_{part}_rtm'] = x[idx, 3]
        out[f'y_{part}'] = y[idx]
        out[f'idx_{part}'] = idx
    return out


def apply_channel_mask(channel_array, active_channels):
    """Zero out disabled channels after channel_norm."""
    n_channels = channel_array.shape[-1]
    if not set(active_channels).issubset(range(n_channels)):
        raise ValueError('Active channel index outside input channel dimension')
    if active_channels == frozenset(range(n_channels)):
        return channel_array
    disabled = set(range(n_channels)) - set(active_channels)
    for ch in disabled:
        channel_array[:, :, :, ch] = 0.0
    return channel_array
