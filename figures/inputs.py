"""Locations of all inputs read by the figure scripts, and the raster loader for Figs. 3-5.

Raw inputs are read from common.paths.DATA (env CRG_DATA); products of the CNN, baseline and
grid-restore scripts from common.paths.RESULTS (env CRG_RESULTS). Adjust the names here if the
producing scripts are run with other output locations.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATA, RESULTS, SPLITS  # noqa: E402,F401

# ---------------------------------------------------------------- raw inputs (DATA)
SAMPLE = DATA / 'sample.csv'                                  # label table (59,303 stations)
GRAVITY = DATA / 'gravity' / 'Colorado_gravity_data.dat'      # NGS stations: lat, lon (0-360), H, g, ...
TERRAIN = DATA / 'terrain' / 'Terrain.tiff'                   # 3" MERIT DEM (page 0) and REF (page 1)
LANDCOVER = DATA / 'GlobeLand30' / 'globeland30_mode3s.tif'   # GlobeLand30, majority-resampled to 3"
CRUST = DATA / 'Crust1.0'                                     # Colorado3s_{crsthk,sedthk,depthtomoho}.nc
NATURAL_EARTH = DATA / 'naturalearth'                         # Natural Earth 1:50m GeoJSON
DNN_RTM_GRID = DATA / 'dnn_rtm' / 'PredRTM_Gravity_anomaly.csv'          # DNN-RTM on its 30" grid
ZETA_STATIONS = DATA / 'ggm' / 'Colorado_obsrvd_points_height_anomaly.txt'  # GrafLab zeta at stations

# ---------------------------------------------------------------- CNN results (RESULTS)
CNN_RANDOM = RESULTS / 'cnn' / 'random'  # random split (cnn/scripts)
CNN_BLOCK = RESULTS / 'cnn' / 'block'    # spatially blocked split


def cnn_run(split_dir, config, seed):
    return split_dir / config / f'seed_{seed}' / 'Uniform_Weights'


# ---------------------------------------------------------------- baseline results (RESULTS)
BASELINES = RESULTS / 'baselines'
COVARIANCE = BASELINES / 'cov'                                # cov_{random,block}_{seed}.{npz,json}
COV_SUMMARY = BASELINES / 'summary_covariance_per_seed.csv'
LSC_PREDICTIONS = BASELINES / 'lsc' / 'main'                  # pred_{scheme}_{seed}_covfit_0.9.npz
DISTANCE = BASELINES / 'distance'                             # binned_block_pooled.csv, binned_random.csv
EIGEN6C4_ERROR = BASELINES / 'eigen6c4_err_degvar.npz'        # error degree variances (covariance model)

# ---------------------------------------------------------------- grid restore (RESULTS)
GRID = RESULTS / 'grid_restore'
GRAFLAB = GRID / 'graflab'                                    # in/ (GrafLab inputs), out/ (GrafLab outputs)

# ---------------------------------------------------------------- rasters
RES_ARCSEC = 30                 # CNN raster resolution
RASTER_ORIGIN = (-112.0, 33.0)  # lon, lat of row 0 / column 0 (south-west corner)


def load_rasters():
    """The six CNN input channels at 30" (every 10th 3" cell), rows ordered south to north.

    Returns REF, DEM, land cover, crustal thickness, sediment thickness, Moho depth, each
    1080 x 1440 with row 0 at 33 N and column 0 at 112 W.
    """
    import netCDF4
    import tifffile

    m = RES_ARCSEC // 3

    def nc_grid(name):
        with netCDF4.Dataset(CRUST / f'Colorado3s_{name}.nc') as ds:
            for key in ('depthtomoho', '__xarray_dataarray_variable__'):
                if key in ds.variables:
                    return ds.variables[key][:][::m, ::m]
            for var in ds.variables.values():
                if len(var.dimensions) >= 2:
                    return var[:][::m, ::m]
        raise KeyError(name)

    with tifffile.TiffFile(TERRAIN) as tif:
        dem = tif.pages[0].asarray()[::m, ::m]
        ref = tif.pages[1].asarray()[::m, ::m]
    landcover = tifffile.imread(LANDCOVER)[::m, ::m]
    # The GeoTIFFs are stored north-up; the CRUST1.0 grids and all indexing run south to north.
    dem, ref, landcover = (np.ascontiguousarray(np.flipud(a)) for a in (dem, ref, landcover))
    return ref, dem, landcover, nc_grid('crsthk'), nc_grid('sedthk'), nc_grid('depthtomoho')
