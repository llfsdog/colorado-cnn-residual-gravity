# External inputs

Place prepared inputs under `CRG_DATA`. `input_manifest.json` identifies the archived author
inputs by workspace-relative source, size and fingerprint. Those locations describe provenance;
they are not paths embedded in the runnable code. Input files are not bundled with this release.

## Minimum CNN data

| Path below CRG_DATA | Contents |
|---|---|
| `sample.csv` | Final 59,303-row label table; `height` is stored H+ζ; `res_g = g − g_2159 − rtm_ga` |
| `terrain/Terrain.tiff` | Page 0 MERIT DEM; page 1 100×100 moving-average REF; north-up 3″, 10800×14400 |
| `GlobeLand30/globeland30_mode3s.tif` | 2010 land cover, majority resampled to the same 3″ grid |
| `Crust1.0/Colorado3s_crsthk.nc` | Crustal thickness, km |
| `Crust1.0/Colorado3s_sedthk.nc` | Sediment thickness, km |
| `Crust1.0/Colorado3s_depthtomoho.nc` | Moho depth, km |

The loader uses every tenth 3″ cell (30″), flips north-up TIFF rows to south-first, and leaves
ascending-latitude netCDF grids unchanged. Every configuration uses the common loader, so
prepare the complete raster set even when some channels are masked. Windows are 72×72 cells.

`sample.csv` columns: `latitude`, `longitude`, `height`, `g`, `normal_gravity`, `rtm_ga`,
`g_2159`, `res_g`, `RTM`. Heights are metres; gravity quantities mGal. `normal_gravity` is
an auxiliary calculated column. `RTM` is a legacy terrain-height auxiliary column, not the
RTM gravity label; it is unused by uniform weighting. Do not replace `res_g` with it.
Cleaning preserves row order and leaves 57,114 stations; saved split indices refer to that order.

## Reduction, restoration and diagnostics

| Path | Source/use |
|---|---|
| `gravity/Colorado_gravity_data.dat` | Original lat, lon in 0–360°, supplied H, observed gravity, survey metadata |
| `ggm/eigen-6c4.gfc` | EIGEN-6C4 coefficients |
| `ggm/caculate_points_ell_h.dat` | Stored lat/lon/H+ζ with original rounding |
| `ggm/Colorado_obsrvd_points_height_anomaly.txt` | GrafLab ζ, functional 22, d/o 0–2190 |
| `ggm/caculate_points_ell_h_g_sa_n2159_lon_249_259_lat_34_41.txt` | GrafLab Gravity_sa, functional 17, d/o 0–2159 |
| `rtm/W110N35_dg.dat` | Production TGF output at supplied H; RTM gravity anomaly in column 7 |
| `rtm/W110N35_dg_ell_h.dat` | Historical alternate RTM height check only |
| `merit/MERIT_2017R1/`, `merit/MERIT_2160/` | SIS-format terrain/reference tiles, as read by `reduction/merit_io.py` |
| `GlobeLand30/globeland30_mosaic_30m.tif` | Mosaic input to `landcover/resample_mode.py` |
| `dnn_rtm/Input_Data_Ground.txt` | 6 columns: longitude, latitude, physical reference height, terrain height, slope, classical RTM |
| `dnn_rtm/PredRTM_Data_Ground.txt` | Same first five features on the surrogate prediction grid; needed only to rerun grid prediction |
| `dnn_rtm/colorado_model_dnn.keras`, `colorado_model_dnn_pro.keras`, `colorado_scaler.pkl` | Legacy trained models and scaler; despite suffix, these model files are HDF5 |
| `dnn_rtm/colorado_test_actual.txt`, `colorado_test_data_with_predictions.csv`, `colorado_predictions_dnn.txt`, `colorado_predictions_dnn_pro.txt` | Archived 20,000-point test data/predictions for error analysis |
| `dnn_rtm/PredRTM_Gravity_anomaly.csv` | Archived surrogate grid, 575,639 valid points; transferred to 576,000 canonical nodes in `grid_restore/02_rtm_to_grid.py` |
| `naturalearth/*.geojson` | 1:50m geography used by input maps |
| `reduction/sample_legacy_ellRTM.csv` | Earlier label table used only by historical `dnn_rtm_error/06_station_expectation.py` |
| `reduction/final/sample_v3_orthoH_final.csv`, `reduction/analysis/n_minus_zeta_stations.csv` | Later reduction audit inputs; not the final CNN sample |
| `height_sensitivity/us_nga_egm96_15.tif`, `us_noaa_g2018u0.tif` | Optional conditional height scenarios; URLs/hashes in `height_grid_sources.json` |

The final manuscript does not identify the source's named vertical datum. H+ζ is an
approximation used by the actual production chain, not proof of datum conversion.
TGF's MERIT_2160 reference and the CNN moving-average REF are different products.

## Providers and external software

- Colorado experiment: [NGS project page](https://geodesy.noaa.gov/GEOID/research/co-cm-experiment/).
- EIGEN-6C4: [ICGEM model service](https://icgem.gfz.de/), [model DOI](https://doi.org/10.5880/ICGEM.2015.1).
- MERIT: [MERIT DEM project](https://global-hydrodynamics.github.io/MERIT_DEM/).
- GlobeLand30: [provider](http://www.globallandcover.com/).
- CRUST1.0: [UCSD model page](https://igppweb.ucsd.edu/~gabi/crust1.html).
- Natural Earth: [data site](https://www.naturalearthdata.com/).
- GrafLab (Bucha and Janák, 2013), TGF/TC_GUI and the SIS DEM reader are external MATLAB
  dependencies. Obtain their compatible code and terrain databases separately.

Provider terms apply to their products. The MIT license in this repository does not relicense them.
