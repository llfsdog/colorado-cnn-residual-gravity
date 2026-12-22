#!/usr/bin/env python3
"""Prepare paired, conditional height scenarios; never alter manuscript inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
from pyproj.enums import TransformDirection
from pyproj.transformer import TransformerGroup
from scipy.ndimage import map_coordinates
from scipy.stats import ks_2samp

from settings import ROOT, DATA, SPLITS, CODE, INPUTS, REDUCTION, GGM_DATA, GRAFLAB, TGF

OLD = REDUCTION
GRAF = GGM_DATA


def stats(x):
    x = np.asarray(x)
    return dict(n=int(x.size), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                rms=float(np.sqrt(np.mean(x*x))), min=float(x.min()), max=float(x.max()),
                median=float(np.median(x)), p95_abs=float(np.quantile(np.abs(x), .95)))


def grid(filename, lon, lat):
    with rasterio.open(INPUTS / filename) as d:
        x = np.asarray(lon).copy()
        if d.bounds.left > 0:
            x %= 360
        col, row = (~d.transform) * (x, np.asarray(lat))
        col -= .5
        row -= .5
        assert col.min() >= 0 and row.min() >= 0
        assert col.max() < d.width - 1 and row.max() < d.height - 1
        return map_coordinates(d.read(1), [row, col], order=1, prefilter=False).astype(float)


def main():
    grav = np.loadtxt(DATA / 'gravity/Colorado_gravity_data.dat')
    ell = np.loadtxt(GRAF / 'caculate_points_ell_h.dat')
    ggm = np.loadtxt(GGM_DATA / 'caculate_points_ell_h_g_sa_n2159_lon_249_259_lat_34_41.txt')
    old = pd.read_csv(OLD / 'final/sample_v3_orthoH_final.csv')
    nz = pd.read_csv(OLD / 'analysis/n_minus_zeta_stations.csv')
    sub = np.loadtxt(CODE / 'sub2000_rows.txt', dtype=int)
    n = len(grav)
    assert n == len(old) == len(ell) == len(ggm) == len(nz) == 59303
    assert len(sub) == len(np.unique(sub)) == 2000
    lat, lon, H = grav[:, 0], grav[:, 1]-360, grav[:, 2]
    np.testing.assert_allclose(old.latitude, lat, atol=1e-9, rtol=0)
    np.testing.assert_allclose(old.longitude, lon, atol=1e-9, rtol=0)
    np.testing.assert_allclose(ell, ggm[:, :3], atol=1e-9, rtol=0)
    np.testing.assert_allclose(old.height, ell[:, 2], atol=1e-9, rtol=0)
    N96 = grid('us_nga_egm96_15.tif', lon, lat)
    h96 = H + N96

    # NAVD88 scenario: choose ITRF2008 epoch 2010.0 as the global-frame realization.
    # The source station frame/epoch is not established. This is an explicit
    # scenario convention, NOT a recovered datum or a claimed true conversion.
    group = TransformerGroup('EPSG:6319', 'EPSG:7911', always_xy=True, allow_ballpark=False)
    assert group.best_available and len(group.transformers) == 1
    base_frame = group.transformers[0]
    # ITRF2008 geog3D is conventionally expressed on GRS80. Use WGS84 ellipsoid
    # at the global endpoint to match GrafLab; the geocentric frame is unchanged.
    definition = base_frame.definition.replace('step inv proj=cart ellps=GRS80',
                                               'step inv proj=cart ellps=WGS84')
    frame = pyproj.Transformer.from_pipeline(definition)
    epochs = np.full(n, 2010.0)
    hnav_global = h96.copy()
    for _ in range(3):
        ln, la, hn, _ = frame.transform(lon, lat, hnav_global, epochs,
                                        direction=TransformDirection.INVERSE)
        N18 = grid('us_noaa_g2018u0.tif', ln, la)
        outlon, outlat, hnav_global, _ = frame.transform(ln, la, H + N18, epochs)
    assert np.max(np.abs(outlon-lon)) < 1e-8
    assert np.max(np.abs(outlat-lat)) < 1e-8
    Hnav_egm96 = hnav_global - N96
    # Verify transformation closure and NOAA's H = h_NAD83 - N18 relation.
    back = frame.transform(outlon, outlat, hnav_global, epochs,
                           direction=TransformDirection.INVERSE)
    closure = np.max(np.abs(np.asarray(back[2]) - N18 - H))
    assert closure < 1e-6, closure
    # Independent interpolation check using PROJ's geoid-grid implementation.
    interpolation_checks = {}
    for name, x, y, ref in [('us_nga_egm96_15.tif', lon, lat, N96),
                            ('us_noaa_g2018u0.tif', np.asarray(ln), np.asarray(la), N18)]:
        t = pyproj.Transformer.from_pipeline(
            '+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad '
            f'+step +proj=vgridshift +grids={INPUTS / name} +multiplier=1 '
            '+step +proj=unitconvert +xy_in=rad +xy_out=deg')
        z = np.asarray(t.transform(x, y, np.zeros(n))[2])
        err = float(np.max(np.abs(z-ref)))
        assert err < 1e-5, (name, err)
        interpolation_checks[name] = err

    df = pd.DataFrame(dict(row_index=np.arange(n), latitude=lat, longitude=lon,
        H_original=H, h_baseline=ell[:, 2], N_EGM96=N96,
        h_egm96=h96, N_GEOID18_NAD83=N18,
        frame_height_shift=hnav_global-(H+N18), h_navd88=hnav_global,
        H_navd88_in_EGM96=Hnav_egm96,
        delta_h_egm96=h96-ell[:, 2], delta_h_navd88=hnav_global-ell[:, 2],
        delta_H_navd88=Hnav_egm96-H, roughness=nz.roughness,
        H_minus_MERIT=H-nz.DEM_MERIT3s, survey_id=grav[:, 4],
        ggm_baseline=ggm[:, 3], rtm_baseline=old.rtm_ga, residual_baseline=old.res_g,
        N_minus_zeta_est=nz.N_minus_zeta, g_observed=grav[:, 3]))
    # First-order values are diagnostics only; the 2,000-point result will use
    # full degree-2159 GrafLab synthesis and direct RTM numerical integration.
    df['delta_res_egm96_first_order'] = .3086 * df.delta_h_egm96
    df.to_csv(ROOT / 'outputs/heights_all_stations.csv', index=False)
    df.iloc[sub].to_csv(ROOT / 'outputs/subset_inputs.csv', index=False)

    for chunk, idx in enumerate(np.array_split(sub, 8)):
        np.savetxt(ROOT / f'points/rows_{chunk}.txt', idx, fmt='%d')
        # Preserve the original rounded GrafLab horizontal inputs exactly.
        # Three groups, in order: baseline, EGM96 scenario, NAVD88 scenario.
        blocks = [ell[idx].copy() for _ in range(3)]
        blocks[1][:, 2] = h96[idx]
        blocks[2][:, 2] = hnav_global[idx]
        np.savetxt(ROOT / f'points/ggm_{chunk}.dat', np.vstack(blocks), fmt='%.12f')
        # Eight unchanged-height regression points per chunk, then scenario points.
        check = idx[:8]
        rtm = np.vstack([np.column_stack([check+1, lon[check], lat[check], H[check]]),
                        np.column_stack([idx+1, lon[idx], lat[idx], Hnav_egm96[idx]])])
        np.savetxt(ROOT / f'points/rtm_{chunk}.dat', rtm,
                   fmt=['%d', '%.9f', '%.9f', '%.9f'])

    coverage = {}
    for key in ['latitude','longitude','H_original','roughness','H_minus_MERIT']:
        full = df[key].values
        small = full[sub]
        coverage[key] = dict(full=stats(full), subset=stats(small),
                             ks_statistic=float(ks_2samp(full, small).statistic))
    # Epoch diagnostic is a separate limitation check, not a change in the
    # retained station coordinates or the requested scenario definition.
    epoch_checks = {}
    for year in [1997., 2020.]:
        hh = frame.transform(ln, la, H + N18, np.full(n, year))[2]
        epoch_checks[str(year)] = stats(np.asarray(hh)-hnav_global)
    audit = dict(n_full=n, n_subset=len(sub), n_chunks=8, subset_seed=20261105,
        chunk_scenarios=['baseline','EGM96 conditional','NAVD88 conditional'],
        frame_base_description=base_frame.description, frame_pipeline=definition,
        frame_epoch=2010., frame_note='ITRF2008 epoch 2010.0, WGS84 ellipsoid endpoint; explicit scenario approximation, not source metadata',
        frame_roundtrip_max_m=float(closure), interpolation_max_error_m=interpolation_checks,
        epoch_height_differences_m=epoch_checks, coverage=coverage,
        height_summary={key:stats(df[key]) for key in ['N_EGM96','N_GEOID18_NAD83',
            'frame_height_shift','delta_h_egm96','delta_h_navd88','delta_H_navd88']},
        versions=dict(numpy=np.__version__, pyproj=pyproj.__version__, proj=pyproj.proj_version_str,
                      rasterio=rasterio.__version__))
    paths = [DATA / 'gravity/Colorado_gravity_data.dat', GRAFLAB / 'GrafLab.m',
             GRAF / 'eigen-6c4.gfc', TGF / 'TC_GUI.m',
             CODE / 'sub2000_rows.txt', OLD / 'final/sample_v3_orthoH_final.csv']
    audit['source_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (ROOT / 'audit/preparation.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit['height_summary'], indent=2))
    print('Preparation and interpolation/frame closure checks passed.')


if __name__ == '__main__':
    main()
