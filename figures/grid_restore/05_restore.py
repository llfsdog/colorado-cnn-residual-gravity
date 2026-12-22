#!/usr/bin/env python3
"""Step 5 - restore on the 576,000 nodes and station sanity checks.

  g(node)   = res_LSC(node) + g_GGM(node, h) + RTM_DNN(node, H)          [mGal]
  h         = H + zeta,  H = MERIT 3" (orthometric), zeta = EIGEN-6C4 height anomaly d/o 2190 (GrafLab, at H)
  g_GGM     = GrafLab Gravity_sa, EIGEN-6C4, d/o 2159, WGS84, at (lat, lon, h)
  dg(node)  = g - gamma(lat, h)  (gravity disturbance; final field)
  gamma     = gamma0(lat) * [1 - 2/a (1 + f + m - 2 f sin^2 lat) h + 3 h^2 / a^2]
  gamma0    = gamma_e (1 + k sin^2 lat) / sqrt(1 - e^2 sin^2 lat)   (WGS84 Somigliana)

Station checks (57,114 stations of the label table after iterative 3 sigma):
  dg_obs = g_obs - gamma(lat, h_sta)
  restored grid fields interpolated bilinearly to the stations, compared with dg_obs (all stations and
  the 11,423 random-split seed-42 test stations, which the LSC grid did not use), per component, and
  against EIGEN-6C4 alone (dg_GGM at the station from the station GrafLab run).
"""
import os
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from common.spatial_split import remove_outliers_iteratively, make_split  # noqa: E402
from inputs import GRID, GRAFLAB, SAMPLE, ZETA_STATIONS as ZETA_STA, GRAVITY as GRAV  # noqa: E402

NCHUNK = 24

A_WGS, F_WGS = 6378137.0, 1 / 298.257223563
M_WGS = 0.00344978650684
GE, K_SOM, E2 = 9.7803253359, 0.00193185265241, 0.00669437999013


def gamma(lat_deg, h):
    s2 = np.sin(np.radians(lat_deg)) ** 2
    g0 = GE * (1 + K_SOM * s2) / np.sqrt(1 - E2 * s2)
    return g0 * (1 - 2 / A_WGS * (1 + F_WGS + M_WGS - 2 * F_WGS * s2) * h + 3 * h ** 2 / A_WGS ** 2) * 1e5  # mGal


def st(x):
    x = np.asarray(x, float)
    return dict(n=int(x.size), mean=float(x.mean()), std=float(x.std()), rms=float(np.sqrt(np.mean(x ** 2))),
                min=float(x.min()), max=float(x.max()), p95_abs=float(np.percentile(np.abs(x), 95)))


# ------------------------------------------------------------------ grid
g = np.load(os.path.join(GRID, 'grid_nodes.npz'))
lat, lon, H = g['lat'], g['lon'], g['H']
LON, LAT = np.meshgrid(lon, lat)
zeta = np.load(os.path.join(GRID, 'zeta_nodes.npy'))
gin, gout = [], []
for c in range(NCHUNK):
    gin.append(np.loadtxt(os.path.join(GRAFLAB, f'in/gsa_c{c:02d}.dat')))
    gout.append(np.loadtxt(os.path.join(GRAFLAB, f'out/gsa_c{c:02d}.txt')))
gin, gout = np.vstack(gin), np.vstack(gout)
assert gout.shape[0] == 576000
dpos = np.abs(gout[:, :3] - gin).max(0)
assert dpos[0] < 1e-6 and dpos[1] < 1e-6 and dpos[2] < 1e-3, dpos
assert np.allclose(gin[:, 0], LAT.ravel(), atol=1e-7) and np.allclose(gin[:, 1] - 360, LON.ravel(), atol=1e-7)
h = gin[:, 2].reshape(LAT.shape)
assert np.allclose(h, H + zeta, atol=1e-3)
gGGM = gout[:, 3].reshape(LAT.shape)
rtm = np.load(os.path.join(GRID, 'rtm_dnn_nodes.npz'))['rtm'].astype(float)
L = np.load(os.path.join(GRID, 'lsc_nodes_alldata.npz'))       # FINAL product: LSC from all 57,114 stations
L42 = np.load(os.path.join(GRID, 'lsc_nodes.npz'))             # held-out check: train+val of random seed 42
res = L['res_pred'].astype(float)
sig = L['sigma_lsc'].astype(float)
gam = gamma(LAT, h)
res42_grid = L42['res_pred'].astype(np.float32)
gtot = res + gGGM + rtm
dg = gtot - gam
dgGGM = gGGM - gam
np.savez_compressed(os.path.join(GRID, 'restored_grid.npz'), lat=lat, lon=lon, H_merit=H.astype(np.float32),
                    zeta=zeta.astype(np.float32), h=h.astype(np.float32), g_ggm=gGGM, rtm_dnn=rtm.astype(np.float32),
                    res_lsc=res.astype(np.float32), sigma_lsc=sig.astype(np.float32), res_lsc_seed42=res42_grid, gamma_h=gam, g=gtot,
                    dg=dg.astype(np.float32), dg_ggm=dgGGM.astype(np.float32))
# ascii product: lat lon H zeta h dg sigma_lsc
np.savetxt(os.path.join(GRID, 'restored_gravity_disturbance_30s.txt'),
           np.column_stack([LAT.ravel(), LON.ravel(), H.ravel(), zeta.ravel(), h.ravel(), dg.ravel(), sig.ravel()]),
           fmt='%.6f %.6f %.2f %.3f %.2f %.3f %.3f',
           header='lat(deg) lon(deg) H_MERIT(m) zeta(m) h(m) delta_g(mGal) sigma_LSC_formal(mGal); '
                  'row-major, lat ascending (35..39.991667), lon ascending (-110..-102.008333), 30"')
grid_stats = {k: st(v) for k, v in dict(res_lsc_seed42=L42['res_pred'].astype(float),
                                         res_alldata_minus_seed42=res - L42['res_pred'], H=H, zeta=zeta, h=h, g_ggm=gGGM, dg_ggm=dgGGM, rtm_dnn=rtm, res_lsc=res,
                                         sigma_lsc=sig, dg=dg, dg_minus_dg_ggm=dg - dgGGM).items()}

# ------------------------------------------------------------------ stations
raw = pd.read_csv(SAMPLE)
d = remove_outliers_iteratively(raw, 'res_g')          # keeps the row index of the label table
assert len(d) == 57114, len(d)
zs = np.loadtxt(ZETA_STA)
gr = np.loadtxt(GRAV)
Hs = gr[d.index.values, 2]
zeta_s = zs[d.index.values, 3]
assert np.allclose(gr[d.index.values, 0], d.latitude.values, atol=1e-5)
hs = d.height.values
chk_h = np.abs(hs - (Hs + zeta_s)).max()
lat_s, lon_s = d.latitude.values, d.longitude.values
gam_s = gamma(lat_s, hs)
dg_obs = d.g.values - gam_s
dg_ggm_s = d.g_2159.values - gam_s
q = np.column_stack([lat_s, lon_s])
inside = (lat_s <= lat[-1]) & (lon_s <= lon[-1]) & (lat_s >= lat[0]) & (lon_s >= lon[0])


def I(F):
    f = RegularGridInterpolator((lat, lon), F, bounds_error=False, fill_value=np.nan)
    return f(q)


i_dg, i_dgggm, i_rtm, i_res, i_H, i_h = I(dg), I(dgGGM), I(rtm), I(res), I(H), I(h)
res42 = L42['res_pred'].astype(float)
i_res42 = I(res42)
i_dg42 = i_dg - i_res + i_res42          # restored dg with the seed-42 LSC grid (all other terms identical)
kB = float(np.load(os.path.join(GRID, 'rtm_dnn_nodes.npz'))['k'])
sp = make_split(lon_s, lat_s, d.res_g.values, 42, scheme='random')
test = np.zeros(len(d), bool)
test[sp['test']] = True
Ls = np.load(os.path.join(GRID, 'lsc_stations.npz'))
assert np.allclose(Ls['latitude'], lat_s) and np.array_equal(~Ls['in_trval'], test)
La = np.load(os.path.join(GRID, 'lsc_stations_alldata.npz'))
assert np.allclose(La['latitude'], lat_s)

checks = {'n_stations': int(len(d)), 'n_inside_grid': int(inside.sum()),
          'max_abs_h_minus_H_plus_zeta_station_m': float(chk_h),
          'k_bouguer_mgal_per_m': kB}
VAR = {'final_alldata_LSC': (i_dg, i_res, La['res_pred']), 'seed42_trval_LSC': (i_dg42, i_res42, Ls['res_pred'])}
for vname, (IDG, IRES, RDIR) in VAR.items():
    for sub, m in [('all', inside), ('test_seed42', inside & test)]:
        c = {}
        c['H_sta_minus_H_grid_interp_m'] = st(Hs[m] - i_H[m])
        c['A_restored_grid_interp_minus_obs'] = st(IDG[m] - dg_obs[m])
        c['B_restored_heightcorr_minus_obs'] = st(IDG[m] + kB * (Hs[m] - i_H[m]) - dg_obs[m])
        c['C_point_restore_minus_obs'] = st(IRES[m] + dg_ggm_s[m] + i_rtm[m] + kB * (Hs[m] - i_H[m]) - dg_obs[m])
        c['D_eigen6c4_only_minus_obs'] = st(dg_ggm_s[m] - dg_obs[m])
        c['E_eigen6c4_plus_classicalRTM_minus_obs'] = st(dg_ggm_s[m] + d.rtm_ga.values[m] - dg_obs[m])
        c['comp_dgGGM_grid_interp_minus_station'] = st(i_dgggm[m] - dg_ggm_s[m])
        c['comp_RTM_dnn_grid_interp_minus_classical'] = st(i_rtm[m] - d.rtm_ga.values[m])
        c['comp_RTM_dnn_heightcorr_minus_classical'] = st(i_rtm[m] + kB * (Hs[m] - i_H[m]) - d.rtm_ga.values[m])
        c['comp_res_LSC_grid_interp_minus_obs'] = st(IRES[m] - d.res_g.values[m])
        c['comp_res_LSC_direct_minus_obs'] = st(RDIR[m] - d.res_g.values[m])
        checks[f'{vname}|{sub}'] = c
checks['note'] = ('final_alldata_LSC: every station is in-sample (fit check only). seed42_trval_LSC|test_seed42: '
                  'held-out stations not used by that LSC grid = independent accuracy check.')
out = dict(grid=grid_stats, stations=checks,
           gamma_formula='gamma0*(1-2/a*(1+f+m-2f sin^2 phi)*h+3h^2/a^2), gamma0 Somigliana WGS84',
           wgs84=dict(a=A_WGS, f=F_WGS, m=M_WGS, gamma_e=GE, k=K_SOM, e2=E2))
json.dump(out, open(os.path.join(GRID, 'restore_stats.json'), 'w'), indent=1)
np.savez_compressed(os.path.join(GRID, 'restore_station_check.npz'), lat=lat_s, lon=lon_s, H=Hs, h=hs,
                    dg_obs=dg_obs, dg_ggm_sta=dg_ggm_s, i_dg=i_dg, i_dg_ggm=i_dgggm, i_rtm=i_rtm, i_res=i_res, i_H=i_H,
                    i_res_seed42=i_res42, i_dg_seed42=i_dg42,
                    rtm_classical=d.rtm_ga.values, res_obs=d.res_g.values, test=test)
for sub in [k for k in checks if '|' in k]:
    print('==', sub)
    for k, v in checks[sub].items():
        print(f'  {k:48s} mean {v["mean"]:+8.3f} std {v["std"]:7.3f} rms {v["rms"]:7.3f}  n={v["n"]}')
for k, v in grid_stats.items():
    print(f'grid {k:18s} min {v["min"]:+10.3f} max {v["max"]:+10.3f} mean {v["mean"]:+10.3f} std {v["std"]:8.3f}')
