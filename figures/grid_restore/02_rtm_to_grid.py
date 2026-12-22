#!/usr/bin/env python3
"""Step 2 - DNN-RTM (dg_pred_dnn_pro) transferred to the canonical 30" nodes.

Source: inputs.DNN_RTM_GRID (DNN-RTM prediction on its own grid)
  575,639 points = 961 lon x 599 lat, lon-major order (lat runs fastest),
  lon -110 .. -102.0032, lat 35.00833 .. 39.98967, spacing ~29.988" (GrafLab-style grid,
  NOT our nodes; rows with NaN reference height at lat 35.0 / 39.998 were dropped upstream).
  z1_h = MERIT 3" surface (orthometric), z1_ref = MERIT_2160.

Transfer ("remove-interpolate-restore" of the Bouguer-plate part):
  R_s   = RTM_dnn - k (z1_h - z1_ref)        smooth part, k from least squares (~2 pi G rho = 0.1119 mGal/m)
  RTM(node) = bilinear(R_s)(node) + k (H_node - Href_node)
  Our lat = 35.0 row lies 30" south of the DNN grid: R_s is taken from the nearest DNN row there.
Validation: decimation test on the DNN grid itself (predict the odd lat/odd lon DNN nodes from the
even ones = 2x coarser spacing, pessimistic) for (a) plain bilinear and (b) the scheme above.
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

from inputs import GRID, DNN_RTM_GRID as SRC  # noqa: E402

d = pd.read_csv(SRC)
lon_u = np.unique(d.z1_lon.values)
lat_u = np.unique(d.z1_lat.values)
nlo, nla = len(lon_u), len(lat_u)
assert nlo * nla == len(d), (nlo, nla, len(d))
A = {c: d[c].values.reshape(nlo, nla).T for c in ['z1_lon', 'z1_lat', 'z1_h', 'z1_ref', 'dg_pred_dnn_pro']}
# verify lon-major order
assert np.allclose(A['z1_lon'], lon_u[None, :]) and np.allclose(A['z1_lat'], lat_u[:, None])
# use the exact linspace-like coordinates (file rounded to 1e-4 / 1e-5 deg)
lonv = np.linspace(lon_u[0], lon_u[-1], nlo)
latv = np.linspace(lat_u[0], lat_u[-1], nla)
print('max |rounded - linspace| lon %.2e lat %.2e deg' % (np.abs(lonv - lon_u).max(), np.abs(latv - lat_u).max()))
rtm = A['dg_pred_dnn_pro']
dH = A['z1_h'] - A['z1_ref']
k = float(np.sum(rtm * dH) / np.sum(dH * dH))
c = np.corrcoef(rtm.ravel(), dH.ravel())[0, 1]
Rs = rtm - k * dH
print(f'k = {k:.5f} mGal/m (2 pi G 2670 = 0.11193); corr(RTM, H-Href) = {c:.4f}; std RTM {rtm.std():.2f}, std R_s {Rs.std():.2f}')

# ---------------- decimation test -----------------
ev_la, ev_lo = np.arange(0, nla, 2), np.arange(0, nlo, 2)
od_la, od_lo = np.arange(1, nla - 1, 2), np.arange(1, nlo - 1, 2)
OLA, OLO = np.meshgrid(latv[od_la], lonv[od_lo], indexing='ij')
q = np.column_stack([OLA.ravel(), OLO.ravel()])
truth = rtm[np.ix_(od_la, od_lo)].ravel()
f_plain = RegularGridInterpolator((latv[ev_la], lonv[ev_lo]), rtm[np.ix_(ev_la, ev_lo)])
f_rs = RegularGridInterpolator((latv[ev_la], lonv[ev_lo]), Rs[np.ix_(ev_la, ev_lo)])
p_plain = f_plain(q)
p_rs = f_rs(q) + k * dH[np.ix_(od_la, od_lo)].ravel()
val = {}
for name, p in [('plain_bilinear', p_plain), ('bouguer_restore', p_rs)]:
    e = p - truth
    val[name] = dict(rms=float(np.sqrt(np.mean(e ** 2))), mean=float(e.mean()), p99_abs=float(np.percentile(np.abs(e), 99)),
                     max_abs=float(np.abs(e).max()))
    print('decimation (60" -> 30") %-16s RMS %.3f mean %+.3f p99|e| %.3f max|e| %.2f mGal' % (name, *val[name].values()))

# ---------------- transfer to canonical nodes -----------------
g = np.load(os.path.join(GRID, 'grid_nodes.npz'))
lat, lon, H, Href = g['lat'], g['lon'], g['H'], g['Href']
LON, LAT = np.meshgrid(lon, lat)
latq = np.clip(LAT, latv[0], latv[-1])   # lat 35.0 row -> nearest DNN row (R_s only)
f = RegularGridInterpolator((latv, lonv), Rs)
Rs_n = f(np.column_stack([latq.ravel(), LON.ravel()])).reshape(LAT.shape)
RTM = Rs_n + k * (H - Href)
f2 = RegularGridInterpolator((latv, lonv), rtm)
RTM_plain = f2(np.column_stack([latq.ravel(), LON.ravel()])).reshape(LAT.shape)
fh = RegularGridInterpolator((latv, lonv), A['z1_h'])
Hdnn = fh(np.column_stack([latq.ravel(), LON.ravel()])).reshape(LAT.shape)
dd = RTM - RTM_plain
print('RTM node: min %.2f max %.2f mean %.3f std %.3f' % (RTM.min(), RTM.max(), RTM.mean(), RTM.std()))
print('scheme - plain bilinear on nodes: mean %+.3f std %.3f max|.| %.2f' % (dd.mean(), dd.std(), np.abs(dd).max()))
print('H_node - bilinear(z1_h): mean %+.2f std %.2f m' % ((H - Hdnn).mean(), (H - Hdnn).std()))
np.savez_compressed(os.path.join(GRID, 'rtm_dnn_nodes.npz'), lat=lat, lon=lon, rtm=RTM.astype(np.float32),
                    rtm_plain_bilinear=RTM_plain.astype(np.float32), k=k)
json.dump(dict(k_mgal_per_m=k, corr_rtm_dH=c, n_src=len(d), src_shape=[nla, nlo], decimation_test=val,
               node_rtm=dict(min=float(RTM.min()), max=float(RTM.max()), mean=float(RTM.mean()), std=float(RTM.std())),
               scheme_minus_plain=dict(mean=float(dd.mean()), std=float(dd.std()), maxabs=float(np.abs(dd).max()))),
          open(os.path.join(GRID, 'rtm_dnn_nodes.json'), 'w'), indent=1)
