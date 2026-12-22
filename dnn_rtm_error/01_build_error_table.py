#!/usr/bin/env python
"""Step 1: rebuild the DNN-RTM (DNN_pro) test-set error table with terrain covariates.

- Reproduces the sampling / split of the DNN-RTM experiment
  (df.sample(100000, random_state=42); train_test_split(test_size=0.2, random_state=20))
  and checks it against the saved test CSV / prediction files.
- Re-implements the saved DNN_pro Keras network in numpy (6x Dense-256 tanh + linear)
  from colorado_model_dnn_pro.keras (HDF5) and colorado_scaler.pkl, verifies it reproduces
  colorado_predictions_dnn_pro.txt, and additionally predicts the 99,494 points of
  Input_Data_Ground.txt that were never sampled (independent hold-out, used as a robustness set).
- Terrain roughness = std of MERIT DEM elevations in a 0.6 deg (72 px @ 30") moving window,
  same definition as in the CNN uncertainty analysis (Terrain.tiff page 0, 3" -> 30" by
  [::10, ::10], origin -112E/33N, uniform_filter), evaluated on the full Terrain.tiff extent
  (33-42N, 112-100W) so no edge padding is needed inside 35-40N, 110-102W.
Inputs (read-only): $CRG_DATA/dnn_rtm/ and $CRG_DATA/terrain/Terrain.tiff.
Outputs: $CRG_RESULTS/dnn_rtm_error/.
"""
import os, sys, pickle, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import DATA, RESULTS  # noqa: E402
import numpy as np, pandas as pd, h5py, tifffile
from scipy.ndimage import uniform_filter
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
PROG = str(DATA / 'dnn_rtm')
OUT = str(RESULTS / 'dnn_rtm_error')
os.makedirs(OUT, exist_ok=True)

cols = ['z1_lon', 'z1_lat', 'z1_ref', 'z1_h', 'z1_slope', 'dg']
df_all = pd.read_csv(f'{PROG}/Input_Data_Ground.txt', sep=r'\s+', header=None)
df_all.dropna(inplace=True)
df_all.columns = cols
print('Input_Data_Ground rows:', len(df_all))
df = df_all.sample(n=100000, random_state=42)
x = df[cols[:5]]; y = df[['dg']]
x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=20)

# --- check against saved files
csv = pd.read_csv(f'{PROG}/colorado_test_data_with_predictions.csv')
y_act = np.loadtxt(f'{PROG}/colorado_test_actual.txt')
y_pro = np.loadtxt(f'{PROG}/colorado_predictions_dnn_pro.txt')
y_dnn = np.loadtxt(f'{PROG}/colorado_predictions_dnn.txt')
assert len(csv) == len(x_te) == len(y_act) == len(y_pro) == 20000
d_lon = np.abs(csv.z1_lon.values - x_te.z1_lon.values).max()
d_lat = np.abs(csv.z1_lat.values - x_te.z1_lat.values).max()
d_dg = np.abs(csv.dg.values - y_te.dg.values).max()
d_act = np.abs(y_act - y_te.dg.values).max()
print(f'split reproduction: max|dlon|={d_lon:.2e} max|dlat|={d_lat:.2e} max|ddg|={d_dg:.2e} max|dactual|={d_act:.2e}')
assert max(d_lon, d_lat, d_dg, d_act) < 1e-6, 'split not reproduced'

# --- numpy forward pass of DNN_pro
f = h5py.File(f'{PROG}/colorado_model_dnn_pro.keras', 'r')
W = []
for name in ['dense_7', 'dense_8', 'dense_9', 'dense_10', 'dense_11', 'dense_12', 'dense_13']:
    g = f['model_weights'][name][name]
    W.append((g['kernel:0'][()].astype(np.float64), g['bias:0'][()].astype(np.float64)))
scaler = pickle.load(open(f'{PROG}/colorado_scaler.pkl', 'rb'))

def predict(X):
    a = (X - scaler.mean_) / scaler.scale_
    for i, (k, b) in enumerate(W):
        a = a @ k + b
        if i < len(W) - 1:
            a = np.tanh(a)  # dropout inactive at inference
    return a[:, 0]

p_np = predict(x_te.values.astype(np.float64))
d_pred = np.abs(p_np - y_pro)
print(f'numpy re-implementation vs saved DNN_pro predictions: max|d|={d_pred.max():.2e} mGal, mean|d|={d_pred.mean():.2e}')
assert d_pred.max() < 0.05  # observed 0.034 max, 0.0024 mean: saved .keras weights vs TF predict; negligible vs 0.9 mGal error

# never-sampled points (independent of training)
unsampled = df_all.drop(index=df.index)
p_un = predict(unsampled[cols[:5]].values.astype(np.float64))
print('never-sampled points:', len(unsampled))

# --- roughness from Terrain.tiff (page 0 = DEM), 30" grid
with tifffile.TiffFile(str(DATA / 'terrain' / 'Terrain.tiff')) as tif:
    dem_raw = tif.pages[0].asarray()[::10, ::10].astype(np.float64)
# Terrain.tiff rows run from 42N (row 0) southwards; reverse them so that row index = (lat - 33) * 120.
dem = dem_raw[::-1]
print('DEM 30" shape', dem.shape)
RES = 30.0; LON0, LAT0 = -112.0, 33.0
win = int(round(0.6 / (RES / 3600)))  # 72
m1 = uniform_filter(dem, size=win, mode='nearest')
m2 = uniform_filter(dem ** 2, size=win, mode='nearest')
rough = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
np.save(os.path.join(OUT, 'roughness_30s_full.npy'), rough.astype(np.float32))

def sample(grid, lon, lat):
    i = np.floor((lat - LAT0) * 3600 / RES).astype(int)
    j = np.floor((lon - LON0) * 3600 / RES).astype(int)
    return grid[i, j]

def table(X, dg_true, dg_pred, tag):
    t = pd.DataFrame({'lon': X.z1_lon.values, 'lat': X.z1_lat.values,
                      'ref': X.z1_ref.values, 'h': X.z1_h.values, 'slope': X.z1_slope.values,
                      'dg_true': dg_true, 'dg_pred': dg_pred})
    t['e'] = t.dg_pred - t.dg_true
    t['dh'] = t.h - t.ref
    t['rough'] = sample(rough, t.lon.values, t.lat.values)
    t['dem30_at_pt'] = sample(dem, t.lon.values, t.lat.values)
    t.to_csv(os.path.join(OUT, f'error_table_{tag}.csv'), index=False, float_format='%.6f')
    print(tag, len(t), 'RMSE', np.sqrt(np.mean(t.e ** 2)), 'corr(h, DEM30 sampled)', np.corrcoef(t.h, t.dem30_at_pt)[0, 1])
    return t

table(x_te, y_te.dg.values, y_pro, 'test20k')
table(unsampled[cols[:5]], unsampled.dg.values, p_un, 'unsampled100k')
t_dnn = pd.DataFrame({'e_dnn_plain': y_dnn - y_te.dg.values})
t_dnn.to_csv(os.path.join(OUT, 'error_test20k_plainDNN.csv'), index=False, float_format='%.6f')
print('plain DNN RMSE', np.sqrt(np.mean(t_dnn.e_dnn_plain ** 2)))
