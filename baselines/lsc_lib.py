"""Shared helpers for the kNN / LSC reference methods.

Conventions
-----------
* Sphere of radius R_EARTH = 6371.0 km; point positions are taken ON this sphere
  (station heights are NOT used in the covariance -> 2-D isotropic covariance in
  the spherical distance psi).  Distances are reported in km = R * psi.
* All covariances in mGal^2, distances in km.
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import SPLITS  # noqa: E402
from common.spatial_split import load_clean_sample  # noqa: E402

R_EARTH = 6371.0
SEEDS = [42, 123, 456, 789, 2024]
SCHEMES = ['random', 'block']
NMIN_TR = 2160          # EIGEN-6C4 removed to d/o 2159
B_TR = 24.0             # Tscherning-Rapp model 4 constant


# --------------------------------------------------------------------------- geometry
def xyz_km(lon, lat):
    lo, la = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return R_EARTH * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def chord_to_arc_km(ch):
    """chord length (km) -> great-circle distance (km)."""
    return 2.0 * R_EARTH * np.arcsin(np.clip(ch / (2.0 * R_EARTH), 0.0, 1.0))


# Split names under splits/: identical index sets are used by the CNN and all reference methods.
SPLIT_DIRS = {'random': 'random', 'block': 'block'}


def load_split(name, seed, splits_dir=None):
    """Index arrays {'train','val','test'} into the cleaned sample table (splits/<name>/seed_<seed>.npz)."""
    z = np.load(os.path.join(splits_dir or SPLITS, name, f'seed_{seed}.npz'))
    return {k: z[f'idx_{k}'] for k in ('train', 'val', 'test')}


def get_split(d, seed, scheme, use_val=True):
    sp = load_split(SPLIT_DIRS[scheme], seed)
    assert max(sp['train'].max(), sp['val'].max(), sp['test'].max()) < len(d), 'split does not match the sample table'
    tr = np.r_[sp['train'], sp['val']] if use_val else sp['train']
    return np.sort(tr), np.sort(sp['test'])


# --------------------------------------------------------------------------- metrics
def metrics(y, p):
    from sklearn.metrics import mean_squared_error, r2_score
    e = p - y
    return {'n': int(len(y)), 'rmse': float(np.sqrt(mean_squared_error(y, p))),
            'r2': float(r2_score(y, p)), 'bias': float(e.mean()),
            'mae': float(np.abs(e).mean()), 'std_err': float(e.std())}


# --------------------------------------------------------------------------- empirical covariance
def empirical_cov(xyz, y, dmax_km=600.0, h_km=0.25, chunk=1500):
    """Pair-binned empirical isotropic covariance of (zero-mean) y.

    Returns dict with fine-bin sums (bin k = [k h, (k+1) h)), self-pairs excluded,
    plus C0 = mean(y^2) (zero-lag value incl. noise)."""
    import torch
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '8')))
    nb = int(np.ceil(dmax_km / h_km))
    X = torch.as_tensor(xyz, dtype=torch.float64)
    Y = torch.as_tensor(y, dtype=torch.float64)
    s_c = torch.zeros(nb + 1, dtype=torch.float64)
    s_n = torch.zeros(nb + 1, dtype=torch.float64)
    s_d = torch.zeros(nb + 1, dtype=torch.float64)
    n = len(y)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        # only j > i (upper triangle) -> each pair counted once
        Xj, Yj = X[i0 + 1:], Y[i0 + 1:]
        ch = torch.cdist(X[i0:i1], Xj)
        d = 2.0 * R_EARTH * torch.arcsin(torch.clamp(ch / (2 * R_EARTH), 0, 1))
        jj = torch.arange(i0 + 1, n).unsqueeze(0)
        ii = torch.arange(i0, i1).unsqueeze(1)
        keep = (jj > ii) & (d < dmax_km)
        k = torch.clamp((d / h_km).long(), max=nb)
        prod = Y[i0:i1].unsqueeze(1) * Yj.unsqueeze(0)
        kk = k[keep]
        s_c += torch.bincount(kk, weights=prod[keep], minlength=nb + 1)
        s_n += torch.bincount(kk, minlength=nb + 1).double()
        s_d += torch.bincount(kk, weights=d[keep], minlength=nb + 1)
    return {'h_km': h_km, 'sum_c': s_c.numpy()[:nb], 'npair': s_n.numpy()[:nb],
            'sum_d': s_d.numpy()[:nb], 'C0': float(np.mean(np.asarray(y) ** 2)), 'N': int(n)}


def rebin(ec, width_km, dmax_km):
    """Aggregate fine bins into bins of width_km; returns centre (mean pair dist), C, npair."""
    f = int(round(width_km / ec['h_km']))
    nb = int(round(dmax_km / width_km))
    sc = ec['sum_c'][:nb * f].reshape(nb, f).sum(1)
    sn = ec['npair'][:nb * f].reshape(nb, f).sum(1)
    sd = ec['sum_d'][:nb * f].reshape(nb, f).sum(1)
    ok = sn > 0
    return sd[ok] / sn[ok], sc[ok] / sn[ok], sn[ok]


def cov_landmarks(d, c, c0):
    """correlation length xi (C = C0/2, linear interp) and first zero crossing."""
    def cross(level):
        prev_d, prev_c = 0.0, c0
        for di, ci in zip(d, c):
            if ci <= level:
                return float(prev_d + (prev_c - level) / (prev_c - ci) * (di - prev_d)) if prev_c != ci else float(di)
            prev_d, prev_c = di, ci
        return float('nan')
    return cross(0.5 * c0), cross(0.0)


# --------------------------------------------------------------------------- covariance models
def legendre_sum(psi_rad, coef, nmin):
    """sum_{n=nmin}^{nmin+len(coef)-1} coef[n-nmin] P_n(cos psi) via forward recurrence."""
    x = np.cos(np.asarray(psi_rad, float))
    p0, p1 = np.ones_like(x), x.copy()
    for n in range(1, nmin):              # bring up to P_{nmin-1}, P_{nmin}
        p0, p1 = p1, ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
    out = coef[0] * p1
    for m in range(1, len(coef)):
        n = nmin + m - 1
        p0, p1 = p1, ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
        out += coef[m] * p1
    return out


def tr_degree_variances(A, depth_km, nmin=NMIN_TR, B=B_TR, tol=1e-10, nmax_cap=400000):
    """Tscherning-Rapp (1974) model 4 gravity-anomaly degree variances, n >= nmin.

    sigma_n = A (n-1)/((n-2)(n+B)) s^(n+2),  s = (R_B/R)^2,  R_B = R - depth.
    Series truncated where s^(n-nmin) < tol (relative); returns (n array, sigma_n)."""
    s = ((R_EARTH - depth_km) / R_EARTH) ** 2
    ln_s = np.log(s)
    nmax = int(min(nmax_cap, nmin + np.ceil(np.log(tol) / ln_s)))
    n = np.arange(nmin, nmax + 1, dtype=float)
    sig = A * (n - 1) / ((n - 2) * (n + B)) * np.exp((n + 2) * ln_s)
    return n, sig


class LegendreBank:
    """Precomputed P_n(cos psi_k), n = nmin..nmax, for a fixed set of distances (fast fitting)."""

    def __init__(self, d_km, nmin=NMIN_TR, nmax=200000):
        self.d_km = np.asarray(d_km, float)
        x = np.cos(self.d_km / R_EARTH)
        self.nmin, self.nmax = nmin, nmax
        P = np.empty((nmax - nmin + 1, len(x)), dtype=np.float64)
        p0, p1 = np.ones_like(x), x.copy()
        for n in range(1, nmin):
            p0, p1 = p1, ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
        P[0] = p1
        for m in range(1, nmax - nmin + 1):
            n = nmin + m - 1
            p0, p1 = p1, ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
            P[m] = p1
        self.P = P

    def tr_cov(self, A, depth_km):
        n, sig = tr_degree_variances(A, depth_km, nmin=self.nmin, nmax_cap=self.nmax)
        truncated = len(sig) == (self.nmax - self.nmin + 1)   # series hit the bank limit
        return sig @ self.P[:len(sig)], truncated


def gm2_cov(d, C0, alpha):
    x = np.asarray(d, float) / alpha
    return C0 * (1 + x) * np.exp(-x)


def hirvonen_cov(d, C0, d0):
    return C0 / (1 + (np.asarray(d, float) / d0) ** 2)


GM2_XI_FACTOR = 1.6783469900166612   # (1+x)e^-x = 1/2


# --------------------------------------------------------------------------- covariance lookup table
def make_table(model, params, dmax_km=300.0, step_km=0.02):
    """Uniform lookup table C(d) for d in [0, dmax]; beyond dmax C := 0."""
    d = np.arange(int(round(dmax_km / step_km)) + 1) * step_km
    if model == 'tr4':
        n, sig = tr_degree_variances(params['A'], params['depth_km'])
        c = legendre_sum(d / R_EARTH, sig, int(n[0]))
    elif model == 'covfit':   # alpha * GGM error degree variances (n<=2159) + TR4 (n>=2160)
        n, sig = tr_degree_variances(params['A'], params['depth_km'])
        c = legendre_sum(d / R_EARTH, sig, int(n[0]))
        e = np.load(params['eps_file'])
        c += params['alpha'] * legendre_sum(d / R_EARTH, e['eps'], int(e['n'][0]))
    elif model == 'gm2':
        c = gm2_cov(d, params['C0'], params['alpha_km'])
    elif model == 'hirvonen':
        c = hirvonen_cov(d, params['C0'], params['d0_km'])
    else:
        raise ValueError(model)
    return {'step': step_km, 'c': c, 'dmax': dmax_km, 'd': d}


# --------------------------------------------------------------------------- moving-window LSC
def _lsc_chunk(args):
    (Xq, Xd, yd, nbr_idx, table_c, step, noise_var, batch) = args
    import torch
    torch.set_num_threads(1)
    tc = torch.as_tensor(table_c, dtype=torch.float64)
    ntab = len(table_c)

    def cfun(dist):  # dist: tensor of great-circle km
        u = dist / step
        i0 = torch.clamp(u.floor().long(), max=ntab - 2)
        fr = u - i0.double()
        val = tc[i0] * (1 - fr) + tc[i0 + 1] * fr
        return torch.where(u >= ntab - 1, torch.zeros_like(val), val)

    Xd_t = torch.as_tensor(Xd, dtype=torch.float64)
    yd_t = torch.as_tensor(yd, dtype=torch.float64)
    nq = len(Xq)
    pred = np.empty(nq)
    var = np.empty(nq)
    c00 = float(table_c[0])
    for b0 in range(0, nq, batch):
        b1 = min(nq, b0 + batch)
        idx = torch.as_tensor(nbr_idx[b0:b1])
        P = Xd_t[idx]                                   # (B,K,3)
        q = torch.as_tensor(Xq[b0:b1], dtype=torch.float64).unsqueeze(1)  # (B,1,3)
        dPP = 2 * R_EARTH * torch.arcsin(torch.clamp(torch.cdist(P, P) / (2 * R_EARTH), 0, 1))
        dqP = 2 * R_EARTH * torch.arcsin(torch.clamp(torch.cdist(q, P) / (2 * R_EARTH), 0, 1))
        Cpp = cfun(dPP)
        Cpp.diagonal(dim1=1, dim2=2).add_(noise_var)
        cq = cfun(dqP).transpose(1, 2)                  # (B,K,1)
        L, info = torch.linalg.cholesky_ex(Cpp)
        if bool((info > 0).any()):                      # jitter fallback
            Cpp.diagonal(dim1=1, dim2=2).add_(1e-6 * c00)
            L = torch.linalg.cholesky(Cpp)
        rhs = torch.cat([yd_t[idx].unsqueeze(2), cq], dim=2)   # (B,K,2)
        sol = torch.cholesky_solve(rhs, L)
        pred[b0:b1] = (cq[:, :, 0] * sol[:, :, 0]).sum(1).numpy()
        var[b0:b1] = c00 - (cq[:, :, 0] * sol[:, :, 1]).sum(1).numpy()
    return pred, var


def lsc_predict(lon_q, lat_q, lon_d, lat_d, y_d, table, noise_sd, k=400,
                n_jobs=24, batch=32, chunk=2000):
    """Moving-window simple-kriging LSC on zero-mean data y_d.

    For every query point the k nearest data points (great-circle) are used:
    s_hat = c^T (C + sigma^2 I)^-1 y,  sigma_LSC^2 = C(0) - c^T (C + sigma^2 I)^-1 c.
    Returns (signal prediction, formal error sigma_LSC, window radius km)."""
    from scipy.spatial import cKDTree
    from multiprocessing import get_context
    Xd, Xq = xyz_km(lon_d, lat_d), xyz_km(lon_q, lat_q)
    tree = cKDTree(Xd)
    dist, nbr = tree.query(Xq, k=k, workers=n_jobs)
    rad = chord_to_arc_km(dist[:, -1])
    tasks = []
    for c0 in range(0, len(Xq), chunk):
        c1 = min(len(Xq), c0 + chunk)
        tasks.append((Xq[c0:c1], Xd, np.asarray(y_d, float), nbr[c0:c1].astype(np.int64),
                      table['c'], table['step'], noise_sd ** 2, batch))
    with get_context('fork').Pool(n_jobs) as pool:
        res = pool.map(_lsc_chunk, tasks, chunksize=1)
    pred = np.concatenate([r[0] for r in res])
    var = np.concatenate([r[1] for r in res])
    return pred, np.sqrt(np.clip(var, 0, None)), rad


def dump_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
