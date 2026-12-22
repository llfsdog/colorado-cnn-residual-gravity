"""Train/validation/test splits shared by all methods.

Every method (CNN, kNN, LSC) calls `make_split` on the SAME cleaned sample table, so all
reported RMSE values refer to identical test points.

Two schemes:
  'random'  - stratified random split: 80/20 train/test, then 10% of train as validation
              (72/8/20), stratified on three equal-width classes of the residual,
              sklearn random_state = seed.
  'block'   - spatial blocking: the region is tiled into square blocks of `block_deg`;
              20% of the blocks (chosen by seed) form the test set and 10% of the remaining
              blocks the validation set. Training and validation points closer than
              `buffer_deg` (Chebyshev distance in degrees) to any test point are dropped,
              reducing proximity to test points. A 0.3-degree buffer is a half-window
              width; it does not guarantee zero overlap of two 0.6-degree windows. buffer_deg = 0 gives the
              distance-resolved splits without buffer.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LON0, LAT0 = -110.0, 35.0
DEFAULT_BLOCK_DEG = 0.75   # > 0.6 deg input-window coverage
DEFAULT_BUFFER_DEG = 0.30  # half of the 0.6 deg window
STRAT_CLASSES = 3


def remove_outliers_iteratively(df, column='res_g', threshold=3):
    """Iterative 3-sigma rejection: drop |z| > threshold and repeat until none remain."""
    d = df.copy()
    while True:
        z = (d[column] - d[column].mean()) / d[column].std()
        out = d[np.abs(z) > threshold]
        if out.shape[0] == 0:
            return d
        d = d.drop(out.index)


def block_ids(lon, lat, block_deg=DEFAULT_BLOCK_DEG):
    bx = np.floor((np.asarray(lon) - LON0) / block_deg).astype(int)
    by = np.floor((np.asarray(lat) - LAT0) / block_deg).astype(int)
    return bx * 1000 + by


def _buffer_mask(lon, lat, test_mask, buffer_deg):
    """True for points within buffer_deg (Chebyshev) of any test point."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[lon[test_mask], lat[test_mask]])
    d, _ = tree.query(np.c_[lon, lat], k=1, p=np.inf)
    return d < buffer_deg


def make_split(lon, lat, y, seed, scheme='block', block_deg=DEFAULT_BLOCK_DEG,
               buffer_deg=DEFAULT_BUFFER_DEG, test_frac=0.2, val_frac=0.1):
    """Return dict of integer index arrays {'train','val','test'} into the inputs."""
    lon, lat, y = map(np.asarray, (lon, lat, y))
    idx = np.arange(len(y))
    if scheme == 'random':
        tr, te = train_test_split(idx, test_size=test_frac, random_state=seed,
                                  stratify=pd.cut(y, bins=STRAT_CLASSES))
        tr, va = train_test_split(tr, test_size=val_frac, random_state=seed,
                                  stratify=pd.cut(y[tr], bins=STRAT_CLASSES))
        return {'train': tr, 'val': va, 'test': te}
    if scheme != 'block':
        raise ValueError(scheme)
    rng = np.random.default_rng(seed)
    bid = block_ids(lon, lat, block_deg)
    ub = np.unique(bid)
    rng.shuffle(ub)
    n_te = int(round(test_frac * len(ub)))
    te_b = ub[:n_te]
    rest = ub[n_te:]
    n_va = int(round(val_frac * len(rest)))
    va_b = rest[:n_va]
    te_m = np.isin(bid, te_b)
    va_m = np.isin(bid, va_b)
    tr_m = ~(te_m | va_m)
    if buffer_deg and buffer_deg > 0:
        near = _buffer_mask(lon, lat, te_m, buffer_deg)
        tr_m &= ~near
        va_m &= ~near
    return {'train': idx[tr_m], 'val': idx[va_m], 'test': idx[te_m]}


def load_clean_sample(path):
    """Load the label table and apply the iterative 3-sigma cleaning (row order preserved)."""
    df = pd.read_csv(path)
    return remove_outliers_iteratively(df, 'res_g').reset_index(drop=True)


if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.paths import DATA
    p = sys.argv[1] if len(sys.argv) > 1 else str(DATA / 'sample.csv')
    d = load_clean_sample(p)
    for sch in ['random', 'block']:
        for s in [42, 123, 456, 789, 2024]:
            sp = make_split(d.longitude, d.latitude, d.res_g, s, scheme=sch)
            print(sch, s, {k: len(v) for k, v in sp.items()})
