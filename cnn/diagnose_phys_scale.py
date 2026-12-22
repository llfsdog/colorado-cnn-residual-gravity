#!/usr/bin/env python
"""Diagnostics of the terrain-gradient physics term (JSTARS revision copy).

Derived from Project7/experiments_ivb/diagnose_phys_scale.py (which computed beta from the
E_all seed-42 checkpoint and wrote into Project7). This copy:
  * geometry (default, CPU-cheap): builds the training triplets exactly as training does
    and reports finite-difference spacings, how many neighbours fall in the same 30" DEM
    cell, and DEM-gradient statistics;
  * --ckpt PATH: additionally computes beta = std(grad pred) / std(grad DEM) from a trained
    checkpoint (same as compute_beta_from_model in training) and the initial L_phys of a
    freshly initialised network.
Writes JSON to --out (must be under cnn_blocked/).
"""

import argparse
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

from data_loading import (  # noqa: E402
    apply_channel_mask, check_orientation, load_raster_data, load_samples, split_data)
from experiment_config import CONFIGS, DEFAULT_SAMPLE, N_CHANNELS, SLICE_WIDE  # noqa: E402
from phys_constraints import (  # noqa: E402
    PhysBatchLoader, compute_beta_from_model, compute_phys_loss_for_batch, prepare_phys_cache)
from run_experiment import (  # noqa: E402
    apply_channel_stats, assert_safe_out_dir, channel_stats, load_model_any, set_seed)
from CNN_tanh import CNNRegressor  # noqa: E402
from ChannelProcessor import ChannelProcessor  # noqa: E402


def pct(v):
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return {}
    q = np.percentile(v, [0, 10, 50, 90, 99, 100])
    return dict(zip(['min', 'p10', 'p50', 'p90', 'p99', 'max'], [float(a) for a in q]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split', choices=['random', 'block'], default='random')
    ap.add_argument('--sample', default=DEFAULT_SAMPLE)
    ap.add_argument('--config', default='E_all')
    ap.add_argument('--ckpt', default=None, help='trained baseline checkpoint for beta')
    ap.add_argument('--norm-stats', choices=['per_split', 'train'], default='per_split')
    ap.add_argument('--orientation', choices=['legacy', 'fixed'], default='fixed')
    ap.add_argument('--out', required=True, help='output JSON path under cnn_blocked/')
    args = ap.parse_args()
    out_dir = assert_safe_out_dir(os.path.dirname(os.path.abspath(args.out)))
    out_path = os.path.join(out_dir, os.path.basename(args.out))

    set_seed(args.seed)
    x, y, _, _, _ = load_samples(args.sample)
    split = split_data(x, y, args.seed, scheme=args.split)
    data_configs, _ = load_raster_data(args.orientation)
    check_orientation(x, data_configs, args.orientation)
    res_s, dem, lon0, lat0 = data_configs[1]

    cache = prepare_phys_cache(split['x_train'], data_configs[1], cache_path=None, force=True)
    pts = split['x_train'][:, :2]
    c, e, n = cache['center_idx'], cache['east_idx'], cache['north_idx']
    col = np.floor((pts[:, 0] - lon0) * 3600.0 / res_s).astype(int)
    row = np.floor((pts[:, 1] - lat0) * 3600.0 / res_s).astype(int)
    g = cache['dem_grad']
    rep = {
        'seed': args.seed, 'split': args.split, 'orientation': args.orientation, 'n_train': int(len(pts)), 'n_triplets': int(len(c)),
        'dem_cell_arcsec': float(res_s),
        'delta_x_m': pct(cache['delta_x_m']), 'delta_y_m': pct(cache['delta_y_m']),
        'east_dlat_deg_abs': pct(np.abs(pts[e, 1] - pts[c, 1])),
        'north_dlon_deg_abs': pct(np.abs(pts[n, 0] - pts[c, 0])),
        'frac_east_same_dem_cell': float(np.mean((col[e] == col[c]) & (row[e] == row[c]))),
        'frac_north_same_dem_cell': float(np.mean((col[n] == col[c]) & (row[n] == row[c]))),
        'frac_dem_grad_exactly_zero': float(np.mean(g == 0)),
        'dem_grad_std_pooled': float(np.std(g)),
        'dem_grad_abs': pct(np.abs(g)),
        'frac_abs_dem_grad_gt_1': float(np.mean(np.abs(g) > 1.0)),
    }

    if args.ckpt:
        proc = ChannelProcessor(SLICE_WIDE)
        xc = proc.process_multiple_channels(split['x_train'], data_configs)
        m, s = channel_stats(xc, N_CHANNELS)
        apply_channel_stats(xc, m, s)
        apply_channel_mask(xc, CONFIGS[args.config]['active_channels'])
        cn = (split['x_train'] - split['x_train'].mean(0)) / split['x_train'].std(0)
        dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        base = load_model_any(args.ckpt, SLICE_WIDE)
        bm = compute_beta_from_model(base, xc, cn, cache, dev)
        set_seed(args.seed)
        init = CNNRegressor(SLICE_WIDE, xc.shape[-1]).to(dev).eval()
        loader = PhysBatchLoader(xc, cn, cache, batch_size=128, shuffle=False)
        with torch.no_grad():
            l0 = compute_phys_loss_for_batch(init, loader.next_batch(dev), beta=bm['beta']).item()
        rep.update({'ckpt': args.ckpt, 'beta': bm['beta'], 'sigma_grad_pred': bm['sigma_res'],
                    'sigma_grad_dem': bm['sigma_dem'], 'initial_l_phys': l0})

    with open(out_path, 'w') as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=1))
    print('->', out_path)


if __name__ == '__main__':
    main()
