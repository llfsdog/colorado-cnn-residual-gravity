#!/usr/bin/env python
"""Permutation importance of the full (E_all) CNN on its TEST split (JSTARS revision).

Derived from Project7/experiments_ivb/run_permutation.py. Same procedure (deterministic forward
pass; a channel group is permuted as whole 72x72 patches across test samples; 20 repetitions;
rng seed = training seed * 10000 + repetition), but the test inputs are rebuilt from the run
directory exactly as mc_dropout_uq.py does (split indices, normalisation statistics and channel
mask of that run, raster orientation of that run), because the new runs do not store
test_channels.npz.
Output: <run-dir>/perm_importance.csv
"""

import argparse
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

from ChannelProcessor import ChannelProcessor  # noqa: E402
from data_loading import apply_channel_mask, check_orientation, load_raster_data, load_samples  # noqa: E402
from experiment_config import N_PERM, PERM_GROUPS  # noqa: E402
from run_experiment import load_model_any  # noqa: E402

CHUNK = 512


def permutation_groups(cfg):
    """Permute the complete categorical vector jointly, preserving valid classes."""
    names = cfg.get('channel_names')
    if not names:
        return PERM_GROUPS
    groups = {
        'landcover': frozenset(i for i, name in enumerate(names)
                              if name == 'landcover' or name.startswith('lc_')),
        'deep': frozenset(i for i, name in enumerate(names)
                         if name in ('crsthk', 'sediment', 'moho')),
    }
    assert groups['landcover'] and groups['deep'], groups
    return groups


def build_inputs(pts, data_configs, ch_mean, ch_std, active, slice_wide):
    proc = ChannelProcessor(slice_wide)
    parts = []
    for st in range(0, len(pts), CHUNK):
        raw = proc.process_multiple_channels(pts[st:st + CHUNK], data_configs)
        xn = (raw - ch_mean.reshape(1, 1, 1, -1)) / ch_std.reshape(1, 1, 1, -1)
        apply_channel_mask(xn, active)
        parts.append(xn.astype(np.float32))
    return np.concatenate(parts)


def predict(model, x, c, device):
    out = []
    with torch.no_grad():
        for st in range(0, len(x), CHUNK):
            xb = torch.tensor(x[st:st + CHUNK]).permute(0, 3, 1, 2).to(device)
            cb = torch.tensor(c[st:st + CHUNK]).to(device)
            out.append(model(xb, cb)[:, 0].cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True, help='.../E_all/seed_<s>/Uniform_Weights')
    ap.add_argument('--n-perm', type=int, default=N_PERM)
    args = ap.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    with open(os.path.join(run_dir, 'run_config.json')) as f:
        cfg = json.load(f)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_model_any(os.path.join(run_dir, 'best_model.pth'), cfg['slice_wide'])
    model.eval()
    active = frozenset(cfg['active_channels'])
    ns = np.load(os.path.join(run_dir, 'norm_stats.npz'))
    idx = np.load(os.path.join(run_dir, 'split_indices.npz'))['idx_test']
    x, y, _, _, _ = load_samples(cfg['sample'])
    orientation = cfg.get('orientation', 'legacy')
    data_configs, _ = load_raster_data(orientation, cfg.get('landcover', 'legacy'))
    data_configs = data_configs[:cfg.get('in_channels', len(data_configs))]
    assert len(data_configs) == len(ns['ch_mean_test'])
    check_orientation(x, data_configs, orientation)

    pts = x[idx, :3].astype(np.float64)
    yt = y[idx]
    xt = build_inputs(pts, data_configs, ns['ch_mean_test'], ns['ch_std_test'], active, cfg['slice_wide'])
    ct = ((pts - ns['coord_mean_test']) / ns['coord_std_test']).astype(np.float32)
    base = float(np.sqrt(np.mean((predict(model, xt, ct, device) - yt) ** 2)))
    print(f"{cfg['label']} seed={cfg['seed']} split={cfg['split']} n_test={len(idx)} baseline RMSE={base:.4f}")

    rows = []
    for group, chans in permutation_groups(cfg).items():
        deltas = []
        for rep in range(args.n_perm):
            rng = np.random.default_rng(cfg['seed'] * 10000 + rep)
            perm = rng.permutation(len(xt))
            xp = xt.copy()
            for ch in sorted(chans):
                xp[:, :, :, ch] = xt[perm, :, :, ch]
            r = float(np.sqrt(np.mean((predict(model, xp, ct, device) - yt) ** 2)))
            deltas.append(r - base)
        rows.append({'config_id': cfg['label'], 'seed': cfg['seed'], 'split': cfg['split'], 'group': group,
                     'rmse_baseline': base, 'delta_rmse_mean': float(np.mean(deltas)),
                     'delta_rmse_std': float(np.std(deltas, ddof=1)), 'n_perm': args.n_perm})
        print(f'  {group}: delta RMSE = {np.mean(deltas):+.4f} +/- {np.std(deltas, ddof=1):.4f}')
    pd.DataFrame(rows).to_csv(os.path.join(run_dir, 'perm_importance.csv'), index=False)


if __name__ == '__main__':
    main()
