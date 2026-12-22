#!/usr/bin/env python
"""MC-Dropout UQ on the VALIDATION and TEST splits of one trained run (JSTARS revision).

Derived from Project7/experiments_ivb/mc_dropout_uq.py. Changes:
  * works on any run directory written by run_experiment.py (--run-dir); split indices,
    normalisation statistics and channel mask are taken from that run, so the MC inputs
    are exactly the inputs the model was trained/evaluated on (the original script
    recomputed statistics and did not apply the channel mask, fine only for E_all);
  * evaluates the validation split as well, so temperature scaling can be fitted on
    validation (postprocess_day3_calibration.py) - Reviewer 1, comment 6;
  * heteroscedastic runs: total variance = epistemic var_t(mu_t) + aleatoric
    mean_t exp(s_t) (Kendall & Gal 2017, Eq. 9);
  * raster orientation follows the run (run_config.json 'orientation'); the original
    script's grid heights and windows used the legacy (mirrored) row order;
  * terrain roughness (std of the 30" DEM in a 0.6 deg window) is sampled at the
    evaluated points; the full 576,000-point grid (paper Group B) is optional (--grid).
Outputs: <out>/mc_val.npz, mc_test.npz, (mc_grid.npz), mc_summary.json
"""

import argparse
import json
import os
import random
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from scipy.ndimage import uniform_filter

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

from ChannelProcessor import ChannelProcessor  # noqa: E402
from data_loading import apply_channel_mask, check_orientation, load_raster_data, load_samples  # noqa: E402
from run_experiment import LOGVAR_CLAMP, assert_safe_out_dir, load_model_any  # noqa: E402

MC_SAMPLES = 100
CHUNK = 32
LON_MIN, LON_MAX = -110, -102
LAT_MIN, LAT_MAX = 35, 40
GRID_RES_SECONDS = 30
ROUGHNESS_WINDOW_DEG = 0.6


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mc_dropout_predict(model, x_norm, c_norm, mc_samples, device, hetero):
    """MC Dropout with BN frozen (as original). Returns dict of per-point arrays."""
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
    with torch.no_grad():
        x = torch.tensor(x_norm, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
        c = torch.tensor(c_norm, dtype=torch.float32).to(device)
        out = model(x.repeat(mc_samples, 1, 1, 1), c.repeat(mc_samples, 1))
        out = out.reshape(mc_samples, -1, out.shape[1])
        mu = out[:, :, 0]
        res = {
            'pred_mean': mu.mean(dim=0).cpu().numpy(),
            'sigma_epi': mu.std(dim=0, unbiased=False).cpu().numpy(),
        }
        if hetero:
            s = torch.clamp(out[:, :, 1], *LOGVAR_CLAMP)
            res['sigma_ale'] = torch.sqrt(torch.exp(s).mean(dim=0)).cpu().numpy()
    model.eval()
    with torch.no_grad():
        det = model(x, c)
        res['pred_single'] = det[:, 0].cpu().numpy()
        if hetero:
            res['sigma_ale_single'] = torch.exp(0.5 * torch.clamp(det[:, 1], *LOGVAR_CLAMP)).cpu().numpy()
    return res


def run_points(model, pts, data_configs, ch_mean, ch_std, c_mean, c_std, active, slice_wide,
               mc_samples, device, hetero, chunk=CHUNK):
    proc = ChannelProcessor(slice_wide)
    c_norm_all = ((pts - c_mean) / c_std).astype(np.float32)
    acc = {}
    for st in range(0, len(pts), chunk):
        en = min(st + chunk, len(pts))
        if st % (chunk * 50) == 0:
            print(f'  MC chunk {st}:{en} / {len(pts)}', flush=True)
        raw = proc.process_multiple_channels(pts[st:en], data_configs)
        xn = (raw - ch_mean.reshape(1, 1, 1, -1)) / ch_std.reshape(1, 1, 1, -1)
        apply_channel_mask(xn, active)
        r = mc_dropout_predict(model, xn.astype(np.float32), c_norm_all[st:en], mc_samples, device, hetero)
        for k, v in r.items():
            acc.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in acc.items()}
    out['pred_sigma'] = (np.sqrt(out['sigma_epi'] ** 2 + out['sigma_ale'] ** 2)
                         if hetero else out['sigma_epi'])
    return out


def grid_channel_stats(pts, data_configs, slice_wide, chunk=256, skip_channels=()):
    """Group-B statistics over the evaluated points (original compute_channel_stats)."""
    proc = ChannelProcessor(slice_wide)
    n = len(data_configs)
    s1 = np.zeros(n)
    s2 = np.zeros(n)
    cnt = 0
    for st in range(0, len(pts), chunk):
        flat = proc.process_multiple_channels(pts[st:st + chunk], data_configs).reshape(-1, n)
        s1 += flat.sum(0)
        s2 += np.square(flat).sum(0)
        cnt += flat.shape[0]
    mean = s1 / cnt
    std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-12))
    for channel in skip_channels:
        mean[channel], std[channel] = 0.0, 1.0
    return mean, std


def roughness_raster(dem_config, window_deg=ROUGHNESS_WINDOW_DEG):
    res, dem, _, _ = dem_config
    win = max(3, int(round(window_deg * 3600.0 / res)))
    d = dem.astype(np.float64)
    m = uniform_filter(d, size=win, mode='nearest')
    m2 = uniform_filter(d * d, size=win, mode='nearest')
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def sample_raster(points_xy, cfg, raster):
    res, _, lon0, lat0 = cfg
    i = np.floor((points_xy[:, 0] - lon0) * 3600.0 / res).astype(np.int64)
    j = np.floor((points_xy[:, 1] - lat0) * 3600.0 / res).astype(np.int64)
    return raster[j, i]


def summarise(y, r):
    err = np.abs(r['pred_mean'] - y)
    out = {
        'n': int(len(y)),
        'rmse_mc_mean': float(np.sqrt(np.mean((r['pred_mean'] - y) ** 2))),
        'rmse_single': float(np.sqrt(np.mean((r['pred_single'] - y) ** 2))),
        'sigma_mean': float(np.mean(r['pred_sigma'])),
        'pearson_sigma_abs_error': float(stats.pearsonr(r['pred_sigma'], err)[0]),
        'spearman_sigma_abs_error': float(stats.spearmanr(r['pred_sigma'], err)[0]),
    }
    if 'roughness' in r:
        out['pearson_sigma_roughness'] = float(stats.pearsonr(r['pred_sigma'], r['roughness'])[0])
        out['pearson_abs_error_roughness'] = float(stats.pearsonr(err, r['roughness'])[0])
    if 'sigma_ale' in r:
        out['sigma_epi_mean'] = float(np.mean(r['sigma_epi']))
        out['sigma_ale_mean'] = float(np.mean(r['sigma_ale']))
        out['pearson_sigma_epi_abs_error'] = float(stats.pearsonr(r['sigma_epi'], err)[0])
        out['pearson_sigma_ale_abs_error'] = float(stats.pearsonr(r['sigma_ale'], err)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True, help='.../<label>/seed_<s>/Uniform_Weights')
    ap.add_argument('--out', default=None, help='default: <run-dir>/mc_dropout')
    ap.add_argument('--mc-samples', type=int, default=MC_SAMPLES)
    ap.add_argument('--splits', default='val,test')
    ap.add_argument('--grid', action='store_true', help='also run the 576,000-point grid (slow)')
    ap.add_argument('--mc-seed', type=int, default=None, help='default: training seed')
    ap.add_argument('--ckpt', default=None,
                    help='override checkpoint (read-only), e.g. the paper-run E_all seed-42 model; '
                         'run-dir must then describe the same config/seed/split/normalisation')
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    out_dir = assert_safe_out_dir(args.out or os.path.join(run_dir, 'mc_dropout'))
    with open(os.path.join(run_dir, 'run_config.json')) as f:
        cfg = json.load(f)
    set_seed(args.mc_seed if args.mc_seed is not None else cfg['seed'])
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('device', device, '| run', run_dir)

    ckpt = os.path.abspath(args.ckpt) if args.ckpt else os.path.join(run_dir, 'best_model.pth')
    model = load_model_any(ckpt, cfg['slice_wide'])
    hetero = bool(model.hetero)
    active = frozenset(cfg['active_channels'])
    ns = np.load(os.path.join(run_dir, 'norm_stats.npz'))
    sp = np.load(os.path.join(run_dir, 'split_indices.npz'))
    x, y, _, _, _ = load_samples(cfg['sample'])
    # Runs written before the --orientation flag existed were legacy (row 0 assumed 33 N).
    orientation = cfg.get('orientation', 'legacy')
    data_configs, _ = load_raster_data(orientation, cfg.get('landcover', 'legacy'))
    data_configs = data_configs[:cfg.get('in_channels', len(data_configs))]
    assert len(data_configs) == len(ns['ch_mean_train'])
    for part in ('train', 'val', 'test'):
        for channel in cfg.get('skip_norm_channels', []):
            assert ns[f'ch_mean_{part}'][channel] == 0
            assert ns[f'ch_std_{part}'][channel] == 1
    check_orientation(x, data_configs, orientation)
    # roughness and grid heights are indexed from the same (possibly flipped) DEM array,
    # so they are consistent with the CNN inputs in both modes.
    rough = roughness_raster(data_configs[1])

    summary = {'run_dir': run_dir, 'ckpt': ckpt, 'orientation': orientation, 'label': cfg['label'], 'seed': cfg['seed'], 'split': cfg['split'],
               'hetero': hetero, 'mc_samples': args.mc_samples, 'norm_stats': cfg['norm_stats'],
               'roughness_window_deg': ROUGHNESS_WINDOW_DEG}
    for part in [p.strip() for p in args.splits.split(',') if p.strip()]:
        idx = sp[f'idx_{part}']
        pts = x[idx, :3].astype(np.float64)
        print(f'[{part}] n={len(idx)}')
        r = run_points(model, pts, data_configs, ns[f'ch_mean_{part}'], ns[f'ch_std_{part}'],
                       ns[f'coord_mean_{part}'], ns[f'coord_std_{part}'], active, cfg['slice_wide'],
                       args.mc_samples, device, hetero)
        r['roughness'] = sample_raster(pts, data_configs[1], rough)
        np.savez_compressed(os.path.join(out_dir, f'mc_{part}.npz'), idx=idx, longitude=pts[:, 0],
                            latitude=pts[:, 1], height=pts[:, 2], y_true=y[idx], **r)
        summary[part] = summarise(y[idx], r)
        print(json.dumps(summary[part], indent=1))

    if args.grid:
        step = GRID_RES_SECONDS / 3600.0
        lons = np.arange(LON_MIN, LON_MAX, step)
        lats = np.arange(LAT_MIN, LAT_MAX, step)
        lg, tg = np.meshgrid(lons, lats)
        xy = np.column_stack((lg.ravel(), tg.ravel()))
        h = sample_raster(xy, data_configs[1], data_configs[1][1].astype(np.float32))
        pts = np.column_stack((xy, h)).astype(np.float32).astype(np.float64)
        if cfg['norm_stats'] == 'train':
            chm, chs = ns['ch_mean_train'], ns['ch_std_train']
            cm, cs = ns['coord_mean_train'], ns['coord_std_train']
        else:  # paper Group B: statistics of the grid itself
            chm, chs = grid_channel_stats(pts, data_configs, cfg['slice_wide'],
                                         skip_channels=cfg.get('skip_norm_channels', []))
            cm, cs = pts.mean(0), np.where(pts.std(0) < 1e-12, 1.0, pts.std(0))
        r = run_points(model, pts, data_configs, chm, chs, cm, cs, active, cfg['slice_wide'],
                       args.mc_samples, device, hetero)
        r['roughness'] = sample_raster(pts, data_configs[1], rough)
        np.savez_compressed(os.path.join(out_dir, 'mc_grid.npz'), longitude=pts[:, 0],
                            latitude=pts[:, 1], grid_shape=np.array(lg.shape), lon_vals=lons,
                            lat_vals=lats, **r)
        summary['grid'] = {'n': int(len(pts)),
                           'pearson_sigma_roughness': float(stats.pearsonr(r['pred_sigma'], r['roughness'])[0])}

    with open(os.path.join(out_dir, 'mc_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('MC outputs ->', out_dir)


if __name__ == '__main__':
    main()
