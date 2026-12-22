#!/usr/bin/env python
"""IV-B training runner, JSTARS revision copy (cnn_blocked/code).

Derived from Project7/experiments_ivb/run_experiment.py. With
--orientation legacy --split random --norm-stats per_split (and no --hetero; --slice-wide 72
is the default) the data path, split (verified array-identical), model, loss, optimiser
and RNG call order are those of the paper run (_archive_rerun_20260529_165518).
The DEFAULT is --orientation fixed (north-up GeoTIFFs flipped; see data_loading.py),
which corrects the mirrored DEM/REF/land-cover windows of the paper run.

New options
  --split {random,block}   shared revision_jstars/common/spatial_split.make_split
  --sample PATH            label table (default $CRG_DATA/sample.csv)
  --out DIR                results root (must lie under CRG_RESULTS; enforced)
  --hetero                 mean + log-variance head, Gaussian NLL (Kendall & Gal 2017)
  --norm-stats {per_split,train}
                           per_split = paper (each split normalised with its own channel
                           and coordinate mean/std); train = train statistics for all splits
  --phys-lambda L          add the terrain-gradient term with weight L to any config
  --beta-mode {auto,fixed,ckpt} / --fixed-beta / --beta-ckpt
                           how beta is obtained (auto = train a baseline first, as in paper)
  --subset/--epochs/--patience   CPU smoke tests only
"""

import argparse
import hashlib
import json
import os
import pickle
import random
import shutil
import sys
from datetime import datetime

sys.dont_write_bytecode = True  # keep source trees clean (no __pycache__ anywhere)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error, r2_score

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)  # local copies only; Project7 is NOT on the path

from Cal_Weights import calculate_weights  # noqa: E402
from ChannelProcessor import ChannelProcessor  # noqa: E402
from CNN_tanh import CNNRegressor  # noqa: E402
from Plot import plot_error_distribution, plot_regression, plot_residuals  # noqa: E402
from Plot import plot_value_distributions  # noqa: E402
from Train_Model import train_model  # noqa: E402
from utils import evaluate_by_range  # noqa: E402
from phys_constraints import (  # noqa: E402
    PhysBatchLoader,
    compute_beta_from_model,
    compute_phys_loss_for_batch,
    prepare_phys_cache,
)
from data_loading import (  # noqa: E402
    DEFAULT_BLOCK_DEG,
    DEFAULT_BUFFER_DEG,
    ORIENTATIONS,
    apply_channel_mask,
    check_orientation,
    load_raster_data,
    load_samples,
    split_data,
)
from experiment_config import (  # noqa: E402
    BATCH_SIZE,
    CHANNEL_NAMES,
    BLOCKED_ROOT,
    CONFIGS,
    DEFAULT_LR,
    DEFAULT_OUT_ROOT,
    DEFAULT_SAMPLE,
    FIXED_SEEDS,
    LANDCOVER_ONEHOT_CODES,
    NUM_EPOCHS,
    PATIENCE,
    PHYSICS_BETA_MODE,
    PHYSICS_DEFAULT_LAMBDA,
    PROTECTED_DIRS,
    SCHEME_NAME,
    SLICE_WIDE,
    TRAIN_CONFIG_ORDER,
    WEIGHT_SCHEME,
)
from metrics_io import aggregate_master, check_divergence, write_run_row  # noqa: E402

os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '1')
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

LOGVAR_CLAMP = (-10.0, 10.0)


# ----------------------------------------------------------------------------- helpers
def assert_safe_out_dir(path):
    """Refuse outputs outside CRG_RESULTS or inside the input data directory."""
    real = os.path.realpath(os.path.abspath(path))
    root = os.path.realpath(BLOCKED_ROOT)
    for p in PROTECTED_DIRS:
        p = os.path.realpath(p)
        if real == p or real.startswith(p + os.sep):
            raise SystemExit(f'Refusing to write into protected directory: {real}')
    if not (real == root or real.startswith(root + os.sep)):
        raise SystemExit(f'--out must lie under {root}; got {real}')
    os.makedirs(real, exist_ok=True)
    return real


ensure_out_dir = assert_safe_out_dir


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def lam_tag(lam):
    s = f'{float(lam):g}'.replace('.', 'p').replace('+', '')
    return f'l{s}'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WeightedMSELoss(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = torch.tensor(weights, dtype=torch.float32).to(device)

    def forward(self, pred, target):
        return torch.mean(self.weights * (pred - target) ** 2)


class GaussianNLLLoss(nn.Module):
    """Heteroscedastic regression loss (Kendall & Gal 2017, Eq. 8).

    out[:, 0] = mu, out[:, 1] = s = log sigma_ale^2 (clamped for stability).
    L = mean_i 0.5 * [exp(-s_i) (y_i - mu_i)^2 + s_i]   (constant 0.5 log 2pi dropped)
    """

    def forward(self, out, target):
        mu = out[:, :1]
        s = torch.clamp(out[:, 1:2], *LOGVAR_CLAMP)
        return torch.mean(0.5 * (torch.exp(-s) * (target - mu) ** 2 + s))


def channel_stats(x, n, skip_channels=()):
    """Original continuous statistics; identity transform for binary channels."""
    mean_x = np.zeros((n))
    std_x = np.ones((n))
    for i in range(n):
        if i in skip_channels:
            continue
        mean_x[i] = np.mean(x[:, :, :, i])
        std_x[i] = np.std(x[:, :, :, i])
    return mean_x, std_x


def apply_channel_stats(x, mean_x, std_x, skip_channels=()):
    """In-place, same arithmetic as Preprocessor.channel_norm."""
    for i in range(len(mean_x)):
        if i in skip_channels:
            continue
        x[:, :, :, i] = (x[:, :, :, i] - mean_x[i]) / std_x[i]
    return x


def load_model_any(path, slice_wide):
    sd = torch.load(path, map_location=device)
    if all(k.startswith('module.') for k in sd):
        sd = {k[7:]: v for k, v in sd.items()}
    hetero = sd['fc3.weight'].shape[0] == 2
    m = CNNRegressor(slice_wide, sd['conv1.weight'].shape[1], hetero=hetero).to(device)
    m.load_state_dict(sd)
    return m


# ----------------------------------------------------------------------------- physics
def _build_phys_loaders(exp_folder, split, x_train_ch, x_val_ch, x_train_norm, x_val_norm, data_configs):
    dem_config = data_configs[1]  # channel index 1: DEM
    cache_dir = os.path.join(exp_folder, 'phys_cache')
    train_cache = prepare_phys_cache(
        points_xyz=split['x_train'],
        dem_config=dem_config,
        cache_path=os.path.join(cache_dir, 'train_triplets.npz'),
        force=True,
    )
    val_cache = prepare_phys_cache(
        points_xyz=split['x_val'],
        dem_config=dem_config,
        cache_path=os.path.join(cache_dir, 'val_triplets.npz'),
        force=True,
        allow_empty=True,
    )
    phys_train_loader = PhysBatchLoader(
        x_channel=x_train_ch, x_coord_norm=x_train_norm, phys_cache=train_cache,
        batch_size=BATCH_SIZE, shuffle=True,
    )
    phys_val_loader = PhysBatchLoader(
        x_channel=x_val_ch, x_coord_norm=x_val_norm, phys_cache=val_cache,
        batch_size=BATCH_SIZE, shuffle=False,
    )
    return phys_train_loader, phys_val_loader, train_cache


def _train_baseline_checkpoint_for_beta(exp_folder, x_train_ch, x_val_ch, x_train_norm, x_val_norm,
                                        y_train, y_val, x_train_rtm, bins, num_epochs, patience, lr,
                                        slice_wide):
    """Paper 'auto' beta: train a plain (no-physics, MSE) baseline on the same data first."""
    beta_ckpt_dir = os.path.join(exp_folder, 'beta_calibration')
    os.makedirs(beta_ckpt_dir, exist_ok=True)
    weights, _ = calculate_weights(y_train, x_train_rtm, bins, WEIGHT_SCHEME)
    criterion = WeightedMSELoss(weights=weights)
    model = CNNRegressor(slice_wide, x_train_ch.shape[-1]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    model, history = train_model(
        model=model, x_train=x_train_ch, x_train_coords=x_train_norm, y_train=y_train,
        x_val=x_val_ch, x_val_coords=x_val_norm, y_val=y_val, criterion=criterion,
        optimizer=optimizer, num_epochs=num_epochs, batch_size=BATCH_SIZE, patience=patience,
        exp_folder=beta_ckpt_dir, weight_scheme=WEIGHT_SCHEME, device=device,
    )
    return model, history, beta_ckpt_dir


# ----------------------------------------------------------------------------- training
def run_single_train(weight_scheme, bins, exp_folder, split, data_configs, active_channels, lr,
                     use_physics=False, lambda_phys=PHYSICS_DEFAULT_LAMBDA,
                     beta_mode=PHYSICS_BETA_MODE, fixed_beta=None, beta_ckpt=None,
                     num_epochs=NUM_EPOCHS, patience=PATIENCE, hetero=False,
                     norm_stats='per_split', slice_wide=SLICE_WIDE, skip_norm_channels=()):
    x_train, x_val, x_test = split['x_train'], split['x_val'], split['x_test']
    y_train, y_val, y_test = split['y_train'], split['y_val'], split['y_test']
    x_train_rtm = split['x_train_rtm']

    processor = ChannelProcessor(slice_wide)
    n_channels = len(data_configs)
    # Keep the original float64 continuous statistics. Preallocation only changes
    # memory use, avoiding a second full copy of the 10/13-channel windows.
    preallocate = bool(skip_norm_channels)
    x_train_ch = processor.process_multiple_channels(x_train, data_configs, preallocate=preallocate)
    x_val_ch = processor.process_multiple_channels(x_val, data_configs, preallocate=preallocate)
    x_test_ch = processor.process_multiple_channels(x_test, data_configs, preallocate=preallocate)

    # --- channel normalisation (per_split == Preprocessor.channel_norm on each split)
    stats = {}
    tr_m, tr_s = channel_stats(x_train_ch, n_channels, skip_norm_channels)
    for name, arr in (('train', x_train_ch), ('val', x_val_ch), ('test', x_test_ch)):
        m, s = (tr_m, tr_s) if (norm_stats == 'train' or name == 'train') else channel_stats(arr, n_channels, skip_norm_channels)
        apply_channel_stats(arr, m, s, skip_norm_channels)
        for ch in skip_norm_channels:
            # Check one channel at a time, without copying the entire input.
            if not np.all((arr[..., ch] == 0) | (arr[..., ch] == 1)):
                raise AssertionError(f'{name} one-hot channel {ch} is not binary')
        stats[f'ch_mean_{name}'], stats[f'ch_std_{name}'] = m, s
        print(f'[norm:{norm_stats}] {name} ch_mean={np.round(m, 4)} ch_std={np.round(s, 4)}')

    apply_channel_mask(x_train_ch, active_channels)
    apply_channel_mask(x_val_ch, active_channels)
    apply_channel_mask(x_test_ch, active_channels)

    # --- coordinate normalisation (per_split == Preprocessor.coord_norm on each split)
    c_tr_m, c_tr_s = np.mean(x_train, axis=0), np.std(x_train, axis=0)
    norms = {}
    for name, arr in (('train', x_train), ('val', x_val), ('test', x_test)):
        if norm_stats == 'train' or name == 'train':
            m, s = c_tr_m, c_tr_s
        else:
            m, s = np.mean(arr, axis=0), np.std(arr, axis=0)
        norms[name] = (arr - m) / s
        stats[f'coord_mean_{name}'], stats[f'coord_std_{name}'] = m, s
    x_train_norm, x_val_norm, x_test_norm = norms['train'], norms['val'], norms['test']
    np.savez(os.path.join(exp_folder, 'norm_stats.npz'), norm_mode=norm_stats,
             skip_norm_channels=np.asarray(sorted(skip_norm_channels), dtype=int), **stats)

    phys_train_loader = phys_val_loader = None
    beta_value = None
    beta_meta = {}
    if use_physics:
        phys_train_loader, phys_val_loader, train_phys_cache = _build_phys_loaders(
            exp_folder, split, x_train_ch, x_val_ch, x_train_norm, x_val_norm, data_configs)
        n_trip = int(len(train_phys_cache['center_idx']))
        if beta_mode == 'fixed':
            if fixed_beta is None:
                raise ValueError('beta_mode=fixed needs --fixed-beta')
            beta_value = float(fixed_beta)
            beta_meta = {'beta_mode': 'fixed', 'beta': beta_value, 'sigma_res': np.nan,
                         'sigma_dem': np.nan, 'n_triplets': n_trip}
        elif beta_mode in ('auto', 'ckpt'):
            beta_dir = os.path.join(exp_folder, 'beta_calibration')
            os.makedirs(beta_dir, exist_ok=True)
            if beta_mode == 'auto':
                baseline_model, _, beta_dir = _train_baseline_checkpoint_for_beta(
                    exp_folder, x_train_ch, x_val_ch, x_train_norm, x_val_norm, y_train, y_val,
                    x_train_rtm, bins, num_epochs, patience, lr, slice_wide)
            else:
                if not beta_ckpt or not os.path.isfile(beta_ckpt):
                    raise FileNotFoundError(f'--beta-ckpt not found: {beta_ckpt}')
                baseline_model = load_model_any(beta_ckpt, slice_wide)
            beta_meta = compute_beta_from_model(
                model=baseline_model, x_channel=x_train_ch, x_coord_norm=x_train_norm,
                phys_cache=train_phys_cache, device=device)
            beta_meta['beta_mode'] = beta_mode
            beta_meta['beta_ckpt'] = beta_ckpt if beta_mode == 'ckpt' else os.path.join(beta_dir, 'best_model.pth')
            beta_value = beta_meta['beta']
            with open(os.path.join(beta_dir, 'beta_stats.txt'), 'w') as f:
                f.write(f"beta_mode={beta_mode}\n")
                f.write(f"beta_source_ckpt={beta_meta['beta_ckpt']}\n")
                f.write(f"beta={beta_meta['beta']:.8f}\n")
                f.write(f"sigma_res={beta_meta['sigma_res']:.8f}\n")
                f.write(f"sigma_dem={beta_meta['sigma_dem']:.8f}\n")
                f.write(f"n_triplets={beta_meta['n_triplets']}\n")
            print(f"[beta:{beta_mode}] sigma_grad_res={beta_meta['sigma_res']:.8f}, "
                  f"sigma_grad_dem={beta_meta['sigma_dem']:.8f}, beta={beta_value:.8f}, "
                  f"n_triplets={beta_meta['n_triplets']}")
        else:
            raise ValueError(f'Unsupported beta_mode: {beta_mode}')

    weights, wstats = calculate_weights(y_train, x_train_rtm, bins, weight_scheme)
    with open(os.path.join(exp_folder, 'bin_statistics.txt'), 'w') as f:
        f.write(f'Weight Scheme: {weight_scheme}\n')
        if weight_scheme != 'variance_based':
            f.write(f"Weight statistics: mean={np.mean(wstats['weights']):.4f}, "
                    f"std={np.std(wstats['weights']):.4f}\n")

    model = CNNRegressor(slice_wide, n_channels, hetero=hetero).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = GaussianNLLLoss() if hetero else WeightedMSELoss(weights=weights)

    if use_physics and phys_train_loader is not None and beta_value is not None:
        with torch.no_grad():
            phys_train_loader.reset()
            init_phys_batch = phys_train_loader.next_batch(device=device)
            init_l_phys = compute_phys_loss_for_batch(model, init_phys_batch, beta=beta_value).item()
        with open(os.path.join(exp_folder, 'phys_sanity_stats.txt'), 'w') as f:
            f.write(f"sigma_grad_res={beta_meta.get('sigma_res', np.nan):.8f}\n")
            f.write(f"sigma_grad_dem={beta_meta.get('sigma_dem', np.nan):.8f}\n")
            f.write(f"beta={beta_value:.8f}\n")
            f.write(f"initial_l_phys={init_l_phys:.8f}\n")
            f.write(f"lambda_phys={lambda_phys}\n")
            f.write(f"n_triplets={beta_meta.get('n_triplets', 0)}\n")
        print(f"[phys-init] initial_l_phys={init_l_phys:.8f} @ lambda={lambda_phys:.4f}, beta={beta_value:.8f}")

    t0 = datetime.now()
    model, history = train_model(
        model=model, x_train=x_train_ch, x_train_coords=x_train_norm, y_train=y_train,
        x_val=x_val_ch, x_val_coords=x_val_norm, y_val=y_val, criterion=criterion,
        optimizer=optimizer, num_epochs=num_epochs, batch_size=BATCH_SIZE, patience=patience,
        exp_folder=exp_folder, weight_scheme=weight_scheme, device=device,
        phys_train_loader=phys_train_loader, phys_val_loader=phys_val_loader,
        lambda_phys=lambda_phys if use_physics else 0.0,
        beta=beta_value if beta_value is not None else 1.0,
    )
    train_seconds = (datetime.now() - t0).total_seconds()
    max_val_loss = float(max(history['val_loss'])) if history['val_loss'] else 0.0

    model.eval()
    with torch.no_grad():
        out = model(
            torch.tensor(x_test_ch, dtype=torch.float32).permute(0, 3, 1, 2).to(device),
            torch.tensor(x_test_norm, dtype=torch.float32).to(device),
        ).cpu().numpy()
    y_pred = out[:, 0].flatten()
    extra = {}
    if hetero:
        s = np.clip(out[:, 1], *LOGVAR_CLAMP)
        sigma_ale = np.exp(0.5 * s)
        extra['sigma_ale'] = sigma_ale
        extra['nll_test'] = float(np.mean(0.5 * np.log(2 * np.pi) + 0.5 * s
                                          + 0.5 * (y_test - y_pred) ** 2 / sigma_ale ** 2))

    metrics = {
        'mse': mean_squared_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'r2': r2_score(y_test, y_pred),
        'y_true': y_test, 'y_pred': y_pred,
        'best_epoch': history['best_epoch'], 'max_val_loss': max_val_loss,
        'history': history, 'beta': beta_value, 'beta_meta': beta_meta,
        'lambda_phys': lambda_phys if use_physics else 0.0, 'use_physics': bool(use_physics),
        'train_seconds': train_seconds, 'nll_test': extra.get('nll_test', np.nan),
    }

    np.savez(os.path.join(exp_folder, 'predictions.npz'), y_true=y_test, y_pred=y_pred,
             x_test=x_test, idx_test=split['idx_test'], **({'sigma_ale': extra['sigma_ale']} if hetero else {}))
    np.savez(os.path.join(exp_folder, 'split_indices.npz'), idx_train=split['idx_train'],
             idx_val=split['idx_val'], idx_test=split['idx_test'])
    plot_regression(y_test, y_pred, save_path=os.path.join(exp_folder, 'regression_plot.png'))
    plot_residuals(y_test, y_pred, save_path=os.path.join(exp_folder, 'residuals_plot.png'))
    plot_error_distribution(y_test, y_pred, bins, os.path.join(exp_folder, 'error_distribution.png'))
    plot_value_distributions(x_test, y_test, y_pred, exp_folder)

    range_metrics = evaluate_by_range(y_test, y_pred, bins)
    with open(os.path.join(exp_folder, 'range_metrics.txt'), 'w') as f:
        for metric in range_metrics:
            f.write(f"Range {metric['range']}: RMSE={metric['rmse']:.4f}, R2={metric['r2']:.4f}\n")
    with open(os.path.join(exp_folder, 'history.dat'), 'wb') as f:
        pickle.dump(history, f)
    return metrics


def run_config_seed(config_id, seed, args, lr=None):
    cfg = CONFIGS[config_id]
    active = cfg['active_channels']
    paper_name = cfg['paper_name']
    use_physics = bool(cfg.get('use_physics', False))
    lambda_phys = float(cfg.get('lambda_phys', PHYSICS_DEFAULT_LAMBDA))
    beta_mode = cfg.get('beta_mode', PHYSICS_BETA_MODE)
    fixed_beta = cfg.get('fixed_beta')
    if args.phys_lambda is not None:          # CLI physics overrides/enables the term
        use_physics, lambda_phys = True, float(args.phys_lambda)
        beta_mode = args.beta_mode or 'auto'
        fixed_beta = args.fixed_beta
        paper_name = f'{paper_name} + PhysGrad(MSE,lambda={lambda_phys:g})'
    elif args.beta_mode is not None and use_physics:
        beta_mode, fixed_beta = args.beta_mode, (args.fixed_beta if args.fixed_beta is not None else fixed_beta)
    num_epochs = int(args.epochs if args.epochs is not None else cfg.get('num_epochs', NUM_EPOCHS))
    patience = int(args.patience if args.patience is not None else cfg.get('patience', PATIENCE))
    use_lr = lr if lr is not None else cfg.get('default_lr', DEFAULT_LR)
    beta_ckpt = args.beta_ckpt.format(seed=seed) if args.beta_ckpt else None

    label = config_id
    if args.phys_lambda is not None:
        label += f'_phys_{lam_tag(lambda_phys)}'
    if args.hetero:
        label += '_hetero'
    if args.tag:
        label += f'_{args.tag}'

    exp_folder = os.path.join(args.out, label, f'seed_{seed}', SCHEME_NAME)
    if args.skip_if_done and os.path.isfile(os.path.join(exp_folder, 'metrics_row.csv')):
        if cfg.get('landcover_mode') == 'mode_onehot':
            with open(os.path.join(exp_folder, 'run_config.json')) as handle:
                saved = json.load(handle)
            if (saved.get('landcover') != 'mode_onehot'
                    or saved.get('channel_names') != list(cfg['channel_names'])
                    or sorted(saved.get('active_channels', [])) != sorted(cfg['active_channels'])
                    or sorted(saved.get('skip_norm_channels', [])) != sorted(cfg['skip_norm_channels'])):
                raise ValueError('Incompatible archived inputs. Choose a fresh CRG_RESULTS directory.')
        print(f'Skip existing: {label} seed={seed}')
        return None
    lock = exp_folder + '.lock'
    if args.skip_if_done:
        # atomic claim so that GPU and CPU job arrays can share one task list
        os.makedirs(os.path.dirname(exp_folder), exist_ok=True)
        try:
            os.mkdir(lock)
        except FileExistsError:
            print(f'Skip claimed by another job ({lock}): {label} seed={seed}')
            return None
        with open(os.path.join(lock, 'owner'), 'w') as f:
            f.write(f"{os.uname().nodename} job={os.environ.get('SLURM_JOB_ID')} "
                    f"task={os.environ.get('SLURM_ARRAY_TASK_ID')} {datetime.now().isoformat()}\n")
    try:
        return _train_claimed(args, config_id, cfg, active, paper_name, seed, label, exp_folder, use_lr,
                              use_physics, lambda_phys, beta_mode, fixed_beta, beta_ckpt, num_epochs, patience)
    except BaseException:
        if args.skip_if_done:
            shutil.rmtree(lock, ignore_errors=True)
        raise


def _train_claimed(args, config_id, cfg, active, paper_name, seed, label, exp_folder, use_lr,
                   use_physics, lambda_phys, beta_mode, fixed_beta, beta_ckpt, num_epochs, patience):
    os.makedirs(exp_folder, exist_ok=True)
    set_seed(seed)

    x, y, bins, n_orig, n_clean = load_samples(args.sample)
    landcover_mode = cfg.get('landcover_mode', args.landcover)
    channel_names = cfg.get('channel_names', CHANNEL_NAMES)
    skip_norm_channels = cfg.get('skip_norm_channels', ())
    data_configs, shapes = load_raster_data(args.orientation, landcover_mode)
    data_configs = data_configs[:len(channel_names)]
    assert len(data_configs) == len(channel_names)
    orient_r, orient_med = check_orientation(x, data_configs, args.orientation)
    split = split_data(x, y, seed, scheme=args.split, block_deg=args.block_deg,
                       buffer_deg=args.buffer_deg, subset=args.subset,
                       split_file=args.split_file.format(seed=seed) if args.split_file else None)
    n_parts = {k: int(len(split[f'idx_{k}'])) for k in ('train', 'val', 'test')}

    run_cfg = {
        'config_id': config_id, 'label': label, 'paper_name': paper_name, 'seed': seed,
        'active_channels': sorted(active), 'lr': use_lr, 'use_physics': use_physics,
        'lambda_phys': lambda_phys if use_physics else 0.0, 'beta_mode': beta_mode,
        'fixed_beta': fixed_beta, 'beta_ckpt': beta_ckpt, 'num_epochs': num_epochs,
        'patience': patience, 'split': args.split, 'block_deg': args.block_deg,
        'buffer_deg': args.buffer_deg, 'subset': args.subset, 'sample': os.path.abspath(args.sample),
        'sample_md5': file_md5(args.sample), 'n_samples_raw': int(n_orig),
        'n_samples_cleaned': int(n_clean), 'n_split': n_parts, 'hetero': bool(args.hetero),
        'norm_stats': args.norm_stats, 'slice_wide': args.slice_wide, 'device': str(device),
        'orientation': args.orientation, 'orientation_corr_dem_height': orient_r, 'landcover': landcover_mode,
        'channel_names': channel_names, 'in_channels': len(data_configs),
        'skip_norm_channels': sorted(skip_norm_channels),
        'landcover_onehot_codes': list(LANDCOVER_ONEHOT_CODES) if skip_norm_channels else [],
        'input_dtype': 'float64', 'torch_version': str(torch.__version__),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'orientation_median_abs_diff_m': orient_med,
        'raster_shapes': {k: list(v) for k, v in shapes.items()}, 'fixed_seeds': FIXED_SEEDS,
        'started': datetime.now().isoformat(),
    }
    with open(os.path.join(exp_folder, 'run_config.json'), 'w') as f:
        json.dump(run_cfg, f, indent=2)
    info_path = os.path.join(args.out, label, f'seed_{seed}', 'experiment_info.txt')
    with open(info_path, 'w') as f:
        for k, v in run_cfg.items():
            f.write(f'{k}: {v}\n')

    print(f'Running {label} seed={seed} lr={use_lr} split={args.split} orientation={args.orientation} n={n_parts} '
          f'active={sorted(active)} hetero={args.hetero} norm={args.norm_stats}')
    metrics = run_single_train(
        WEIGHT_SCHEME, bins, exp_folder, split, data_configs, active, use_lr,
        use_physics=use_physics, lambda_phys=lambda_phys, beta_mode=beta_mode,
        fixed_beta=fixed_beta, beta_ckpt=beta_ckpt, num_epochs=num_epochs, patience=patience,
        hetero=args.hetero, norm_stats=args.norm_stats, slice_wide=args.slice_wide,
        skip_norm_channels=skip_norm_channels,
    )

    diverged, reason = check_divergence(metrics['rmse'], metrics['r2'], metrics['max_val_loss'])
    if args.hetero:
        # NLL is not on the MSE scale; apply the val-loss rule to the val MSE instead
        vm = max(metrics['history'].get('val_mse', [0.0]) or [0.0])
        diverged, reason = check_divergence(metrics['rmse'], metrics['r2'], vm)
    row = {
        'config_id': label, 'paper_name': paper_name, 'seed': seed, 'lr': use_lr,
        'rmse': metrics['rmse'], 'r2': metrics['r2'], 'mse': metrics['mse'],
        'best_epoch': metrics['best_epoch'], 'max_val_loss': metrics['max_val_loss'],
        'diverged': diverged, 'diverge_reason': reason, 'exp_folder': exp_folder,
        'timestamp': datetime.now().isoformat(), 'split': args.split, 'hetero': bool(args.hetero),
        'lambda_phys': metrics['lambda_phys'],
        'beta': metrics['beta'] if metrics['beta'] is not None else np.nan,
        'norm_stats': args.norm_stats, 'n_train': n_parts['train'], 'n_val': n_parts['val'],
        'n_test': n_parts['test'], 'nll_test': metrics['nll_test'],
        'train_seconds': metrics['train_seconds'], 'sample_md5': run_cfg['sample_md5'],
        'orientation': args.orientation, 'orientation_corr': orient_r, 'landcover': landcover_mode,
    }
    write_run_row(row, exp_folder)
    aggregate_master(args.out)
    print(f"Done {label} seed={seed} | RMSE={metrics['rmse']:.6f} R2={metrics['r2']:.6f} "
          f"diverged={diverged} {reason} | use_physics={use_physics} "
          f"lambda={metrics['lambda_phys']:.4f} beta={metrics['beta']} "
          f"train_s={metrics['train_seconds']:.0f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description='IV-B training (JSTARS revision copy)')
    parser.add_argument('--config', type=str, help='Config id, e.g. B_dem; comma list allowed')
    parser.add_argument('--all', action='store_true', help='Run the 11 ablation configs')
    parser.add_argument('--seeds', type=str, default=None, help='Comma-separated seeds')
    parser.add_argument('--skip-if-done', action='store_true')
    parser.add_argument('--lr', type=float, default=None, help='Override learning rate')
    parser.add_argument('--split', choices=['random', 'block'], default='random')
    parser.add_argument('--landcover', choices=['legacy', 'mode'], default=os.environ.get('LANDCOVER', 'mode'),
                        help='land-cover raster (see data_loading.LANDCOVER_TIFS)')
    parser.add_argument('--block-deg', type=float, default=DEFAULT_BLOCK_DEG)
    parser.add_argument('--buffer-deg', type=float, default=DEFAULT_BUFFER_DEG)
    parser.add_argument('--sample', default=DEFAULT_SAMPLE, help='label table (CSV)')
    parser.add_argument('--split-file', default=None, help='Saved .npz indices; may contain {seed}')
    parser.add_argument('--out', default=None, help=f'results root (default {DEFAULT_OUT_ROOT}/<split>)')
    parser.add_argument('--hetero', action='store_true', help='mean + log-variance head, Gaussian NLL')
    parser.add_argument('--norm-stats', choices=['per_split', 'train'], default='per_split')
    parser.add_argument('--slice-wide', type=int, default=SLICE_WIDE)
    parser.add_argument('--orientation', choices=list(ORIENTATIONS), default='fixed',
                        help='fixed (default): flip north-up DEM/REF/land-cover; legacy: paper run')
    parser.add_argument('--phys-lambda', type=float, default=None,
                        help='enable terrain-gradient loss with this lambda on the given config')
    parser.add_argument('--beta-mode', choices=['auto', 'fixed', 'ckpt'], default=None)
    parser.add_argument('--fixed-beta', type=float, default=None)
    parser.add_argument('--beta-ckpt', default=None,
                        help='baseline checkpoint for beta (may contain {seed})')
    parser.add_argument('--tag', default='', help='suffix for the result folder name')
    parser.add_argument('--subset', type=int, default=None, help='SMOKE ONLY: max points per split')
    parser.add_argument('--epochs', type=int, default=None, help='SMOKE ONLY: override epochs')
    parser.add_argument('--patience', type=int, default=None)
    args = parser.parse_args()

    if not args.all and not args.config:
        parser.error('Specify --config CONFIG_ID or --all')
    args.out = assert_safe_out_dir(args.out or os.path.join(DEFAULT_OUT_ROOT, args.split))
    if not os.path.isfile(args.sample):
        parser.error(f'--sample not found: {args.sample}')
    if args.beta_mode == 'ckpt' and not args.beta_ckpt:
        parser.error('--beta-mode ckpt requires --beta-ckpt')
    if args.beta_mode == 'fixed' and args.fixed_beta is None:
        parser.error('--beta-mode fixed requires --fixed-beta')

    seeds = [int(s) for s in args.seeds.split(',')] if args.seeds else FIXED_SEEDS
    configs = TRAIN_CONFIG_ORDER if args.all else [c.strip() for c in args.config.split(',')]
    for c in configs:
        if c not in CONFIGS:
            raise ValueError(f'Unknown config: {c}')

    print('Device:', device, '| out:', args.out, '| sample:', args.sample)
    for config_id in configs:
        for seed in seeds:
            run_config_seed(config_id, seed, args, lr=args.lr)

    master = aggregate_master(args.out)
    print('\n=== results_master.csv ===')
    print(master.to_string(index=False))


if __name__ == '__main__':
    main()
