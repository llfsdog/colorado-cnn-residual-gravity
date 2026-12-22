"""Read/write per-seed and aggregated experiment metrics (JSTARS revision copy).

Changes: no module-level CSV paths. Each run writes <exp_folder>/metrics_row.csv;
collect_rows(out_root) globs them, so concurrent SLURM array tasks never race on a
shared CSV. aggregate_master() also reports all-seed mean/std (no exclusion) next to
the paper's divergence-filtered statistics.
"""

import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd

from experiment_config import (
    IQR_RMSE_MULTIPLIER,
    MIN_VALID_SEEDS,
    R2_DIVERGE_THRESHOLD,
    VAL_LOSS_DIVERGE_THRESHOLD,
)

PER_SEED_COLUMNS = [
    'config_id',
    'paper_name',
    'seed',
    'lr',
    'rmse',
    'r2',
    'mse',
    'best_epoch',
    'max_val_loss',
    'diverged',
    'diverge_reason',
    'exp_folder',
    'timestamp',
    'split',
    'hetero',
    'lambda_phys',
    'beta',
]

MASTER_COLUMNS = [
    'config_name',
    'paper_name',
    'n_valid_seeds',
    'rmse_mean',
    'rmse_std',
    'r2_mean',
    'r2_std',
    'excluded_seeds',
    'notes',
    'n_seeds_all',
    'rmse_mean_all',
    'rmse_std_all',
    'r2_mean_all',
]


def check_divergence(rmse, r2, max_val_loss, peer_rmses=None):
    """
    Return (diverged: bool, reason: str).
    peer_rmses: RMSE values of other valid seeds in same config (for IQR rule).
    """
    reasons = []
    if max_val_loss > VAL_LOSS_DIVERGE_THRESHOLD:
        reasons.append(f'max_val_loss>{VAL_LOSS_DIVERGE_THRESHOLD}')
    if r2 < R2_DIVERGE_THRESHOLD:
        reasons.append(f'r2<{R2_DIVERGE_THRESHOLD}')
    if peer_rmses is not None and len(peer_rmses) >= 2:
        q1, q3 = np.percentile(peer_rmses, [25, 75])
        iqr = q3 - q1
        threshold = np.median(peer_rmses) + IQR_RMSE_MULTIPLIER * iqr
        if rmse > threshold:
            reasons.append(f'rmse>{threshold:.4f}(IQR)')
    if reasons:
        return True, ';'.join(reasons)
    return False, ''


def _atomic_to_csv(df, path):
    tmp = f'{path}.tmp{os.getpid()}'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def write_run_row(row, exp_folder):
    """One CSV row per (config, seed) run, stored next to the run outputs."""
    os.makedirs(exp_folder, exist_ok=True)
    _atomic_to_csv(pd.DataFrame([row]), os.path.join(exp_folder, 'metrics_row.csv'))


def collect_rows(out_root, csv_path):
    """Rebuild results_per_seed.csv from every metrics_row.csv under out_root."""
    files = sorted(glob.glob(os.path.join(out_root, '**', 'metrics_row.csv'), recursive=True))
    if not files:
        return pd.DataFrame(columns=PER_SEED_COLUMNS)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    _atomic_to_csv(df, csv_path)
    return df


def load_per_seed(csv_path):
    if not os.path.isfile(csv_path):
        return pd.DataFrame(columns=PER_SEED_COLUMNS)
    return pd.read_csv(csv_path)


def recompute_divergence_flags(csv_path):
    """Re-apply IQR rule per config after all seeds recorded."""
    df = load_per_seed(csv_path)
    if df.empty:
        return df

    for config_id in df['config_id'].unique():
        cfg = df[df['config_id'] == config_id].copy()
        # Pass 1: val_loss and r2 only
        for idx in cfg.index:
            row = df.loc[idx]
            div, reason = check_divergence(
                row['rmse'], row['r2'], row['max_val_loss'], peer_rmses=None
            )
            df.at[idx, 'diverged'] = div
            df.at[idx, 'diverge_reason'] = reason

        # Pass 2: IQR among non-diverged-by-simple-rules (skip near-zero-R2 baselines)
        valid = df[(df['config_id'] == config_id) & (~df['diverged'])]
        if len(valid) < 2:
            continue
        if config_id == 'A_pos_only' or valid['r2'].max() < 0.05:
            continue
        peer_rmses = valid['rmse'].tolist()
        for idx in cfg.index:
            if df.at[idx, 'diverged']:
                continue
            rmse = df.at[idx, 'rmse']
            peers = [r for r in peer_rmses if r != rmse or peer_rmses.count(rmse) > 1]
            if len(peers) < 2:
                peers = peer_rmses
            div, reason = check_divergence(
                rmse, df.at[idx, 'r2'], df.at[idx, 'max_val_loss'], peer_rmses=peers
            )
            if div:
                df.at[idx, 'diverged'] = True
                prev = df.at[idx, 'diverge_reason']
                df.at[idx, 'diverge_reason'] = f'{prev};{reason}' if prev else reason

    _atomic_to_csv(df, csv_path)
    return df


def dedupe_per_seed(df):
    """One row per (config_id, seed): prefer valid run, then default lr, then latest."""
    if df.empty:
        return df
    pieces = []
    for (config_id, seed), grp in df.groupby(['config_id', 'seed']):
        valid = grp[~grp['diverged'].astype(bool)]
        if len(valid) > 0:
            # prefer default learning rate among valid runs
            if 'lr' in valid.columns:
                valid = valid.sort_values('lr', ascending=False)
            pieces.append(valid.iloc[0])
        else:
            grp = grp.sort_values('timestamp') if 'timestamp' in grp.columns else grp
            pieces.append(grp.iloc[-1])
    return pd.DataFrame(pieces).reset_index(drop=True)


def aggregate_master(out_root):
    """Collect rows under out_root -> results_per_seed.csv + results_master.csv there."""
    csv_path = os.path.join(out_root, 'results_per_seed.csv')
    out_path = os.path.join(out_root, 'results_master.csv')
    if collect_rows(out_root, csv_path).empty:
        return pd.DataFrame(columns=MASTER_COLUMNS)
    df = recompute_divergence_flags(csv_path)
    df = dedupe_per_seed(df)
    if df.empty:
        return pd.DataFrame(columns=MASTER_COLUMNS)

    rows = []
    for config_id in sorted(df['config_id'].unique()):
        cfg = df[df['config_id'] == config_id]
        paper_name = cfg['paper_name'].iloc[0]
        valid = cfg[~cfg['diverged'].astype(bool)]
        excluded = cfg[cfg['diverged'].astype(bool)]['seed'].tolist()

        notes = ''
        if len(valid) < MIN_VALID_SEEDS:
            notes = 'insufficient_seeds'
            row = {
                'config_name': config_id,
                'paper_name': paper_name,
                'n_valid_seeds': len(valid),
                'rmse_mean': np.nan,
                'rmse_std': np.nan,
                'r2_mean': np.nan,
                'r2_std': np.nan,
                'excluded_seeds': ','.join(str(int(s)) for s in excluded),
                'notes': notes,
            }
        else:
            row = {
                'config_name': config_id,
                'paper_name': paper_name,
                'n_valid_seeds': len(valid),
                'rmse_mean': valid['rmse'].mean(),
                'rmse_std': valid['rmse'].std(ddof=1) if len(valid) > 1 else 0.0,
                'r2_mean': valid['r2'].mean(),
                'r2_std': valid['r2'].std(ddof=1) if len(valid) > 1 else 0.0,
                'excluded_seeds': ','.join(str(int(s)) for s in excluded) if excluded else '',
                'notes': notes,
            }
        row['n_seeds_all'] = len(cfg)
        row['rmse_mean_all'] = cfg['rmse'].mean()
        row['rmse_std_all'] = cfg['rmse'].std(ddof=1) if len(cfg) > 1 else 0.0
        row['r2_mean_all'] = cfg['r2'].mean()
        rows.append(row)

    master = pd.DataFrame(rows)
    _atomic_to_csv(master, out_path)
    return master
