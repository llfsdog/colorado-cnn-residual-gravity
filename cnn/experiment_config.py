"""IV-B ablation experiment constants and channel masks."""

import os

# Paths (JSTARS revision copy).  Inputs are read-only; every output goes under
# BLOCKED_ROOT (enforced by assert_safe_out_dir in run_experiment.py).
import sys
from pathlib import Path
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = str(Path(CODE_DIR).parent)
sys.path.insert(0, REPO_DIR)
from common.paths import DATA, RESULTS
COMMON_DIR = os.path.join(REPO_DIR, 'common')
DATA_DIR = str(DATA)
BLOCKED_ROOT = str(RESULTS)
DEFAULT_SAMPLE = os.path.join(DATA_DIR, 'sample.csv')
DEFAULT_OUT_ROOT = str(RESULTS / 'cnn')
PROTECTED_DIRS = [str(DATA)]
EXPERIMENTS_ROOT = DEFAULT_OUT_ROOT

# Fixed random seeds (paper-reproducible)
FIXED_SEEDS = [42, 123, 456, 789, 2024]

# Channel order (fixed 6-channel input)
CHANNEL_NAMES = ['ref', 'dem', 'landcover', 'crsthk', 'sediment', 'moho']
N_CHANNELS = 6
ALL_CHANNEL_INDICES = frozenset(range(N_CHANNELS))

# One-hot GlobeLand30 encoding (all 8 classes present in the study domain; 70 and 100 are 0%)
LANDCOVER_ONEHOT_CODES = (10, 20, 30, 40, 50, 60, 80, 90)
ONEHOT_CHANNEL_NAMES = [
    'ref', 'dem',
    'lc_10', 'lc_20', 'lc_30', 'lc_40', 'lc_50', 'lc_60', 'lc_80', 'lc_90',
    'crsthk', 'sediment', 'moho',
]
N_ONEHOT_CHANNELS = len(ONEHOT_CHANNEL_NAMES)
ONEHOT_LC_INDICES = frozenset(range(2, 2 + len(LANDCOVER_ONEHOT_CODES)))
ONEHOT_ALL_INDICES = frozenset(range(N_ONEHOT_CHANNELS))

# Training hyperparameters (locked across configs)
RES = 30
# 72 px x 30" = 0.6 deg. The paper run (_archive_rerun_20260529_165518) used 72:
# its checkpoints have fc1 in_features = 64*9*9+3 = 5187 (= paper text). The Project7
# experiment_config.py was later edited to 60 (the 2026-05-29 rerun, B_dem 2.149).
SLICE_WIDE = 72
NUM_EPOCHS = 30
BATCH_SIZE = 128
PATIENCE = 3
DEFAULT_LR = 1e-4
A_POS_ONLY_LR = 1e-5
WEIGHT_DECAY = 1e-4
IN_CHANNELS = 6
WEIGHT_SCHEME = 'no_weight'
SCHEME_NAME = 'Uniform_Weights'
CLASSES = 3
LON_LAT_ORIGIN = (-112, 33)
PHYSICS_DEFAULT_LAMBDA = 0.1
PHYSICS_BETA_MODE = 'auto'
PHYSICS_FIXED_BETA_SEED42 = 0.02135485  # from diagnose_phys_scale.py on 2026-05-20 (older sample.csv, n_triplets=40787)
# lambda grid for the revision scan (Reviewer 1 c7 / Reviewer 2 c2): originals + 1..30 decade
PHYSICS_LAMBDA_GRID = [0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0, 10000.0]

# Divergence criteria
VAL_LOSS_DIVERGE_THRESHOLD = 50.0
# Slightly below zero to ignore numerical noise near R2=0 (pos-only baseline)
R2_DIVERGE_THRESHOLD = -0.01
IQR_RMSE_MULTIPLIER = 2.5
MIN_VALID_SEEDS = 3

# Permutation importance
N_PERM = 20
PERM_GROUPS = {
    'landcover': frozenset({2}),
    'deep': frozenset({3, 4, 5}),
}

# Experiment configurations: active channel indices after mask
CONFIGS = {
    'A_pos_only': {
        'paper_name': 'Position-only baseline',
        'active_channels': frozenset(),
        'default_lr': A_POS_ONLY_LR,
    },
    'B_dem': {
        'paper_name': 'DEM only',
        'active_channels': frozenset({1}),
    },
    'C_dem_ref': {
        'paper_name': 'DEM + REF',
        'active_channels': frozenset({0, 1}),
    },
    'D_dem_ref_lc': {
        'paper_name': 'DEM + REF + land cover',
        'active_channels': frozenset({0, 1, 2}),
    },
    'E_all': {
        'paper_name': 'All features',
        'active_channels': ALL_CHANNEL_INDICES,
    },
    'D_dem_ref_lc_onehot': {
        'paper_name': 'DEM + REF + land cover (one-hot)',
        'active_channels': frozenset(range(2 + len(LANDCOVER_ONEHOT_CODES))),
        'landcover_mode': 'mode_onehot',
        'channel_names': ONEHOT_CHANNEL_NAMES[:10],
        'skip_norm_channels': ONEHOT_LC_INDICES,
    },
    'E_all_onehot': {
        'paper_name': 'All features (land cover one-hot)',
        'active_channels': ONEHOT_ALL_INDICES,
        'landcover_mode': 'mode_onehot',
        'channel_names': ONEHOT_CHANNEL_NAMES,
        'skip_norm_channels': ONEHOT_LC_INDICES,
    },
    'F_drop_ref': {
        'paper_name': 'All - REF',
        'active_channels': ALL_CHANNEL_INDICES - {0},
    },
    'F_drop_dem': {
        'paper_name': 'All - DEM',
        'active_channels': ALL_CHANNEL_INDICES - {1},
    },
    'F_drop_landcover': {
        'paper_name': 'All - land cover',
        'active_channels': ALL_CHANNEL_INDICES - {2},
    },
    'F_drop_crsthk': {
        'paper_name': 'All - crust thickness',
        'active_channels': ALL_CHANNEL_INDICES - {3},
    },
    'F_drop_sediment': {
        'paper_name': 'All - sediment',
        'active_channels': ALL_CHANNEL_INDICES - {4},
    },
    'F_drop_moho': {
        'paper_name': 'All - Moho',
        'active_channels': ALL_CHANNEL_INDICES - {5},
    },
    'G_phys_mse_l01': {
        'paper_name': 'All features + PhysGrad(MSE,lambda=0.1)',
        'active_channels': ALL_CHANNEL_INDICES,
        'use_physics': True,
        'lambda_phys': PHYSICS_DEFAULT_LAMBDA,
        'beta_mode': PHYSICS_BETA_MODE,
    },
    'G_phys_mse_l100': {
        'paper_name': 'All features + PhysGrad(MSE,lambda=100)',
        'active_channels': ALL_CHANNEL_INDICES,
        'use_physics': True,
        'lambda_phys': 100.0,
        'beta_mode': 'fixed',
        'fixed_beta': PHYSICS_FIXED_BETA_SEED42,
    },
    'G_phys_mse_l1000': {
        'paper_name': 'All features + PhysGrad(MSE,lambda=1000)',
        'active_channels': ALL_CHANNEL_INDICES,
        'use_physics': True,
        'lambda_phys': 1000.0,
        'beta_mode': 'fixed',
        'fixed_beta': PHYSICS_FIXED_BETA_SEED42,
    },
    'G_phys_mse_l10000': {
        'paper_name': 'All features + PhysGrad(MSE,lambda=10000)',
        'active_channels': ALL_CHANNEL_INDICES,
        'use_physics': True,
        'lambda_phys': 10000.0,
        'beta_mode': 'fixed',
        'fixed_beta': PHYSICS_FIXED_BETA_SEED42,
    },
}

ABLATION_LADDER = ['A_pos_only', 'B_dem', 'C_dem_ref', 'D_dem_ref_lc', 'E_all']
LEAVE_ONE_OUT = [k for k in CONFIGS if k.startswith('F_drop_')]
TRAIN_CONFIG_ORDER = ABLATION_LADDER + LEAVE_ONE_OUT
PHYS_CONFIG_ORDER = [
    'G_phys_mse_l01',
    'G_phys_mse_l100',
    'G_phys_mse_l1000',
    'G_phys_mse_l10000',
]

# Result CSVs are written per --out directory (see metrics_io.py); no module-level paths.
