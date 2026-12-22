#!/usr/bin/env python
"""Preflight for the one-hot experiment; uses actual rasters and archived splits."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

from ChannelProcessor import ChannelProcessor
from CNN_tanh import CNNRegressor
from data_loading import load_raster_data, load_samples, split_data, apply_channel_mask
from experiment_config import BLOCKED_ROOT, CONFIGS, FIXED_SEEDS, LANDCOVER_ONEHOT_CODES
from run_experiment import channel_stats, apply_channel_stats, file_md5


def main():
    torch.set_num_threads(1)
    root = Path(BLOCKED_ROOT)
    old = root / 'cnn'
    sample = json.loads((old / 'block/D_dem_ref_lc/seed_42/Uniform_Weights/run_config.json').read_text())['sample']
    x, y, _, _, _ = load_samples(sample)
    report = {'sample_md5': file_md5(sample), 'split_checks': [], 'config_checks': []}
    for scheme, folder in [('block', 'block'), ('random', 'random')]:
        for seed in FIXED_SEEDS:
            split = split_data(x, y, seed, scheme=scheme)
            for config in ['B_dem', 'C_dem_ref', 'D_dem_ref_lc', 'E_all']:
                d = old / folder / config / f'seed_{seed}' / 'Uniform_Weights'
                rc = json.loads((d / 'run_config.json').read_text())
                assert rc['sample_md5'] == report['sample_md5']
                assert rc['orientation'] == 'fixed'
                # B/C were copied from the preceding run: land cover was masked
                # out and older metadata did not yet record the raster choice.
                if config in ['D_dem_ref_lc', 'E_all']:
                    assert rc['landcover'] == 'mode'
                assert rc['norm_stats'] == ('train' if scheme == 'block' else 'per_split')
                ix = np.load(d / 'split_indices.npz')
                for part in ['train', 'val', 'test']:
                    np.testing.assert_array_equal(split[f'idx_{part}'], ix[f'idx_{part}'])
            report['split_checks'].append({'split': scheme, 'seed': seed, 'all_four_baselines_match': True})

    grids, _ = load_raster_data('fixed', 'mode_onehot')
    # Reconstruct the ordinal raster, including all-zero background, to check
    # the actual class expansion and selected spatial windows independently.
    binary = np.stack([g[1] for g in grids[2:10]], axis=-1)
    assert np.all(binary.sum(axis=-1) <= 1)
    import tifffile
    from data_loading import LANDCOVER_TIFS
    ordinal = np.ascontiguousarray(np.flipud(tifffile.imread(LANDCOVER_TIFS['mode'])[::10, ::10]))
    reconstructed = np.sum(binary * np.asarray(LANDCOVER_ONEHOT_CODES), axis=-1)
    np.testing.assert_array_equal(reconstructed, ordinal)
    report['raster_codes'] = np.unique(ordinal).tolist()
    report['pixels_per_class'] = {str(c): int(np.sum(ordinal == c)) for c in LANDCOVER_ONEHOT_CODES}
    report['background_pixels'] = int(np.sum(ordinal == 0))
    points = x[np.linspace(0, len(x)-1, 24, dtype=int), :3]
    processor = ChannelProcessor(72)
    original_grids = grids[:2] + [(30, ordinal, -112, 33)] + grids[10:]
    original_windows = processor.process_multiple_channels(points, original_grids)
    orig_mean, orig_std = channel_stats(original_windows, 6)
    original_norm = apply_channel_stats(original_windows.copy(), orig_mean, orig_std)
    for config in ['D_dem_ref_lc_onehot', 'E_all_onehot']:
        cfg = CONFIGS[config]
        n = len(cfg['channel_names'])
        windows = processor.process_multiple_channels(points, grids[:n], preallocate=True)
        np.testing.assert_array_equal(windows, processor.process_multiple_channels(points, grids[:n]))
        skip = cfg['skip_norm_channels']
        m, s = channel_stats(windows, n, skip)
        normalized = apply_channel_stats(windows.copy(), m, s, skip)
        np.testing.assert_array_equal(normalized[..., 2:10], windows[..., 2:10])
        np.testing.assert_array_equal(normalized[..., :2], original_norm[..., :2])
        if n == 13:
            np.testing.assert_array_equal(normalized[..., 10:], original_norm[..., 3:])
        np.testing.assert_array_equal(m[2:10], 0)
        np.testing.assert_array_equal(s[2:10], 1)
        masked = apply_channel_mask(normalized.copy(), cfg['active_channels'])
        np.testing.assert_array_equal(masked, normalized)
        model = CNNRegressor(72, n).eval()
        with torch.no_grad():
            output = model(torch.tensor(normalized[:2], dtype=torch.float32).permute(0, 3, 1, 2), torch.zeros(2, 3))
        assert output.shape == (2, 1) and torch.isfinite(output).all()
        report['config_checks'].append({'config': config, 'in_channels': n,
                                       'binary_unchanged': True, 'continuous_array_identical': True,
                                       'forward_pass_finite': True})
    # Regression guard: masks must include channels beyond the old six-channel limit.
    masked = apply_channel_mask(np.ones((1, 2, 2, 13)), frozenset(range(10)))
    assert np.all(masked[..., 10:] == 0) and np.all(masked[..., :10] == 1)
    report['passed'] = True
    out = root / 'cnn_onehot/audit/preflight.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
