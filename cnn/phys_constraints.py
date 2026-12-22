"""Physics constraint helpers for gradient-based residual regularization.

JSTARS revision copy: identical maths to Project7/experiments_ivb/phys_constraints.py.
Only change: model outputs are reduced to the mean column (out[:, :1]) so the same
code works with the optional heteroscedastic head. See ../physics_loss_definition.md.
"""

import os

import numpy as np
import torch

EARTH_RADIUS_M = 6371000.0


def _estimate_step(values, decimals=6):
    vals = np.unique(np.round(values.astype(np.float64), decimals=decimals))
    diffs = np.diff(np.sort(vals))
    diffs = diffs[diffs > 1e-10]
    if len(diffs) == 0:
        raise ValueError('Cannot infer coordinate step from input points.')
    return float(np.median(diffs))


def _build_neighbor_triplets(points_xy, lon_step=None, lat_step=None, decimals=5):
    lons = points_xy[:, 0]
    lats = points_xy[:, 1]
    lon_step = lon_step if lon_step is not None else _estimate_step(lons, decimals=decimals)
    lat_step = lat_step if lat_step is not None else _estimate_step(lats, decimals=decimals)

    def _key(lon, lat):
        return (round(float(lon), decimals), round(float(lat), decimals))

    coord_to_idx = {}
    for idx, (lon, lat) in enumerate(points_xy):
        k = _key(lon, lat)
        if k not in coord_to_idx:
            coord_to_idx[k] = idx

    center_idx, east_idx, north_idx = [], [], []
    for idx, (lon, lat) in enumerate(points_xy):
        east_key = _key(lon + lon_step, lat)
        north_key = _key(lon, lat + lat_step)
        if east_key in coord_to_idx and north_key in coord_to_idx:
            center_idx.append(idx)
            east_idx.append(coord_to_idx[east_key])
            north_idx.append(coord_to_idx[north_key])

    if not center_idx:
        # Fallback for scattered observations:
        # choose nearest eastward/northward neighbors within a narrow orthogonal band.
        band_lat = 2.0 * lat_step
        band_lon = 2.0 * lon_step

        lat_bucket = np.round(points_xy[:, 1] / band_lat).astype(np.int64)
        lon_bucket = np.round(points_xy[:, 0] / band_lon).astype(np.int64)
        lat_groups = {}
        lon_groups = {}
        for i in range(len(points_xy)):
            lat_groups.setdefault(lat_bucket[i], []).append(i)
            lon_groups.setdefault(lon_bucket[i], []).append(i)

        center_idx, east_idx, north_idx = [], [], []
        for idx, (lon, lat) in enumerate(points_xy):
            e_candidates = []
            for b in (lat_bucket[idx] - 1, lat_bucket[idx], lat_bucket[idx] + 1):
                for j in lat_groups.get(b, []):
                    if j == idx:
                        continue
                    dx = points_xy[j, 0] - lon
                    dy = abs(points_xy[j, 1] - lat)
                    if dx > 0 and dy <= band_lat:
                        e_candidates.append((dx, j))

            n_candidates = []
            for b in (lon_bucket[idx] - 1, lon_bucket[idx], lon_bucket[idx] + 1):
                for j in lon_groups.get(b, []):
                    if j == idx:
                        continue
                    dy = points_xy[j, 1] - lat
                    dx = abs(points_xy[j, 0] - lon)
                    if dy > 0 and dx <= band_lon:
                        n_candidates.append((dy, j))

            if e_candidates and n_candidates:
                e_j = min(e_candidates, key=lambda x: x[0])[1]
                n_j = min(n_candidates, key=lambda x: x[0])[1]
                center_idx.append(idx)
                east_idx.append(e_j)
                north_idx.append(n_j)

    if not center_idx:
        raise ValueError('No valid (center, east, north) triplets found in points.')

    center = np.asarray(center_idx, dtype=np.int64)
    east = np.asarray(east_idx, dtype=np.int64)
    north = np.asarray(north_idx, dtype=np.int64)
    dlon = np.abs(points_xy[east, 0] - points_xy[center, 0]).astype(np.float32)
    dlat = np.abs(points_xy[north, 1] - points_xy[center, 1]).astype(np.float32)
    dlon = np.maximum(dlon, 1e-6)
    dlat = np.maximum(dlat, 1e-6)
    return {
        'center_idx': center,
        'east_idx': east,
        'north_idx': north,
        'delta_lon': dlon,
        'delta_lat': dlat,
    }


def _sample_dem(points_xy, dem_config):
    res, dem, lon_start, lat_start = dem_config
    lon_idx = np.floor((points_xy[:, 0] - lon_start) * 3600.0 / res).astype(np.int64)
    lat_idx = np.floor((points_xy[:, 1] - lat_start) * 3600.0 / res).astype(np.int64)

    if (
        np.any(lon_idx < 0) or np.any(lon_idx >= dem.shape[1]) or
        np.any(lat_idx < 0) or np.any(lat_idx >= dem.shape[0])
    ):
        raise ValueError('Some points are outside DEM bounds while preparing physical cache.')

    return dem[lat_idx, lon_idx].astype(np.float32)


def _deg_to_meter_steps(points_xy, center_idx, east_idx, north_idx):
    center_lat = np.deg2rad(points_xy[center_idx, 1])
    delta_lon_deg = np.abs(points_xy[east_idx, 0] - points_xy[center_idx, 0])
    delta_lat_deg = np.abs(points_xy[north_idx, 1] - points_xy[center_idx, 1])

    delta_x_m = np.deg2rad(delta_lon_deg) * EARTH_RADIUS_M * np.cos(center_lat)
    delta_y_m = np.deg2rad(delta_lat_deg) * EARTH_RADIUS_M
    delta_x_m = np.maximum(delta_x_m.astype(np.float32), 1e-3)
    delta_y_m = np.maximum(delta_y_m.astype(np.float32), 1e-3)
    return delta_x_m, delta_y_m


def prepare_phys_cache(points_xyz, dem_config, cache_path=None, force=False, allow_empty=False):
    """Build and optionally persist triplets and DEM gradients."""
    if cache_path and os.path.isfile(cache_path) and not force:
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    points_xy = np.asarray(points_xyz[:, :2], dtype=np.float64)
    res = dem_config[0]
    grid_step_deg = float(res) / 3600.0
    try:
        triplets = _build_neighbor_triplets(
            points_xy,
            lon_step=grid_step_deg,
            lat_step=grid_step_deg,
        )
    except ValueError:
        if not allow_empty:
            raise
        empty = {
            'center_idx': np.asarray([], dtype=np.int64),
            'east_idx': np.asarray([], dtype=np.int64),
            'north_idx': np.asarray([], dtype=np.int64),
            'delta_x_m': np.asarray([], dtype=np.float32),
            'delta_y_m': np.asarray([], dtype=np.float32),
            'dem_grad': np.asarray([], dtype=np.float32).reshape(0, 2),
        }
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.savez_compressed(cache_path, **empty)
        return empty
    dem_values = _sample_dem(points_xy, dem_config)

    center = triplets['center_idx']
    east = triplets['east_idx']
    north = triplets['north_idx']
    delta_x_m, delta_y_m = _deg_to_meter_steps(points_xy, center, east, north)
    grad_x = (dem_values[east] - dem_values[center]) / delta_x_m
    grad_y = (dem_values[north] - dem_values[center]) / delta_y_m
    dem_grad = np.stack([grad_x, grad_y], axis=1).astype(np.float32)

    cache = {
        'center_idx': center,
        'east_idx': east,
        'north_idx': north,
        'delta_x_m': delta_x_m,
        'delta_y_m': delta_y_m,
        'dem_grad': dem_grad,
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(cache_path, **cache)
    return cache


class PhysBatchLoader:
    """Standalone loader for neighboring triplets used by L_phys."""

    def __init__(self, x_channel, x_coord_norm, phys_cache, batch_size, shuffle=True):
        self.x_channel = np.asarray(x_channel, dtype=np.float32)
        self.x_coord_norm = np.asarray(x_coord_norm, dtype=np.float32)
        self.cache = phys_cache
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.n = len(self.cache['center_idx'])
        self.order = np.arange(self.n)
        self.ptr = 0
        self.reset()

    def reset(self):
        if self.shuffle:
            np.random.shuffle(self.order)
        self.ptr = 0

    def _build_batch(self, order_idx, device):
        center_ids = self.cache['center_idx'][order_idx]
        east_ids = self.cache['east_idx'][order_idx]
        north_ids = self.cache['north_idx'][order_idx]

        center_inputs = torch.from_numpy(self.x_channel[center_ids]).permute(0, 3, 1, 2).to(device)
        east_inputs = torch.from_numpy(self.x_channel[east_ids]).permute(0, 3, 1, 2).to(device)
        north_inputs = torch.from_numpy(self.x_channel[north_ids]).permute(0, 3, 1, 2).to(device)

        center_coords = torch.from_numpy(self.x_coord_norm[center_ids]).to(device)
        east_coords = torch.from_numpy(self.x_coord_norm[east_ids]).to(device)
        north_coords = torch.from_numpy(self.x_coord_norm[north_ids]).to(device)

        return {
            'center_inputs': center_inputs,
            'east_inputs': east_inputs,
            'north_inputs': north_inputs,
            'center_coords': center_coords,
            'east_coords': east_coords,
            'north_coords': north_coords,
            'dem_grad': torch.from_numpy(self.cache['dem_grad'][order_idx]).to(device),
            'delta_x_m': torch.from_numpy(self.cache['delta_x_m'][order_idx]).to(device).view(-1, 1),
            'delta_y_m': torch.from_numpy(self.cache['delta_y_m'][order_idx]).to(device).view(-1, 1),
        }

    def next_batch(self, device):
        if self.n == 0:
            raise ValueError('Physical triplet loader is empty.')
        if self.ptr >= self.n:
            self.reset()
        end = min(self.ptr + self.batch_size, self.n)
        order_idx = self.order[self.ptr:end]
        self.ptr = end
        return self._build_batch(order_idx, device)

    def iter_eval_batches(self, device, eval_batch_size=512):
        if self.n == 0:
            return
        order = np.arange(self.n)
        for start in range(0, self.n, eval_batch_size):
            end = min(start + eval_batch_size, self.n)
            yield self._build_batch(order[start:end], device)


def mean_output(out):
    """Column 0 = predicted residual (mean) for both plain and heteroscedastic heads."""
    return out[:, :1]


def compute_phys_loss_for_batch(model, phys_batch, beta):
    pred_center = mean_output(model(phys_batch['center_inputs'], phys_batch['center_coords']))
    pred_east = mean_output(model(phys_batch['east_inputs'], phys_batch['east_coords']))
    pred_north = mean_output(model(phys_batch['north_inputs'], phys_batch['north_coords']))

    grad_x = (pred_east - pred_center) / phys_batch['delta_x_m']
    grad_y = (pred_north - pred_center) / phys_batch['delta_y_m']
    grad_pred = torch.cat([grad_x, grad_y], dim=1)
    target_grad = float(beta) * phys_batch['dem_grad']
    return torch.mean((grad_pred - target_grad) ** 2)


def evaluate_phys_loss(model, phys_loader, beta, device, eval_batch_size=512):
    if phys_loader is None:
        return 0.0
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in phys_loader.iter_eval_batches(device=device, eval_batch_size=eval_batch_size):
            loss = compute_phys_loss_for_batch(model, batch, beta=beta)
            n_batch = batch['dem_grad'].shape[0]
            total_loss += loss.item() * n_batch
            total_count += n_batch
    if total_count == 0:
        return 0.0
    return total_loss / total_count


def compute_beta_from_model(model, x_channel, x_coord_norm, phys_cache, device, infer_batch_size=512):
    n_samples = len(x_channel)
    preds = np.zeros(n_samples, dtype=np.float32)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        for i in range(0, n_samples, infer_batch_size):
            j = min(i + infer_batch_size, n_samples)
            x_batch = torch.tensor(x_channel[i:j], dtype=torch.float32).permute(0, 3, 1, 2).to(device)
            c_batch = torch.tensor(x_coord_norm[i:j], dtype=torch.float32).to(device)
            preds[i:j] = mean_output(model(x_batch, c_batch)).cpu().numpy().reshape(-1)
    if was_training:
        model.train()

    c_idx = phys_cache['center_idx']
    e_idx = phys_cache['east_idx']
    n_idx = phys_cache['north_idx']
    dlon = phys_cache['delta_x_m']
    dlat = phys_cache['delta_y_m']

    grad_x = (preds[e_idx] - preds[c_idx]) / dlon
    grad_y = (preds[n_idx] - preds[c_idx]) / dlat
    grad_res = np.stack([grad_x, grad_y], axis=1)
    grad_dem = phys_cache['dem_grad']

    sigma_res = float(np.std(grad_res))
    sigma_dem = float(np.std(grad_dem))
    if sigma_dem < 1e-12:
        raise ValueError('sigma_dem is too close to zero; cannot compute beta.')
    beta = sigma_res / sigma_dem
    return {
        'beta': float(beta),
        'sigma_res': sigma_res,
        'sigma_dem': sigma_dem,
        'n_triplets': int(len(c_idx)),
    }
