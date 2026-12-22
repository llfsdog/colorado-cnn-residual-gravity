import numpy as np
import torch

def calculate_bin_stats(y_train, bins):
    """计算每个区间的样本数量和方差"""
    samples_per_bin = []
    variances = []
    for i in range(len(bins) - 1):
        mask = (y_train >= bins[i]) & (y_train < bins[i + 1])
        bin_data = y_train[mask]

        samples_per_bin.append(len(bin_data))
        print(len(bin_data))
        print(samples_per_bin)
        variances.append(np.var(bin_data) if len(bin_data) > 0 else np.inf)
    
    return np.array(samples_per_bin, dtype=np.float32), np.array(variances, dtype=np.float32)


def calculate_weights(y_train, rtm_values, bins, weight_scheme):
    """计算不同方案的权重"""
    if torch.is_tensor(y_train):
        y_train = y_train.numpy()

    samples_per_bin, variances = calculate_bin_stats(y_train, bins)

    weight_functions = {
        'variance_based': lambda: 1 / (variances + 1e-6),
        'no_weight': lambda: np.ones(len(y_train)-1),
        'grouped_weight': lambda: _calculate_grouped_weights(y_train, rtm_values, bins, samples_per_bin, variances),
        'sample_based': lambda: 1 / np.sqrt(samples_per_bin + 1e-6),
        'rtm_based': lambda: 1 / (np.abs(rtm_values) + 1e-6)
    }

    if weight_scheme not in weight_functions:
        raise ValueError(f"Unknown weight scheme: {weight_scheme}")

    weights = weight_functions[weight_scheme]()
    weights = weights / np.sum(weights) * len(weights)  # 归一化

    stats = {
        'samples_per_bin': samples_per_bin,
        'variances': variances,
        'weights': weights,
        'weight_mean': np.mean(weights),
        'weight_std': np.std(weights)
    }
    return weights, stats


def _calculate_grouped_weights(y_train, rtm_values, bins, samples_per_bin, variances):
    """计算grouped_weight方案的权重"""
    weights = np.zeros(len(y_train))
    for i in range(len(bins) - 1):
        mask = (y_train >= bins[i]) & (y_train < bins[i + 1])
        if len(y_train[mask]) > 0:
            if i == 1:
                weights[mask] = 1.0 / (variances[i] + 1e-6)
            else:
                weights[mask] = 1 / (np.abs(rtm_values[mask]) + 1e-6)
    return weights