import os
import math
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

def create_comparison_report(results, path):
    """
    生成实验对比报告
    
    Parameters:
    results: 包含所有实验结果的字典
    path: 保存结果的路径
    """
    report_path = os.path.join(path, 'comparison_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("Experiment Comparison Report\n")
        f.write("==========================\n\n")
        
        for exp_name, result in results.items():
            f.write(f"\n{exp_name}:\n")
            f.write("-" * (len(exp_name) + 1) + "\n")
            f.write(f"MSE: {result['metrics']['mse']:.6f}\n")
            f.write(f"RMSE: {result['metrics']['rmse']:.6f}\n")
            f.write(f"R²: {result['metrics']['r2']:.6f}\n")
            f.write("\n")

def calculate_rms(data):
    """计算RMS值"""
    sum_of_squares = sum(x**2 for x in data)
    mean_of_squares = sum_of_squares / len(data)
    rms = math.sqrt(mean_of_squares)
    return rms

def evaluate_by_range(y_true, y_pred, bins):
    """按照不同值域范围评估模型性能"""
    metrics = []
    for i in range(len(bins)-1):
        mask = (y_true >= bins[i]) & (y_true < bins[i+1])
        if np.sum(mask) > 0:  # 确保该区间有数据
            range_metrics = {
                'range': f'{bins[i]:.2f}-{bins[i+1]:.2f}',
                'count': np.sum(mask),
                'mse': mean_squared_error(y_true[mask], y_pred[mask]),
                'rmse': np.sqrt(mean_squared_error(y_true[mask], y_pred[mask])),
                'r2': r2_score(y_true[mask], y_pred[mask])
            }
            metrics.append(range_metrics)
    return metrics