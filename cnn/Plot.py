import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats
import os

def plot_regression(y_true, y_pred, save_path=None):
    # 计算相关统计量
    slope, intercept, r_value, p_value, std_err = stats.linregress(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # 创建图形
    plt.figure(figsize=(10, 8))
    
    # 绘制散点图
    plt.scatter(y_true, y_pred, alpha=0.5, color='blue', label='Data points')
    
    # 绘制理想的y=x线
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='y=x')
    
    # 绘制实际的回归线
    x_line = np.linspace(min_val, max_val, 100)
    y_line = slope * x_line + intercept
    plt.plot(x_line, y_line, 'g-', label=f'Regression line (slope={slope:.3f})')
    
    # 添加统计信息文本
    stats_text = f'R² = {r2:.3f}\nRMSE = {rmse:.3f}\nSlope = {slope:.3f}\nIntercept = {intercept:.3f}'
    plt.text(0.05, 0.95, stats_text,
             transform=plt.gca().transAxes,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 设置图形属性
    plt.xlabel('True Values')
    plt.ylabel('Predicted Values')
    plt.title('Regression Plot: Predicted vs True Values')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right')
    
    # 保持横纵轴比例相同
    plt.axis('equal')
    
    # 添加密度显示
    sns.kdeplot(x=y_true, y=y_pred, cmap='Blues', alpha=0.5)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片（如果指定了保存路径）
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()

def plot_residuals(y_true, y_pred, save_path=None):
    residuals = y_pred - y_true
    
    plt.figure(figsize=(12, 5))
    
    # 残差散点图
    plt.subplot(121)
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.grid(True, alpha=0.3)
    
    # 残差直方图
    plt.subplot(122)
    plt.hist(residuals, bins=50, density=True, alpha=0.7)
    plt.xlabel('Residuals')
    plt.ylabel('Density')
    plt.title('Residuals Distribution')
    
    # 添加正态分布曲线
    from scipy.stats import norm
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 100)
    p = norm.pdf(x, np.mean(residuals), np.std(residuals))
    plt.plot(x, p, 'k', linewidth=2)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()

def plot_error_distribution(y_true, y_pred, bins, save_path):
    """绘制不同值域范围的误差分布，并添加RMSE标签"""
    plt.figure(figsize=(12, 6))
    
    errors = []
    labels = []
    rmse_values = []
    
    for i in range(len(bins)-1):
        mask = (y_true >= bins[i]) & (y_true < bins[i+1])
        if np.sum(mask) > 0:
            range_errors = y_pred[mask] - y_true[mask]
            errors.append(range_errors)
            
            # 计算该区间的RMSE
            rmse = np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))
            rmse_values.append(rmse)
            
            # 创建包含RMSE的标签
            labels.append(f'{bins[i]:.2f}-{bins[i+1]:.2f}\nRMSE={rmse:.2f}')
    
    # 绘制箱线图
    plt.boxplot(errors, labels=labels)
    plt.title('Error Distribution by Value Range')
    plt.xlabel('Value Range')
    plt.ylabel('Prediction Error')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # 调整布局以确保标签不被截断
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 返回RMSE值以便进一步分析
    return rmse_values

def plot_error_distribution_comparison(results_dict, bins, save_path):
    """
    比较不同权重方案在各个区间的误差分布
    """
    plt.figure(figsize=(15, 8))
    
    # 为每个方案分配一个固定颜色
    colors = ['blue', 'green', 'red', 'purple', 'orange', 'brown']  # 每个方案一个颜色
    method_names = list(results_dict.keys())
    method_colors = {method: colors[i] for i, method in enumerate(method_names)}
    
    # 计算每个方案在每个区间的误差
    all_errors = []
    labels = []
    positions = []
    
    for i in range(len(bins)-1):
        for j, (method, results) in enumerate(results_dict.items()):
            y_true = results['metrics']['y_true']
            y_pred = results['metrics']['y_pred']
            
            mask = (y_true >= bins[i]) & (y_true < bins[i+1])
            if np.sum(mask) > 0:
                range_errors = y_pred[mask] - y_true[mask]
                all_errors.append(range_errors)
                
                # 计算RMSE
                rmse = np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))
                
                # 为每个方案在每个区间创建标签
                if j == 0:  # 只在第一个方案时添加区间范围
                    labels.append(f'{bins[i]:.2f}-{bins[i+1]:.2f}')
                
                # 计算箱线图的位置
                pos = i * (len(method_names) + 1) + j + 1
                positions.append(pos)
                
                # 添加RMSE标签
                plt.text(pos, plt.ylim()[1] if plt.ylim()[1] is not None else 10, 
                        f'RMSE={rmse:.2f}',
                        # f'{rmse:.2f}',
                        horizontalalignment='center',
                        verticalalignment='bottom',
                        color=method_colors[method])  # 使用方案对应的固定颜色
    
    # 绘制箱线图
    bp = plt.boxplot(all_errors, positions=positions, 
                    patch_artist=True,
                    medianprops=dict(color="black"),
                    flierprops=dict(marker='o', markerfacecolor='gray', markersize=4))
    
    # 为每个方案的箱线图设置固定颜色
    current_method_idx = 0
    for box in bp['boxes']:
        method = method_names[current_method_idx % len(method_names)]
        box.set(facecolor=method_colors[method])
        box.set(alpha=0.5)
        current_method_idx += 1
    
    # 设置x刻度和标签
    tick_positions = []
    for i in range(len(bins)-1):
        middle_pos = i * (len(method_names) + 1) + len(method_names)/2 + 1
        tick_positions.append(middle_pos)
    plt.xticks(tick_positions, labels, rotation=45)
    
    # 添加图例
    legend_elements = [plt.Rectangle((0,0),1,1, facecolor=method_colors[method], alpha=0.5) 
                      for method in method_names]
    plt.legend(legend_elements, method_names, loc='upper right')
    
    # 设置图形属性
    plt.title('Error Distribution Comparison by Value Range')
    plt.xlabel('Value Range')
    plt.ylabel('Prediction Error')
    plt.grid(True, alpha=0.3)
    
    # 调整布局
    plt.tight_layout()

    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_value_distributions(x_test, y_true, y_pred, path):
    """
    绘制真实值和预测值在经纬度平面上的分布图
    
    Parameters:
    x_test: 测试数据的经纬度信息 [lon, lat, ...]
    y_true: 真实值
    y_pred: 预测值
    path: 保存路径
    """
    
    # 创建一个包含两个子图的画布
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 左图：真实值分布
    scatter1 = ax1.scatter(x_test[:, 0], x_test[:, 1], c=y_true, 
                          cmap='viridis', alpha=0.8, s=3)
    ax1.set_xlabel('Longitude')
    ax1.set_ylabel('Latitude')
    ax1.set_title(f'True Values Distribution')
    plt.colorbar(scatter1, ax=ax1, label='mGal', shrink=0.5)
    ax1.grid(True, alpha=0.5)
    ax1.set_aspect('equal')
    
    # 右图：预测值分布
    scatter2 = ax2.scatter(x_test[:, 0], x_test[:, 1], c=y_pred, 
                          cmap='viridis', alpha=0.8, s=3)
    ax2.set_xlabel('Longitude')
    ax2.set_ylabel('Latitude')
    ax2.set_title(f'Predicted Values Distribution')
    plt.colorbar(scatter2, ax=ax2, label='mGal', shrink=0.5)
    ax2.grid(True, alpha=0.5)
    ax2.set_aspect('equal')
    
    # 使用相同的颜色范围
    vmin = min(min(y_true), min(y_pred))
    vmax = max(max(y_true), max(y_pred))
    scatter1.set_clim(vmin, vmax)
    scatter2.set_clim(vmin, vmax)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(os.path.join(path, 'spatial_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()

def create_comparison_plots(results, path):
    """
    生成实验对比图
    
    Parameters:
    results: 包含所有实验结果的字典
    path: 保存结果的路径
    """
    plt.figure(figsize=(12, 6))
    for exp_name, result in results.items():
        plt.plot(result['history']['train_loss'], label=f'{exp_name} - Train')
        plt.plot(result['history']['val_loss'], label=f'{exp_name} - Val')
    
    plt.title('Training History Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(path, 'training_comparison.png'))
    plt.close()

import matplotlib.pyplot as plt
import os

def plot_error_comparison(results, save_path):
    """
    Plots a line chart comparing RMSE for different slice_wide values.

    Args:
        results: A list of dictionaries containing experiment results with RMSE values.
        save_path: The path to save the plot.
    """
    # Extract data for plotting
    slice_wide_values = [result['slice_width'] for result in results]
    rmse_values = [result['RMSE'] for result in results]

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(slice_wide_values, rmse_values, marker='o', linestyle='-')
    plt.title('RMSE Comparison Across Slice Wide Values')
    plt.xlabel('Slice Wide')
    plt.ylabel('RMSE')
    plt.grid(True)
    plt.xticks(slice_wide_values)
    plt.tight_layout()

    # Save the plot
    plt.savefig(save_path)
    plt.close()

# Example usage
# plot_error_comparison(all_results, os.path.join(path, 'error_comparison.png'))