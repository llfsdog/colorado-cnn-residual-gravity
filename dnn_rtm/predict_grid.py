import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATA, RESULTS
WEIGHTS = Path(os.environ.get("CRG_DNN_WEIGHTS", DATA / "dnn_rtm"))
OUT = RESULTS / "dnn_rtm"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import pickle
from sklearn.preprocessing import StandardScaler

os.environ['TF_CPP_MIN_LOG_LEVEL']='2'

def load_prediction_data(file_path):
    """加载预测数据"""
    print(f"Loading prediction data from {file_path}...")
    df = pd.read_csv(file_path, sep='\s+', header=None)
    df.dropna(inplace=True)
    
    # 定义列名：经度、纬度、参考高程、实际高程、坡度
    feature_names = ['z1_lon', 'z1_lat', 'z1_ref', 'z1_h', 'z1_slope']
    df.columns = feature_names
    
    print(f"Prediction data shape: {df.shape}")
    print(f"Data range:")
    print(f"  Longitude: {df['z1_lon'].min():.6f} to {df['z1_lon'].max():.6f}")
    print(f"  Latitude: {df['z1_lat'].min():.6f} to {df['z1_lat'].max():.6f}")
    print(f"  Height: {df['z1_h'].min():.2f} to {df['z1_h'].max():.2f}")
    print(f"  Slope: {df['z1_slope'].min():.6f} to {df['z1_slope'].max():.6f}")
    
    return df

def preprocess_prediction_data(df, scaler):
    """预处理预测数据"""
    # 使用与训练时相同的特征
    x_pred = df[['z1_lon', 'z1_lat', 'z1_ref', 'z1_h', 'z1_slope']]
    
    # 使用训练时的标准化器进行标准化
    x_pred_scaled = scaler.transform(x_pred)
    
    print(f"Preprocessed prediction data shape: {x_pred_scaled.shape}")
    
    return x_pred_scaled, df

def predict_with_models(x_pred_scaled, model_dnn, model_dnn_pro):
    """使用两个模型进行预测"""
    print("Making predictions with DNN model...")
    y_pred_dnn = model_dnn.predict(x_pred_scaled, verbose=1)
    
    if model_dnn_pro is not None:
        print("Making predictions with DNN_pro model...")
        y_pred_dnn_pro = model_dnn_pro.predict(x_pred_scaled, verbose=1)
    else:
        print("DNN_pro model not available, using DNN predictions for both models...")
        y_pred_dnn_pro = y_pred_dnn.copy()
    
    return y_pred_dnn, y_pred_dnn_pro

def save_predictions(df, y_pred_dnn, y_pred_dnn_pro, output_dir=OUT):
    """保存预测结果"""
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建包含位置信息和预测结果的DataFrame
    results_df = df.copy()
    results_df['dg_pred_dnn'] = y_pred_dnn.flatten()
    results_df['dg_pred_dnn_pro'] = y_pred_dnn_pro.flatten()
    
    # 计算两个模型的差异
    results_df['dg_diff'] = results_df['dg_pred_dnn_pro'] - results_df['dg_pred_dnn']
    
    # 保存预测结果
    output_file = os.path.join(output_dir, 'PredRTM_Gravity_anomaly.csv')
    results_df.to_csv(output_file, index=False)
    print(f"Predictions saved to: {output_file}")
    
    # 保存纯预测值
    np.savetxt(os.path.join(output_dir, 'dg_predictions_dnn.txt'), y_pred_dnn)
    np.savetxt(os.path.join(output_dir, 'dg_predictions_dnn_pro.txt'), y_pred_dnn_pro)
    print("Pure prediction values saved as .txt files")
    
    return results_df

def plot_prediction_results(results_df, save_dir=OUT):
    """生成预测结果的可视化图表"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. DNN预测值的分布
    axes[0, 0].hist(results_df['dg_pred_dnn'], bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].set_title('DNN Model Predictions Distribution', fontdict={'family': 'Times New Roman', 'size': 14})
    axes[0, 0].set_xlabel('Gravity Anomaly [mGal]', fontdict={'family': 'Times New Roman', 'size': 12})
    axes[0, 0].set_ylabel('Frequency', fontdict={'family': 'Times New Roman', 'size': 12})
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. DNN_pro预测值的分布
    axes[0, 1].hist(results_df['dg_pred_dnn_pro'], bins=50, alpha=0.7, color='red', edgecolor='black')
    axes[0, 1].set_title('DNN_pro Model Predictions Distribution', fontdict={'family': 'Times New Roman', 'size': 14})
    axes[0, 1].set_xlabel('Gravity Anomaly [mGal]', fontdict={'family': 'Times New Roman', 'size': 12})
    axes[0, 1].set_ylabel('Frequency', fontdict={'family': 'Times New Roman', 'size': 12})
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 两个模型预测值的对比
    axes[1, 0].scatter(results_df['dg_pred_dnn'], results_df['dg_pred_dnn_pro'], 
                       alpha=0.5, s=1, color='green')
    axes[1, 0].plot([results_df['dg_pred_dnn'].min(), results_df['dg_pred_dnn'].max()], 
                    [results_df['dg_pred_dnn'].min(), results_df['dg_pred_dnn'].max()], 
                    'r--', linewidth=2)
    axes[1, 0].set_xlabel('DNN Predictions [mGal]', fontdict={'family': 'Times New Roman', 'size': 12})
    axes[1, 0].set_ylabel('DNN_pro Predictions [mGal]', fontdict={'family': 'Times New Roman', 'size': 12})
    axes[1, 0].set_title('DNN vs DNN_pro Predictions', fontdict={'family': 'Times New Roman', 'size': 14})
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 预测差异的分布
    axes[1, 1].hist(results_df['dg_diff'], bins=50, alpha=0.7, color='orange', edgecolor='black')
    axes[1, 1].set_title('Prediction Differences (DNN_pro - DNN)', fontdict={'family': 'Times New Roman', 'size': 14})
    axes[1, 1].set_xlabel('Difference [mGal]', fontdict={'family': 'Times New Roman', 'size': 12})
    axes[1, 1].set_ylabel('Frequency', fontdict={'family': 'Times New Roman', 'size': 12})
    axes[1, 1].grid(True, alpha=0.3)
    
    # 设置所有标签的字体
    for ax in axes.flat:
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontname('Times New Roman')
    
    plt.tight_layout()
    
    # 保存图表
    plot_file = os.path.join(save_dir, 'gravity_anomaly_prediction_analysis.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Prediction analysis plot saved to: {plot_file}")
    plt.show()

def print_prediction_statistics(results_df):
    """打印预测结果的统计信息"""
    print("\n" + "="*60)
    print("Prediction Results Statistics")
    print("="*60)
    
    print(f"DNN Model Predictions:")
    print(f"  Mean: {results_df['dg_pred_dnn'].mean():.6f} mGal")
    print(f"  Std:  {results_df['dg_pred_dnn'].std():.6f} mGal")
    print(f"  Min:  {results_df['dg_pred_dnn'].min():.6f} mGal")
    print(f"  Max:  {results_df['dg_pred_dnn'].max():.6f} mGal")
    
    print(f"\nDNN_pro Model Predictions:")
    print(f"  Mean: {results_df['dg_pred_dnn_pro'].mean():.6f} mGal")
    print(f"  Std:  {results_df['dg_pred_dnn_pro'].std():.6f} mGal")
    print(f"  Min:  {results_df['dg_pred_dnn_pro'].min():.6f} mGal")
    print(f"  Max:  {results_df['dg_pred_dnn_pro'].max():.6f} mGal")
    
    print(f"\nPrediction Differences (DNN_pro - DNN):")
    print(f"  Mean: {results_df['dg_diff'].mean():.6f} mGal")
    print(f"  Std:  {results_df['dg_diff'].std():.6f} mGal")
    print(f"  Min:  {results_df['dg_diff'].min():.6f} mGal")
    print(f"  Max:  {results_df['dg_diff'].max():.6f} mGal")
    
    # 计算相关系数
    correlation = results_df['dg_pred_dnn'].corr(results_df['dg_pred_dnn_pro'])
    print(f"\nCorrelation between DNN and DNN_pro predictions: {correlation:.6f}")

def custom_loss(y_true, y_pred, h):
    """自定义损失函数，用于加载DNN_pro模型"""
    h = tf.cast(h, dtype=tf.float32)
    y_true = tf.cast(y_true, dtype=tf.float32)
    y_pred = tf.cast(y_pred, dtype=tf.float32)
    loss = tf.reduce_mean(tf.square(y_pred - y_true))
    # 注意：这里我们简化了损失函数，因为k参数在预测时不需要
    return loss

def main():
    """主预测函数"""
    print("="*60)
    print("Colorado RTM-DNN Gravity Anomaly Prediction")
    print("="*60)
    
    # 检查模型文件是否存在
    model_files = ['colorado_model_dnn.keras', 'colorado_model_dnn_pro.keras', 'colorado_scaler.pkl']
    for model_file in model_files:
        if not (WEIGHTS / model_file).exists():
            print(f"Error: Model file {model_file} not found!")
            print("Please run the training script first to generate the models.")
            raise FileNotFoundError(WEIGHTS / model_file)
    
    # 加载训练好的模型和预处理器
    print("\nLoading trained models...")
    model_dnn = tf.keras.models.load_model(WEIGHTS / 'colorado_model_dnn.keras', compile=False)
    
    # 对于DNN_pro模型，我们需要提供自定义对象
    try:
        model_dnn_pro = tf.keras.models.load_model(WEIGHTS / 'colorado_model_dnn_pro.keras', 
                                                 custom_objects={'custom_loss': custom_loss})
    except Exception as e:
        print(f"Warning: Could not load DNN_pro model with custom loss: {e}")
        print("Trying to load without custom objects...")
        try:
            model_dnn_pro = tf.keras.models.load_model(WEIGHTS / 'colorado_model_dnn_pro.keras', 
                                                     compile=False)
        except Exception as e2:
            print(f"Error: Could not load DNN_pro model: {e2}")
            raise RuntimeError('Publication inference requires DNN_pro; no fallback model is permitted') from e2
    
    with open(WEIGHTS / 'colorado_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    print("Models and scaler loaded successfully!")
    
    # 加载预测数据
    df = load_prediction_data(str(DATA / 'dnn_rtm/PredRTM_Data_Ground.txt'))
    
    # 预处理预测数据
    x_pred_scaled, df_original = preprocess_prediction_data(df, scaler)
    
    # 进行预测
    y_pred_dnn, y_pred_dnn_pro = predict_with_models(x_pred_scaled, model_dnn, model_dnn_pro)
    
    # 保存预测结果
    results_df = save_predictions(df_original, y_pred_dnn, y_pred_dnn_pro)
    
    # 打印统计信息
    print_prediction_statistics(results_df)
    
    # 生成可视化图表
    print("\nGenerating prediction analysis plots...")
    plot_prediction_results(results_df)
    
    print("\n" + "="*60)
    print("Prediction Complete!")
    print("="*60)

if __name__ == "__main__":
    main()
