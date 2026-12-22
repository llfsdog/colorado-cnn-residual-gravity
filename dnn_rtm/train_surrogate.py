import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATA, RESULTS
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import make_interp_spline
import pickle

os.environ['TF_CPP_MIN_LOG_LEVEL']='2'

########################################################################## define model

class CustomModel:
    def __init__(self, learning_rate, batch_size, epochs):
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.h = None  # 初始化 h 变量
        self.k = self.init_k()

    def init_k(self):
        mean_value   = -1e-4
        stddev_value = 1e-5
        self.k = tf.Variable(tf.random.normal(shape=(self.batch_size, ), mean=mean_value, stddev=stddev_value), trainable=True, name='k')
        return self.k
        
    def set_k(self, k_path):
        k = np.loadtxt(k_path)
        k = k[-1]
        self.k  = tf.Variable(k, shape=(self.batch_size,), trainable=True, dtype=tf.float32, name='k')
        return self.k
    
    def custom_loss(self, y_true, y_pred, h):
        h = tf.cast(h, dtype=tf.float32)
        y_true = tf.cast(y_true, dtype=tf.float32)
        y_pred = tf.cast(y_pred, dtype=tf.float32)
        loss = tf.reduce_mean(tf.square(y_pred - y_true))
        a_mean = tf.reduce_mean(tf.square(y_pred / h - self.k))
        loss =  loss + a_mean
        return loss

    def create_model(self, loss_function, input_dim=5):
        input_1 = Input(shape=(input_dim,), name='input_1')
        hidden1 = Dense(256, activation='tanh')(input_1)
        hidden2 = Dense(256, activation='tanh')(hidden1)
        hidden3 = Dense(256, activation='tanh')(hidden2)
        hidden4 = Dense(256, activation='tanh')(hidden3)
        dropout = keras.layers.Dropout(rate=0.2)(hidden4)
        hidden5 = Dense(256, activation='tanh')(dropout)
        hidden6 = Dense(256, activation='tanh')(hidden5)
        out     = Dense(1, activation='linear')(hidden6)
        model   = Model(inputs=input_1, outputs=out)
        model.compile(optimizer=keras.optimizers.Adam(lr=self.learning_rate), loss=loss_function)
        return model
    
    def DNN(self, x_train, y_train, x_test):
        loss_function = 'mse'  # 使用MSE损失
        model = self.create_model(loss_function)
        start = time.time()
        history = model.fit(x_train, y_train, epochs=self.epochs, batch_size=self.batch_size, validation_split=0.1, verbose=1)
        end = time.time()
        y_pred = model.predict(x_test)
        train_time = end - start
        return model, history, y_pred, train_time

    def DNN_pro(self,  x_train, y_train, x_test, mean_h, std_h):
        model = self.create_model(self.custom_loss)
        optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        start = time.time()
        losses = []
        k_values = np.array(self.k)
        for epoch in range(self.epochs + 1):
            batches = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(self.batch_size)
            for x_batch, y_batch in batches:
                h = x_batch[:, 2]  # h is the 3rd column (index 2)
                h = (h*std_h + mean_h)
                h = tf.expand_dims(h, axis=-1) 
                with tf.GradientTape() as tape:
                    tape.watch([self.k] + model.trainable_variables)
                    y_pred = model(x_batch)
                    loss = self.custom_loss(y_batch, y_pred, h)
                grads = tape.gradient(loss, [self.k] + model.trainable_variables)
                optimizer.apply_gradients(zip(grads, [self.k] + model.trainable_variables))
            if epoch % 10 == 0:
                losses.append(loss.numpy())
                k_values = np.vstack((k_values, self.k.numpy()))
                print("Epoch {}, loss:{}, k:{}".format(epoch, loss.numpy(), self.k.numpy()))
        print("Final k:", self.k.numpy())
        end = time.time()
        y_pred = model.predict(x_test)
        train_time = end - start
        return model, losses, y_pred, train_time, k_values

    def plot_dnn_pro_loss(self, y_true, y_pred, loss=None, save_filename=None):        
        fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))
        axs[0].grid(c='gray', ls='--', lw=0.5)
        axs[0].scatter(y_true, y_pred, c='black', s=1)
        axs[0].plot(y_true, y_true, c='gold')
        axs[0].set_xlabel('Actual [mGal]', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
        axs[0].set_ylabel('Predicted [mGal]', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
        axs[0].set_title('Prediction vs. Actual', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
        
        # 动态设置坐标轴范围
        y_min = min(np.min(y_true.values), np.min(y_pred))
        y_max = max(np.max(y_true.values), np.max(y_pred))
        axs[0].set_xlim(y_min, y_max)
        axs[0].set_ylim(y_min, y_max)
        
        if loss is not None:
            x = np.arange(0, self.epochs+1, 10)
            y = loss
            f = make_interp_spline(x, y)
            y = f(x)
            axs[1].grid(c='gray', ls='--', lw=0.5)
            axs[1].plot(x, y, color='red')
            axs[1].set_xlabel('Epoch', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
            axs[1].set_ylabel('Loss', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
            axs[1].set_title('Training Loss', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
        
        for label in axs[0].get_xticklabels() + axs[0].get_yticklabels() + axs[1].get_xticklabels() + axs[1].get_yticklabels():
            label.set_fontname('Times New Roman')
        if save_filename is not None:
            plt.savefig(save_filename, dpi=300, bbox_inches='tight')
        plt.show()

######################################################################## accuracy

def calculate_metrics(y_test, y_pred):
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    return rmse, r2

######################################################################## plot

def plot_prediction_vs_actual(y_true, y_pred, history=None, save_filename=None):
    
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))
    
    # 绘制散点图
    axs[0].grid(c='gray', ls='--', lw=0.5)
    axs[0].scatter(y_true, y_pred, c='black', s=1)
    axs[0].plot(y_true, y_true, c='gold')
    axs[0].set_xlabel('Actual [mGal]', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
    axs[0].set_ylabel('Predicted [mGal]', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
    axs[0].set_title('Prediction vs. Actual', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
    
    # 动态设置坐标轴范围
    y_min = min(np.min(y_true.values), np.min(y_pred))
    y_max = max(np.max(y_true.values), np.max(y_pred))
    axs[0].set_xlim(y_min, y_max)
    axs[0].set_ylim(y_min, y_max)

    # 绘制损失曲线
    if history is not None:
        axs[1].plot(history.history['loss'], label='train_loss')
        axs[1].plot(history.history['val_loss'], label='val_loss')
        axs[1].set_xlabel('Epoch', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
        axs[1].set_ylabel('Loss', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
        axs[1].set_title('Training and Validation Loss', fontdict={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
        axs[1].legend(loc='best', prop={'family': 'Times New Roman', 'weight': 'normal', 'size': 14})
    
    for label in axs[0].get_xticklabels() + axs[0].get_yticklabels() + axs[1].get_xticklabels() + axs[1].get_yticklabels():
        label.set_fontname('Times New Roman')
    
    plt.tight_layout()
    
    if save_filename is not None:
        plt.savefig(save_filename, dpi=300, bbox_inches='tight')
    
    plt.show()

###########################################################################################################

def load_and_clean_data(file_path, sample_size=200000, remove_outliers=True, outlier_threshold=3):
    """加载并清理数据，随机采样指定数量的数据点，并去除异常值"""
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path, sep='\s+', header=None)
    df.dropna(inplace=True)
    
    # 定义列名：z1_lon, z1_lat, z1_ref, z1_h, z1_H, z1_deltah, z1_slope, dg
    feature_names = ['z1_lon', 'z1_lat', 'z1_ref', 'z1_h', 'z1_slope', 'dg']
    df.columns = feature_names
     
    print(f"Original data shape: {df.shape}")
    
    # # 基于dg去除异常值（三倍中误差准则）
    # if remove_outliers:
    #     dg_mean = df['dg'].mean()
    #     dg_std = df['dg'].std()
    #     dg_threshold = outlier_threshold * dg_std
        
    #     # 计算异常值边界
    #     lower_bound = dg_mean - dg_threshold
    #     upper_bound = dg_mean + dg_threshold
        
    #     print(f"DG statistics:")
    #     print(f"  Mean: {dg_mean:.4f}")
    #     print(f"  Std: {dg_std:.4f}")
    #     print(f"  Outlier threshold: ±{dg_threshold:.4f}")
    #     print(f"  Bounds: [{lower_bound:.4f}, {upper_bound:.4f}]")
        
    #     # 记录异常值数量
    #     outliers_mask = (df['dg'] < lower_bound) | (df['dg'] > upper_bound)
    #     n_outliers = outliers_mask.sum()
    #     print(f"  Number of outliers: {n_outliers} ({n_outliers/len(df)*100:.2f}%)")
        
    #     # 去除异常值
    #     df = df[~outliers_mask]
    #     print(f"Data shape after outlier removal: {df.shape}")
    
    # 随机采样指定数量的数据点
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        print(f"Sampled data shape: {df.shape}")
    else:
        print(f"Using all {len(df)} data points")
    
    return df

def preprocess_data(df, test_size=0.2, random_state=20):
    """预处理数据，使用7个特征作为输入（除了dg）"""
    # 输入特征：除了dg外的所有列
    x = df[['z1_lon', 'z1_lat', 'z1_ref', 'z1_h', 'z1_slope']]
    y = df[['dg']]
    
    # 划分训练集和测试集
    h = df[['z1_h']]
    mean_h = np.mean(h)
    std_h = np.std(h)
    
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=random_state)
    y_test_save = pd.concat([x_test.iloc[:, :3], y_test], axis=1)  # 保存前3列和dg用于分析
    
    # 数据标准化
    scaler = StandardScaler()
    scaler.fit(x_train)
    x_train = scaler.transform(x_train)
    x_test = scaler.transform(x_test)
    
    print(f"Training set shape: {x_train.shape}")
    print(f"Test set shape: {x_test.shape}")
    print(f"Mean h: {mean_h.iloc[0]:.4f}, Std h: {std_h.iloc[0]:.4f}")
    
    return x_train, x_test, y_train, y_test, y_test_save, mean_h, std_h, scaler

def main():
    """主训练函数"""
    print("="*60)
    print("Colorado RTM-DNN Training Experiment")
    print("="*60)
    
    # 加载数据
    out = RESULTS / 'dnn_rtm'
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    df = load_and_clean_data(str(DATA / 'dnn_rtm/Input_Data_Ground.txt'), sample_size=100000)
    
    # 预处理数据
    x_train, x_test, y_train, y_test, y_test_save, mean_h, std_h, scaler = preprocess_data(df, test_size=0.2)
    
    # 创建模型实例
    model = CustomModel(learning_rate=0.0001, batch_size=2048, epochs=1000)
    
    print("\n" + "="*40)
    print("Training DNN Model...")
    print("="*40)
    
    # 训练DNN模型
    model_dnn, history1, y_pred1, train_time1 = model.DNN(x_train, y_train, x_test)
    
    print("\n" + "="*40)
    print("Training DNN_pro Model...")
    print("="*40)
    
    # 训练DNN_pro模型
    model_dnn_pro, losses, y_pred2, train_time2, k_values = model.DNN_pro(x_train, y_train, x_test, mean_h, std_h)
    
    # 计算评估指标
    rmse1, r2_1 = calculate_metrics(y_test, y_pred1)
    rmse2, r2_2 = calculate_metrics(y_test, y_pred2)
    
    print("\n" + "="*40)
    print("Results Summary")
    print("="*40)
    print(f'DNN Model:')
    print(f'  RMSE: {rmse1:.6f}')
    print(f'  R²: {r2_1:.6f}')
    print(f'  Training Time: {train_time1:.2f} seconds')
    print()
    print(f'DNN_pro Model:')
    print(f'  RMSE: {rmse2:.6f}')
    print(f'  R²: {r2_2:.6f}')
    print(f'  Training Time: {train_time2:.2f} seconds')
    print(f'  Final k values: {model.k.numpy()[:5]}...')  # 显示前5个k值
    
    # 保存所有结果
    print("\n" + "="*40)
    print("Saving Results...")
    print("="*40)
    
    # 保存模型
    model_dnn.save('colorado_model_dnn.keras')
    model_dnn_pro.save('colorado_model_dnn_pro.keras')
    print("Models saved: colorado_model_dnn.keras, colorado_model_dnn_pro.keras")
    
    # 保存训练历史
    with open('colorado_training_history_dnn.pkl', 'wb') as file:
        pickle.dump(history1.history, file)
    print("Training history saved: colorado_training_history_dnn.pkl")
    
    # 保存DNN_pro的损失和k值
    np.savetxt('colorado_losses_dnn_pro.txt', losses)
    np.savetxt('colorado_k_values.txt', k_values)
    print("DNN_pro losses and k values saved")
    
    # 保存预测结果
    np.savetxt('colorado_predictions_dnn.txt', y_pred1)
    np.savetxt('colorado_predictions_dnn_pro.txt', y_pred2)
    np.savetxt('colorado_test_actual.txt', y_test.values)
    print("Predictions saved")
    
    # 保存评估指标
    results = {
        'DNN': {'RMSE': rmse1, 'R2': r2_1, 'Training_Time': train_time1},
        'DNN_pro': {'RMSE': rmse2, 'R2': r2_2, 'Training_Time': train_time2}
    }
    with open('colorado_results.pkl', 'wb') as file:
        pickle.dump(results, file)
    print("Results summary saved: colorado_results.pkl")
    
    # 保存数据预处理器
    with open('colorado_scaler.pkl', 'wb') as file:
        pickle.dump(scaler, file)
    print("Data scaler saved: colorado_scaler.pkl")
    
    # 保存测试数据（包含位置信息）
    y_test_save.to_csv('colorado_test_data_with_predictions.csv', index=False)
    print("Test data with predictions saved: colorado_test_data_with_predictions.csv")
    
    # 生成可视化结果
    print("\n" + "="*40)
    print("Generating Plots...")
    print("="*40)
    
    plot_prediction_vs_actual(y_test, y_pred=y_pred1, history=history1, 
                             save_filename="colorado_DNN_plot.png")
    model.plot_dnn_pro_loss(y_test, y_pred=y_pred2, loss=losses, 
                           save_filename="colorado_DNN_pro_plot.png")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)

if __name__ == "__main__":
    main()