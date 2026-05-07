import numpy as np
import pandas as pd
import scipy.io  # <--- 关键：用于导出 MATLAB 文件
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import os
import time

# ================= 1. 实验配置 =================
# 崇阳站文件路径
file_path = r'C:\Users\Lenovo\Desktop\DianLiCeng\2021\yunnankunmingTEC2021\TEC_Chongyang_VMD5_Final.csv'

if not os.path.exists(file_path):
    raise FileNotFoundError(f"❌ 找不到文件: {file_path}")

print(f"✅ 锁定崇阳站数据: {file_path}")
df = pd.read_csv(file_path)

# ================= 1.5 数据清洗 (修复垂直突变 & 归零) =================
print("🧹 [数据清洗] 正在去除 RawTEC 中的异常值和垂直突变...")

# 1. 修复异常归零 (< 0.5)
df.loc[df['RawTEC'] < 0.5, 'RawTEC'] = np.nan

# 2. 修复垂直突变 (Diff > 3.0)
jumps = df['RawTEC'].diff().abs()
df.loc[jumps > 3.0, 'RawTEC'] = np.nan

# 3. 线性插值填补
df['RawTEC'] = df['RawTEC'].interpolate(method='linear')
# 边界检查
df.loc[df['RawTEC'] < 0, 'RawTEC'] = 0
print("✅ 清洗完成。")

# ================= 2. 核心函数 =================
def create_dataset(dataset, lookback):
    X, Y = [], []
    for i in range(len(dataset) - lookback):
        X.append(dataset[i : i + lookback, 0])
        Y.append(dataset[i + lookback, 0])
    return np.array(X), np.array(Y)

def train_component(name, data_series, lookback):
    """预测单个分量"""
    print(f"⚡ [正在处理] {name} ...", end='\r')
    
    # 归一化
    scaler = MinMaxScaler(feature_range=(-1, 1))
    data = data_series.values.reshape(-1, 1)
    scaled_data = scaler.fit_transform(data)
    
    # 数据集
    X, y = create_dataset(scaled_data, lookback)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # 划分 (80% 训练)
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # 建模
    model = Sequential([
        LSTM(64, input_shape=(lookback, 1)), 
        Dropout(0.1),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    
    # 训练
    model.fit(X_train, y_train, epochs=12, batch_size=32, verbose=0)
    
    # 预测
    pred_scaled = model.predict(X_test, verbose=0)
    pred = scaler.inverse_transform(pred_scaled)
    
    return pred, train_size

# ================= 3. 执行全分量预测 =================
components = ['IMF1', 'IMF2', 'IMF3', 'IMF4', 'IMF5', 'Residual']
final_pred_sum = None
lookback = 24
start_time = time.time()

print("\n🚀 开始崇阳站 (HBCY) 全分量集成预测...")

for comp in components:
    if comp not in df.columns:
        raise ValueError(f"❌ 缺少列: {comp}")
        
    comp_data = df[comp]
    pred, split_idx = train_component(comp, comp_data, lookback)
    
    if final_pred_sum is None:
        final_pred_sum = np.zeros_like(pred)
    final_pred_sum += pred

print(f"\n🏁 全部完成！耗时: {time.time()-start_time:.1f} 秒")

# ================= 4. 准备导出数据 =================
# 获取对应的真实值 (使用清洗后的数据)
test_start_idx = split_idx + lookback
actual_vtec = df['RawTEC'].values[test_start_idx : test_start_idx + len(final_pred_sum)].reshape(-1, 1)

# 计算指标
rmse = np.sqrt(mean_squared_error(actual_vtec, final_pred_sum))
r2 = r2_score(actual_vtec, final_pred_sum)

print("\n" + "="*50)
print(f"🏆 湖北崇阳站 (HBCY) 最终结果:")
print(f"   RMSE: {rmse:.5f} TECU")
print(f"   R²  : {r2:.5f}")
print("="*50)

# ================= 5. 导出 MATLAB 文件 (.mat) =================
save_file = 'Chongyang_Fixed_Data.mat'

# 为了保险起见，对预测结果也做一次“去突变”检查 (Double Check)
pred_series = pd.Series(final_pred_sum.flatten())
spikes = pred_series.diff().abs() > 3.0
if spikes.sum() > 0:
    print(f"⚠️ 预测结果中发现 {spikes.sum()} 个微小突变，正在抹平...")
    pred_series[spikes] = np.nan
    pred_series = pred_series.interpolate()
    final_pred_sum = pred_series.values.reshape(-1, 1)

# 构建字典
matlab_data = {
    'obs': actual_vtec,       # 变量名: obs
    'pred': final_pred_sum,   # 变量名: pred
    'rmse': rmse              # 变量名: rmse
}

scipy.io.savemat(save_file, matlab_data)
print(f"\n💾 MATLAB 数据已导出: {save_file}")
print("👉 请打开 MATLAB 运行绘图代码。")