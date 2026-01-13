# plot_detr_log.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ========== 基础设置（无中文，解决所有字体警告） ==========
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']

# ========== 读取数据 ==========
csv_path = "./AAA_output/log_to_csv.csv"
df = pd.read_csv(csv_path)

# ========== 核心列校验 ==========
required_cols = ['epoch', 'train_loss', 'test_loss']
missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    raise ValueError(f"Missing core columns: {missing_cols}\nCurrent columns: {df.columns.tolist()}")

# 转换为numpy数组（解决多维索引问题）
epochs = df['epoch'].to_numpy()
train_loss = df['train_loss'].to_numpy()
test_loss = df['test_loss'].to_numpy()

# ========== 绘图（仅损失曲线，单列布局更合理） ==========
plt.figure(figsize=(10, 6))

# 绘制损失曲线
plt.plot(epochs, train_loss, label='Train Loss', linewidth=2, color='#1f77b4', marker='o', markersize=3)
plt.plot(epochs, test_loss, label='Test Loss', linewidth=2, color='#ff7f0e', marker='s', markersize=3)

# 图表美化
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('DETR Training & Test Loss Curve', fontsize=14, pad=20)
plt.legend(fontsize=11)
plt.grid(alpha=0.3, linestyle='--', linewidth=0.8)
plt.tick_params(axis='both', labelsize=10)

# 调整布局并保存（高清）
plt.tight_layout()
plt.savefig("./AAA_output/csv_to_fig.png", dpi=300, bbox_inches='tight')
plt.close()

# ========== 输出简洁报告 ==========
print("="*50)
print("Plot completed successfully!")
print(f"Output file: ./AAA_output/csv_to_fig.png")
print("="*50)
print(f"Training Summary:")
print(f"  Epochs: {epochs.min()} ~ {epochs.max()}")
print(f"  Train Loss: {train_loss.min():.4f} ~ {train_loss.max():.4f} (Avg: {train_loss.mean():.4f})")
print(f"  Test Loss: {test_loss.min():.4f} ~ {test_loss.max():.4f} (Avg: {test_loss.mean():.4f})")
print("="*50)