import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from sklearn.metrics import mean_absolute_error, mean_squared_error
import random
from scipy.interpolate import make_interp_spline

示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


data = pd.read_csv('validation_data.csv')

# 生成均匀 Q 值 & 重命名后续列
Q_values = np.linspace(0.039, 0.3, 500)
data.columns = list(data.columns[:3]) + [f'Q_{i+1}' for i in range(500)]

# 3. 定义待评估的符号回归公式
formulas = [
lambda X0, X1, X2, X3: (X0 + 0.923*X2)*(-X1 + 2*X2 + 1.158)*(-X0*X2*X3*(X0 + X2) + X0 + X3)/(X1*X3*(X0 - X3)*(0.396*X2*(X0 + 0.923*X2)*(X0 + X2) - X3*(X1*X2*X3 - 1)*(X1**3*X3**8*(X0 + X2) + 0.923)*(-X0*X2*X3*(X0 + X2) + X0 + X3))),
     lambda X0, X1, X2, X3: -(X3 - 4.120)*(X0*(X0 - X1) + X1*X3)*(X0 + X1*X3**2 + X3)/(X0*(X0*X3**2 + 1)*(X0**2*X1**2*X3**7*(X0*(X0 - X1) + X1*X3)*(X0 + X1*X3**2 + X3) - 1.60*(X0 - X1)*(X2 + 1)*(X3 - 4.120))),
    
]

# 4. 创建结果输出根目录
output_root_dir = "444formula_plots"
os.makedirs(output_root_dir, exist_ok=True)

# 5. 遍历公式进行评估与可视化
for idx, formula in enumerate(formulas):
    formula_name = f'Formula_{idx + 1}'
    formula_dir = os.path.join(output_root_dir, formula_name)
    os.makedirs(formula_dir, exist_ok=True)

    R2_vals = []
    MAE_vals = []
    MSE_vals = []

    for sample_index in range(len(data)):
        mw, dmax, Rg = data.iloc[sample_index, :3]
        I_true = data.iloc[sample_index, 3:].values
        try:
            I_pred = formula(mw, dmax, Rg, Q_values)
            slope, intercept, r_val, *_ = linregress(I_true, I_pred)
            r2 = r_val**2
            mae = mean_absolute_error(I_true, I_pred)
            mse = mean_squared_error(I_true, I_pred)
        except Exception as e:
            r2 = mae = mse = np.nan
        R2_vals.append(r2)
        MAE_vals.append(mae)
        MSE_vals.append(mse)

    for metric_vals, metric_name, color in [
        (R2_vals, 'R2', 'skyblue'),
        (MAE_vals, 'MAE', 'lightgreen'),
        (MSE_vals, 'MSE', 'salmon'),
    ]:
        counts, bins = np.histogram(metric_vals, bins=10)
        bin_centers = 0.5 * (bins[1:] + bins[:-1])
        spline = make_interp_spline(bin_centers, counts, k=3)
        x_smooth = np.linspace(bin_centers.min(), bin_centers.max(), 300)
        y_smooth = spline(x_smooth)

        plt.figure(figsize=(10, 6))
        plt.hist(metric_vals, bins=10, color=color, edgecolor='black', alpha=0.6, label='Histogram')
        plt.plot(x_smooth, y_smooth, color='black', linestyle='--', linewidth=2.2, label='Smoothed Curve')
        plt.title(f'{formula_name} – {metric_name} Distribution')
        plt.xlabel(metric_name)
        plt.ylabel('Frequency')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(formula_dir, f'{metric_name.lower()}_distribution.png'), dpi=300)
        plt.close()

    with open(os.path.join(formula_dir, 'metrics_summary.txt'), 'w') as f:
        f.write(f'Mean R²: {np.nanmean(R2_vals):.6f}\n')
        f.write(f'Mean MAE: {np.nanmean(MAE_vals):.6f}\n')
        f.write(f'Mean MSE: {np.nanmean(MSE_vals):.6f}\n')

output_root_dir
