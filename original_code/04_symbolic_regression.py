import os
import pandas as pd
from gplearn.genetic import SymbolicRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
from gplearn.fitness import make_fitness
import matplotlib.pyplot as plt
import time
import warnings

warnings.filterwarnings("ignore")


data = pd.read_csv('mixed_sample_long_format.csv', encoding='gbk', header=0, delimiter=',')


print("数据的前几行：")
print(data.head())


X = data.iloc[:, 0:4].values
y = data.iloc[:, 4].values.reshape(-1, 1)

print("\n自变量 X 的前几行：")
print(X[:5])
print("\n因变量 y 的前几行：")
print(y[:5])


# 定义适应度函数
def fit_func(y, y_sr, x):
    fitness = (abs(y - y_sr)) / y
    return np.linalg.norm(fitness)


metric = make_fitness(function=fit_func, greater_is_better=False)


# 定义符号回归函数
def sr_gp(x, y, output_dir="Kmeans_results"):
    os.makedirs(output_dir, exist_ok=True)

    logs_dir = os.path.join(output_dir, "logs")
    formulas_dir = os.path.join(output_dir, "formulas")
    scatter_plots_dir = os.path.join(output_dir, "scatter_plots")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(formulas_dir, exist_ok=True)
    os.makedirs(scatter_plots_dir, exist_ok=True)

    results = []

    log_file_path = os.path.join(logs_dir, "symbolic_regression_log.txt")
    with open(log_file_path, "w") as log_file:
        log_file.write("Run, R², MSE, MAE, Complexity, Formula\n")

        for i in range(100):
            start_time = time.time()

            est_gp = SymbolicRegressor(
                population_size=5000,
                generations=50,
                stopping_criteria=0.00,
                p_crossover=0.7,
                p_subtree_mutation=0.1,
                p_hoist_mutation=0.1,
                p_point_mutation=0.1,
                metric=metric,
                parsimony_coefficient=0.01,
                max_samples=1,
                verbose=1,
                n_jobs=4,
                random_state=i,
                function_set=['add', 'sub', 'mul', 'div']
            )

            est_gp.fit(x, y.ravel())
            y_sr = est_gp.predict(x)

            program = est_gp._program
            complexity = str(program).count('(')
            r2 = r2_score(y, y_sr)
            mse = mean_squared_error(y, y_sr)
            mae = mean_absolute_error(y, y_sr)

            print(
                f"Run {i}: R² = {r2:.4f}, MSE = {mse:.6f}, MAE = {mae:.6f}, Complexity = {complexity}, Formula = {program}")
            log_file.write(f"{i}, {r2:.4f}, {mse:.6f}, {mae:.6f}, {complexity}, {program}\n")

            formula_path = os.path.join(formulas_dir, f"run_{i}_formula.txt")
            with open(formula_path, "w") as formula_file:
                formula_file.write(str(program))

            results.append({
                'Run': i,
                'R²': r2,
                'MSE': mse,
                'MAE': mae,
                'Complexity': complexity,
                'Formula': str(program)
            })

            plt.figure(figsize=(8, 6), dpi=600)
            plt.scatter(y, y_sr, color='royalblue', s=20, alpha=0.5)
            plt.plot([min(y), max(y)], [min(y), max(y)], 'k--', lw=2)
            plt.xlabel('Actual Values', fontsize=14, fontname='Times New Roman')
            plt.ylabel('Predicted Values', fontsize=14, fontname='Times New Roman')
            plt.title(f'Symbolic Regression Prediction Performance', fontsize=14, fontweight='bold',
                      fontname='Times New Roman')
            plt.grid(False)

            # 保存散点图到文件
            scatter_plot_path = os.path.join(scatter_plots_dir, f"scatter_plot_run_{i}_R2_{r2 * 1000:.0f}.png")
            plt.savefig(scatter_plot_path)
            plt.close()

    return results


# 执行符号回归
results = sr_gp(X, y)

results_df = pd.DataFrame(results)
results_df.to_csv('Kmeans_results/100gplearn_symbolic_regression_results.csv', index=False)
print("符号回归结果已保存到 'Kmeans_results/100gplearn_symbolic_regression_results.csv'")