"""Train the original gplearn symbolic-regression model 100 times."""

import time
import warnings
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gplearn.fitness import make_fitness
from gplearn.genetic import SymbolicRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config.config import LONG_DATA, SYMBOLIC_REGRESSION_RESULTS_DIR


warnings.filterwarnings("ignore")


def fit_func(y, y_sr, x):
    """Original relative-error fitness function."""
    fitness = (abs(y - y_sr)) / y
    return np.linalg.norm(fitness)


METRIC = make_fitness(function=fit_func, greater_is_better=False)


def train_symbolic_regression(
    input_path: Path = LONG_DATA,
    output_dir: Path = SYMBOLIC_REGRESSION_RESULTS_DIR,
    n_runs: int = 100,
):
    """Run the original 100-run GP search and save all traceable outputs."""
    if not input_path.exists():
        raise FileNotFoundError(f"Long-format input not found: {input_path}")
    data = pd.read_csv(input_path, encoding="utf-8-sig")
    if data.shape[1] < 5:
        raise ValueError("Symbolic-regression input must contain four predictors and y.")

    x = data.iloc[:, 0:4].to_numpy()
    y = data.iloc[:, 4].to_numpy().reshape(-1, 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    formulas_dir = output_dir / "formulas"
    scatter_dir = output_dir / "scatter_plots"
    for directory in (logs_dir, formulas_dir, scatter_dir):
        directory.mkdir(parents=True, exist_ok=True)

    results = []
    log_path = logs_dir / "symbolic_regression_log.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("Run, R², MSE, MAE, Complexity, Formula\n")
        for run_index in range(n_runs):
            start_time = time.time()
            estimator = SymbolicRegressor(
                population_size=5000,
                generations=50,
                stopping_criteria=0.00,
                p_crossover=0.7,
                p_subtree_mutation=0.1,
                p_hoist_mutation=0.1,
                p_point_mutation=0.1,
                metric=METRIC,
                parsimony_coefficient=0.01,
                max_samples=1,
                verbose=1,
                n_jobs=4,
                random_state=run_index,
                function_set=["add", "sub", "mul", "div"],
            )
            estimator.fit(x, y.ravel())
            prediction = estimator.predict(x)
            program = estimator._program
            complexity = str(program).count("(")
            r2 = r2_score(y, prediction)
            mse = mean_squared_error(y, prediction)
            mae = mean_absolute_error(y, prediction)
            formula = str(program)

            print(
                f"Run {run_index}: R² = {r2:.4f}, MSE = {mse:.6f}, "
                f"MAE = {mae:.6f}, Complexity = {complexity}, Formula = {formula}"
            )
            log_file.write(
                f"{run_index}, {r2:.4f}, {mse:.6f}, {mae:.6f}, "
                f"{complexity}, {formula}\n"
            )
            (formulas_dir / f"run_{run_index}_formula.txt").write_text(
                formula, encoding="utf-8"
            )
            results.append(
                {
                    "Run": run_index,
                    "R²": r2,
                    "MSE": mse,
                    "MAE": mae,
                    "Complexity": complexity,
                    "Formula": formula,
                    "Elapsed_seconds": time.time() - start_time,
                }
            )

            fig = plt.figure(figsize=(8, 6), dpi=600)
            plt.scatter(y, prediction, color="royalblue", s=20, alpha=0.5)
            plt.plot([min(y), max(y)], [min(y), max(y)], "k--", lw=2)
            plt.xlabel("Actual Values", fontsize=14, fontname="Times New Roman")
            plt.ylabel("Predicted Values", fontsize=14, fontname="Times New Roman")
            plt.title(
                "Symbolic Regression Prediction Performance",
                fontsize=14,
                fontweight="bold",
                fontname="Times New Roman",
            )
            plt.grid(False)
            fig.savefig(
                scatter_dir / f"scatter_plot_run_{run_index}_R2_{r2 * 1000:.0f}.png"
            )
            plt.close(fig)

    results_path = output_dir / "100gplearn_symbolic_regression_results.csv"
    pd.DataFrame(results).to_csv(results_path, index=False)
    print(f"Symbolic-regression results saved to: {results_path}")
    return pd.DataFrame(results)


if __name__ == "__main__":
    train_symbolic_regression()
