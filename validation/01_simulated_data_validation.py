"""Evaluate the supplied symbolic-regression formulas on simulated SAXS curves."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline
from scipy.stats import linregress
from sklearn.metrics import mean_absolute_error, mean_squared_error

from config.config import (
    SIMULATED_VALIDATION_DATA,
    SIMULATED_VALIDATION_RESULTS_DIR,
)


Q_VALUES = np.linspace(0.039, 0.3, 500)
METRICS = ("R2", "MAE", "MSE")


def best1_formula(x0, x1, x2, x3):
    """Return the supplied Best-1 formula without changing its constants."""
    return (
        (x0 + 0.923 * x2)
        * (-x1 + 2 * x2 + 1.158)
        * (-x0 * x2 * x3 * (x0 + x2) + x0 + x3)
        / (
            x1
            * x3
            * (x0 - x3)
            * (
                0.396 * x2 * (x0 + 0.923 * x2) * (x0 + x2)
                - x3
                * (x1 * x2 * x3 - 1)
                * (x1**3 * x3**8 * (x0 + x2) + 0.923)
                * (-x0 * x2 * x3 * (x0 + x2) + x0 + x3)
            )
        )
    )


def best2_formula(x0, x1, x2, x3):
    """Return the supplied Best-2 formula without changing its constants."""
    return -(
        (x3 - 4.120)
        * (x0 * (x0 - x1) + x1 * x3)
        * (x0 + x1 * x3**2 + x3)
        / (
            x0
            * (x0 * x3**2 + 1)
            * (
                x0**2 * x1**2 * x3**7
                * (x0 * (x0 - x1) + x1 * x3)
                * (x0 + x1 * x3**2 + x3)
                - 1.60 * (x0 - x1) * (x2 + 1) * (x3 - 4.120)
            )
        )
    )


FORMULAS = {
    "Formula_1": best1_formula,
    "Formula_2": best2_formula,
}


def evaluate_formula(formula, data):
    """Calculate per-curve R2, MAE, and MSE using the original definitions."""
    records = []
    for sample_index in range(len(data)):
        mw, dmax, rg = data.iloc[sample_index, :3]
        intensity_true = data.iloc[sample_index, 3:].to_numpy(dtype=float)
        try:
            intensity_pred = np.asarray(
                formula(mw, dmax, rg, Q_VALUES), dtype=float
            )
            _, _, correlation, _, _ = linregress(intensity_true, intensity_pred)
            values = {
                "R2": correlation**2,
                "MAE": mean_absolute_error(intensity_true, intensity_pred),
                "MSE": mean_squared_error(intensity_true, intensity_pred),
            }
        except Exception as exc:
            values = {metric: np.nan for metric in METRICS}
            values["error"] = str(exc)
        values["sample_index"] = sample_index
        records.append(values)
    return pd.DataFrame(records)


def save_metric_distribution(values, metric_name, output_path, title):
    """Save a histogram and a smoothed curve when finite data support it."""
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if len(finite_values) == 0:
        return

    counts, bins = np.histogram(finite_values, bins=10)
    centers = 0.5 * (bins[1:] + bins[:-1])
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(
        finite_values,
        bins=10,
        color={"R2": "skyblue", "MAE": "lightgreen", "MSE": "salmon"}[metric_name],
        edgecolor="black",
        alpha=0.6,
        label="Histogram",
    )
    if len(np.unique(centers)) >= 4:
        smooth = make_interp_spline(centers, counts, k=3)
        x_smooth = np.linspace(centers.min(), centers.max(), 300)
        ax.plot(
            x_smooth,
            smooth(x_smooth),
            color="black",
            linestyle="--",
            linewidth=2.2,
            label="Smoothed Curve",
        )
    ax.set_title(title)
    ax.set_xlabel(metric_name)
    ax.set_ylabel("Frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def run_simulated_validation(
    input_path=SIMULATED_VALIDATION_DATA,
    output_root=SIMULATED_VALIDATION_RESULTS_DIR,
):
    """Evaluate both supplied formulas and save summaries under results/validation."""
    if not input_path.exists():
        raise FileNotFoundError(f"Simulated data not found: {input_path}")
    data = pd.read_csv(input_path)
    if data.shape[1] != 503:
        raise ValueError(
            f"Expected 3 metadata columns and 500 intensity columns; found {data.shape[1]} columns."
        )

    output_root.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for formula_name, formula in FORMULAS.items():
        formula_dir = output_root / formula_name
        formula_dir.mkdir(parents=True, exist_ok=True)
        metrics = evaluate_formula(formula, data)
        metrics.to_csv(formula_dir / "per_sample_metrics.csv", index=False)

        summary = {
            "formula": formula_name,
            "n_samples": len(metrics),
            "mean_R2": metrics["R2"].mean(),
            "mean_MAE": metrics["MAE"].mean(),
            "mean_MSE": metrics["MSE"].mean(),
        }
        summary_rows.append(summary)
        for metric in METRICS:
            save_metric_distribution(
                metrics[metric],
                metric,
                formula_dir / f"{metric.lower()}_distribution.png",
                f"{formula_name} – {metric} Distribution",
            )
        (formula_dir / "metrics_summary.txt").write_text(
            f"Mean R²: {summary['mean_R2']:.6f}\n"
            f"Mean MAE: {summary['mean_MAE']:.6f}\n"
            f"Mean MSE: {summary['mean_MSE']:.6f}\n",
            encoding="utf-8",
        )

    summary_path = output_root / "formula_metrics_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    return pd.DataFrame(summary_rows)


if __name__ == "__main__":
    print(run_simulated_validation())
