"""Rename the original 500 q columns and retain every fifth q point."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from config.config import (
    N_Q_POINTS,
    PREPROCESSING_RESULTS_DIR,
    Q_DOWNSAMPLE_STEP,
    Q_MAX,
    Q_MIN,
    Q100_DATA,
    REPRESENTATIVE_DATA,
)


def downsample_q(input_path=REPRESENTATIVE_DATA, output_path=Q100_DATA):
    """Preserve the original q range and 100-point downsampling rule."""
    df = pd.read_csv(input_path)
    old_q_columns = [
        column
        for column in df.columns
        if column.isdigit() and 0 <= int(column) <= N_Q_POINTS - 1
    ]
    if len(old_q_columns) != N_Q_POINTS:
        raise ValueError(f"Expected {N_Q_POINTS} q columns, found {len(old_q_columns)}")

    q_values = np.linspace(Q_MIN, Q_MAX, N_Q_POINTS)
    new_q_columns = [f"{q:.5f}" for q in q_values]
    renamed = df.rename(columns=dict(zip(old_q_columns, new_q_columns)))
    selected_q_columns = new_q_columns[::Q_DOWNSAMPLE_STEP]
    metadata_columns = [column for column in renamed.columns if column not in new_q_columns]
    result = renamed[metadata_columns + selected_q_columns]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    result = downsample_q()
    print(f"Saved {len(result.columns)}-column Q100 table to: {Q100_DATA}")
