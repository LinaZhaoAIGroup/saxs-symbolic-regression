"""Convert the downsampled wide SAXS table to long format."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from config.config import LONG_DATA, Q100_DATA


def to_long_format(input_path=Q100_DATA, output_path=LONG_DATA):
    """Melt q columns while retaining MW, Dmax, and Rg metadata."""
    df = pd.read_csv(input_path)
    q_columns = [column for column in df.columns if column.replace(".", "", 1).isdigit()]
    metadata_columns = ["mw", "dmax", "Rg"]
    missing = [column for column in metadata_columns if column not in df.columns]
    if missing:
        raise KeyError(f"Missing long-format metadata columns: {missing}")
    result = df.melt(
        id_vars=metadata_columns,
        value_vars=q_columns,
        var_name="Q",
        value_name="y",
    )
    result["Q"] = result["Q"].astype(float)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    result = to_long_format()
    print(f"Saved long-format data to: {LONG_DATA} ({len(result)} rows)")
