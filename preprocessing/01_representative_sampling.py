"""Select centroid-nearest and random representatives from each cluster."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config.config import (
    CLUSTERED_DATA,
    PREPROCESSING_RESULTS_DIR,
    RANDOM_SAMPLE_N,
    RANDOM_SEED,
    REPRESENTATIVE_DATA,
    REPRESENTATIVE_N,
)


def sample_representatives(input_path=CLUSTERED_DATA, output_path=REPRESENTATIVE_DATA):
    """Preserve the original 5-nearest + 20-random sampling per cluster."""
    if not input_path.exists():
        raise FileNotFoundError(f"Clustered data not found: {input_path}")
    df = pd.read_csv(input_path)
    required = {"mw", "dmax", "Rg", "cluster"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"Missing sampling columns: {missing}")

    features_scaled = StandardScaler().fit_transform(df[["mw", "dmax", "Rg"]])
    centroids = {
        label: features_scaled[df["cluster"] == label].mean(axis=0)
        for label in sorted(df["cluster"].unique())
    }
    df["dist_to_centroid"] = [
        np.linalg.norm(features_scaled[index] - centroids[int(row["cluster"])])
        for index, (_, row) in enumerate(df.iterrows())
    ]

    selected = []
    for label, group in df.groupby("cluster"):
        if len(group) < REPRESENTATIVE_N + RANDOM_SAMPLE_N:
            raise ValueError(
                f"Cluster {label} has {len(group)} rows; "
                f"at least {REPRESENTATIVE_N + RANDOM_SAMPLE_N} are required."
            )
        representative = group.nsmallest(REPRESENTATIVE_N, "dist_to_centroid")
        remaining = group.drop(representative.index)
        random_part = remaining.sample(
            n=RANDOM_SAMPLE_N, random_state=RANDOM_SEED
        )
        selected.append(pd.concat([representative, random_part]))

    result = pd.concat(selected).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    result.groupby("cluster").size().to_csv(
        PREPROCESSING_RESULTS_DIR / "representative_sample_counts.csv",
        header=["n_samples"],
    )
    return result


if __name__ == "__main__":
    result = sample_representatives()
    print(result.groupby("cluster").size())
    print(f"Saved representative sample to: {REPRESENTATIVE_DATA}")
