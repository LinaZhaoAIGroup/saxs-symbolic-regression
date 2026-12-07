"""Standardize MW/Dmax/Rg, perform four-cluster KMeans, and save diagnostics."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401: registers 3-D projection
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from config.config import (
    CLUSTERED_DATA,
    N_CLUSTERS,
    PREPROCESSING_RESULTS_DIR,
    RANDOM_SEED,
    SIMULATED_DATA,
)


FEATURE_COLUMNS = ["mw", "dmax", "Rg"]


def run_clustering(input_path=SIMULATED_DATA, output_path=CLUSTERED_DATA):
    """Run the original four-cluster analysis and save data, plot, and metrics."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input data not found: {input_path}")
    df = pd.read_csv(input_path)
    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing:
        raise KeyError(f"Missing clustering columns: {missing}")

    features = df[FEATURE_COLUMNS]
    if features.isna().any().any():
        raise ValueError("Clustering features contain missing values.")

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_SEED,
        n_init=10,
    )
    df["cluster"] = kmeans.fit_predict(features_scaled)
    df = df[["cluster"] + [column for column in df.columns if column != "cluster"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    metrics = {
        "silhouette_score": silhouette_score(features_scaled, df["cluster"]),
        "davies_bouldin_index": davies_bouldin_score(features_scaled, df["cluster"]),
        "calinski_harabasz_index": calinski_harabasz_score(
            features_scaled, df["cluster"]
        ),
    }
    pd.DataFrame([metrics]).to_csv(
        PREPROCESSING_RESULTS_DIR / "clustering_metrics.csv", index=False
    )

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        features_scaled[:, 0],
        features_scaled[:, 1],
        features_scaled[:, 2],
        c=df["cluster"],
        cmap="tab10",
        s=30,
    )
    ax.set_title("3D KMeans Clustering", fontsize=16, pad=20)
    ax.set_xlabel("MW (standardized)")
    ax.set_ylabel("Dmax (standardized)")
    ax.set_zlabel("Rg (standardized)")
    ax.legend(*scatter.legend_elements(), title="Cluster", loc="upper right")
    fig.tight_layout()
    fig.savefig(PREPROCESSING_RESULTS_DIR / "cluster_4_3d.png", dpi=300)
    plt.close(fig)
    return df, metrics


if __name__ == "__main__":
    _, results = run_clustering()
    print(f"Saved clustered data to: {CLUSTERED_DATA}")
    print(results)
