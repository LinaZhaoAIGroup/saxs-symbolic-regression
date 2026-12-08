"""Central configuration for the reproducible SAXS analysis pipeline."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
PREPROCESSING_RESULTS_DIR = RESULTS_DIR / "preprocessing"
SYMBOLIC_REGRESSION_RESULTS_DIR = RESULTS_DIR / "symbolic_regression"
VALIDATION_RESULTS_DIR = RESULTS_DIR / "validation"
SIMULATED_VALIDATION_RESULTS_DIR = VALIDATION_RESULTS_DIR / "simulated_formula_plots"

SIMULATED_DATA = DATA_DIR / "simulated_data.csv"
SIMULATED_VALIDATION_DATA = DATA_DIR / "validation_data.csv"
CLUSTERED_DATA = PREPROCESSING_RESULTS_DIR / "cluster=4_protein_clustered_data.csv"
REPRESENTATIVE_DATA = PREPROCESSING_RESULTS_DIR / "representative_mixed_sample.csv"
Q100_DATA = PREPROCESSING_RESULTS_DIR / "representative_mixed_sample_Q100.csv"
LONG_DATA = PREPROCESSING_RESULTS_DIR / "mixed_sample_long_format.csv"

METADATA_DIR = DATA_DIR / "SASBDB_data"
CURVE_DIR = METADATA_DIR / "curves"
CATEGORY_FILES = {
    "globular": "globular_40.csv",
    "complex_assemblies": "high_confidence_complex_assemblie_100.csv",
    "disordered_flexible": "high_confidence_disordered_flexible_100.csv",
}

RANDOM_SEED = 42
N_CLUSTERS = 4
REPRESENTATIVE_N = 5
RANDOM_SAMPLE_N = 20
Q_MIN = 0.039
Q_MAX = 0.30
N_Q_POINTS = 500
Q_DOWNSAMPLE_STEP = 5

# These values are copied from the original validation script.
NORMALIZATION = "minmax"
EXCLUDE_DUPLICATE_CURVES = True
REQUIRE_GUINIER_CONSISTENT = False
REQUIRE_MW_AVAILABLE = True
PLOT_EACH_CURVE = True
SAVE_FORMAT = "png"
FIGURE_DPI = 300
N_Q_BINS = 12
RESIDUAL_YLIM = (-1, 1)
