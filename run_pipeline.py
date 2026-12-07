"""Command-line entry point for the staged SAXS analysis pipeline."""

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


STAGES = {
    "cluster": REPO_ROOT / "preprocessing" / "00_cluster_4.py",
    "sample": REPO_ROOT / "preprocessing" / "01_representative_sampling.py",
    "q_downsample": REPO_ROOT / "preprocessing" / "02_q_downsampling.py",
    "long_format": REPO_ROOT / "preprocessing" / "03_long_format.py",
    "symbolic_regression": REPO_ROOT / "symbolic_regression" / "01_model_training.py",
    "simulated_validation": REPO_ROOT / "validation" / "01_simulated_data_validation.py",
    "sasbdb_test": REPO_ROOT / "validation" / "02_sasbdb_test.py",
}

PREPROCESSING_STAGES = ["cluster", "sample", "q_downsample", "long_format"]


def run_stage(name):
    """Run one stage as a subprocess from the repository root."""
    script = STAGES[name]
    subprocess.run([sys.executable, str(script)], cwd=REPO_ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["preprocess", *STAGES.keys(), "all"],
        help="Stage to run. Full execution may be computationally expensive.",
    )
    args = parser.parse_args()

    if args.stage == "preprocess":
        for stage in PREPROCESSING_STAGES:
            run_stage(stage)
    elif args.stage == "all":
        for stage in PREPROCESSING_STAGES:
            run_stage(stage)
        run_stage("symbolic_regression")
        run_stage("simulated_validation")
        run_stage("sasbdb_test")
    else:
        run_stage(args.stage)


if __name__ == "__main__":
    main()
