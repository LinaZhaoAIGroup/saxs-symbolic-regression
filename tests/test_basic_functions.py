"""Lightweight tests that do not run the expensive model or full validation."""

from pathlib import Path

from config.config import CATEGORY_FILES, CURVE_DIR, DATA_DIR, Q_MAX, Q_MIN


def test_input_files_exist():
    assert (DATA_DIR / "simulated_data.csv").exists()
    assert (DATA_DIR / "validation_data.csv").exists()
    for filename in CATEGORY_FILES.values():
        assert (DATA_DIR / "SASBDB_data" / filename).exists()
    assert CURVE_DIR.exists()


def test_q_range_is_valid():
    assert 0 < Q_MIN < Q_MAX


def test_pipeline_scripts_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "run_pipeline.py").exists()
    assert (root / "validation" / "01_simulated_data_validation.py").exists()
    assert (root / "validation" / "02_sasbdb_test.py").exists()
