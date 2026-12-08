# Machine Learning Assisted Symbolic Regression for SAXS Data Fitting

This repository contains the reproducible Python workflow for SAXS data preprocessing, symbolic regression, and independent SASBDB validation.

The source code is released under the [MIT License](LICENSE). The datasets are distributed separately through Zenodo and are not stored in this GitHub repository.

## Data availability

Download the data archive from Zenodo:

[https://doi.org/10.5281/zenodo.24921410](https://doi.org/10.5281/zenodo.24921410)

The Zenodo record contains the input data and the intermediate tables used by the workflow. After downloading the archive, extract its contents so that the repository contains the following layout:

```text
SAXS-Symbolic-Regression/
└── data/
    ├── simulated_data.csv
    ├── validation_data.csv
    ├── cluster=4_protein_clustered_data.csv
    ├── representative_mixed_sample.csv
    ├── representative_mixed_sample_Q100.csv
    ├── mixed_sample_long_format.csv
    ├── SASBDB_data/
    │   ├── globular_40.csv
    │   ├── high_confidence_complex_assemblie_100.csv
    │   ├── high_confidence_disordered_flexible_100.csv
    │   └── curves/
    │       └── *.csv
    └── README.md
```

The `data/` directory is intentionally excluded from Git tracking. The tracked `data/README.md` only documents the expected data layout; it does not contain the dataset itself.

To download the data:

1. Open the Zenodo DOI link above.
2. Select the published record for this dataset.
3. Download the archive from the **Files** section.
4. Extract the archive into the repository root and confirm that `data/simulated_data.csv`, `data/validation_data.csv`, and `data/SASBDB_data/curves/` exist.

### Dataset contents

| Path | Description |
| --- | --- |
| `simulated_data.csv` | Simulated SAXS curves with `mw`, `dmax`, `Rg`, and 500 intensity columns; used as input to the four-cluster preprocessing step. |
| `validation_data.csv` | Simulated SAXS curves used to evaluate the supplied Best-1 and Best-2 formulas. |
| `cluster=4_protein_clustered_data.csv` | Four-cluster KMeans output with the cluster label added to each record. |
| `representative_mixed_sample.csv` | Representative sample selected from the four clusters. |
| `representative_mixed_sample_Q100.csv` | Representative sample after retaining 100 q points. |
| `mixed_sample_long_format.csv` | Long-format table used by symbolic regression. |
| `SASBDB_data/globular_40.csv` | Updated globular-protein SASBDB metadata table. |
| `SASBDB_data/high_confidence_complex_assemblie_100.csv` | High-confidence complex-assembly metadata table. |
| `SASBDB_data/high_confidence_disordered_flexible_100.csv` | High-confidence disordered/flexible metadata table. |
| `SASBDB_data/curves/*.csv` | 240 SASBDB experimental SAXS curve files matched by SASBDB code. |

The q columns in the simulated tables are indexed from 0 to 499 and correspond to the uniformly spaced q range `0.039–0.30 Å⁻¹` used by the supplied validation code.

## Scientific workflow

1. Standardize `mw`, `dmax`, and `Rg`, then perform four-cluster KMeans analysis.
2. Select five centroid-nearest and twenty random records per cluster.
3. Rename the original 500 q columns and retain every fifth q point over `0.039–0.30 Å⁻¹`.
4. Convert the resulting table to long format.
5. Train the original gplearn symbolic-regression model using 100 runs.
6. Evaluate the supplied Best-1 and Best-2 formulas on simulated curves.
7. Validate the frozen Best-1 formula against the three SASBDB categories.
8. Generate prediction tables, metrics, residual tables, quality-control logs, and figures.

The supplied scientific formula, filtering rules, q range, sampling counts, random seed, and validation normalization are retained in the reorganized workflow.

## Repository structure

```text
config/                 Central paths and analysis parameters
data/                   Zenodo-downloaded input data; ignored by Git
preprocessing/          Clustering, representative sampling, q reduction, reshaping
symbolic_regression/    gplearn model training
validation/             Simulated-data validation followed by SASBDB testing
results/                Generated tables, formulas, logs, and figures
original_code/          Untouched copies of the supplied scripts
tests/                  Lightweight integrity tests
run_pipeline.py         Staged command-line entry point
```

## Installation

Create a clean Python environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## How to run

Run commands from the repository root after downloading and extracting the Zenodo data:

```bash
python run_pipeline.py preprocess
python run_pipeline.py symbolic_regression
python run_pipeline.py simulated_validation
python run_pipeline.py sasbdb_test
```

The complete workflow runs simulated-data validation first and the SASBDB experimental-data test second:

```bash
python run_pipeline.py all
```

The symbolic-regression stage is computationally expensive because it preserves 100 runs, a population of 5000, 50 generations, and four parallel jobs.

## Outputs

All generated files are written below `results/`:

- `results/preprocessing/`: clustered data, representative samples, q-reduced data, long-format data, metrics, and clustering figures.
- `results/symbolic_regression/`: formulas, training logs, scatter plots, and the 100-run result table.
- `results/validation/`: category-level predictions, performance metrics, residuals, figures, and quality-control summaries.
- `results/validation/simulated_formula_plots/`: simulated-data formula metrics and distributions.

## Citation

When using the code, cite this repository and the associated manuscript. When using the data, cite the Zenodo dataset record:

> Dataset DOI: [10.5281/zenodo.24921410](https://doi.org/10.5281/zenodo.24921410)

The code repository does not yet have a separate Zenodo DOI. Do not cite the dataset DOI as a DOI for the code.

## License and data notice

The source code is licensed under the MIT License. The Zenodo data archive may have additional attribution or redistribution conditions; consult its record and included metadata before redistributing the data.
