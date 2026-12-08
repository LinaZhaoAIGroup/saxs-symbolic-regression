# Zenodo dataset

The complete dataset package is published on Zenodo:

<https://doi.org/10.5281/zenodo.24921410>

Download the archive from the Zenodo record and extract its contents into this `data/` directory before running the pipeline. The data directory is intentionally ignored by Git; this file is retained as the tracked description of the required layout.

## Contents

### Simulated and preprocessing tables

- `simulated_data.csv`: simulated SAXS curves with `mw`, `dmax`, `Rg`, and 500 intensity columns. This is the input for four-cluster KMeans preprocessing.
- `validation_data.csv`: simulated SAXS curves used by `validation/01_simulated_data_validation.py` to evaluate the supplied Best-1 and Best-2 formulas.
- `cluster=4_protein_clustered_data.csv`: four-cluster KMeans output.
- `representative_mixed_sample.csv`: representative sample selected from the clusters.
- `representative_mixed_sample_Q100.csv`: representative sample after q downsampling to 100 points.
- `mixed_sample_long_format.csv`: long-format table used by symbolic regression.

### SASBDB experimental validation data

- `SASBDB_data/globular_40.csv`: updated globular-protein metadata table.
- `SASBDB_data/high_confidence_complex_assemblie_100.csv`: high-confidence complex-assembly metadata table.
- `SASBDB_data/high_confidence_disordered_flexible_100.csv`: high-confidence disordered/flexible metadata table.
- `SASBDB_data/curves/*.csv`: 240 experimental SAXS curve files matched by SASBDB code.

The simulated tables use 500 q columns indexed from 0 to 499. The supplied validation code maps these columns to a uniformly spaced q range of `0.039–0.30 Å⁻¹`.

The Zenodo record and its metadata should be cited when these data are reused. The code repository and the data archive are separate research outputs.
