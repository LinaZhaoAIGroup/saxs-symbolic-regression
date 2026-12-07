from pathlib import Path
import warnings
import re

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# ============================================================
# 1. USER CONFIGURATION
# ============================================================

PROJECT_DIR = Path("/home/xiaohui/wqw/Clustering20250617")
METADATA_DIR = PROJECT_DIR / "SASBDB_data"
CURVE_DIR = METADATA_DIR / "curves"
OUTPUT_DIR = PROJECT_DIR / "SASBDB_Best_1_Validation_threeCategories"

CATEGORY_FILES = {
    "globular": "globular_30.csv",
    "complex_assemblies": "high_confidence_complex_assemblie_100.csv",
    "disordered_flexible": "high_confidence_disordered_flexible_100.csv",
}

CATEGORY_NAMES = {
    "globular": "Globular Proteins",
    "disordered_flexible": "Disordered/Flexible Proteins",
    "complex_assemblies": "Complex Assemblies",
}

# =========================
# Color settings
# =========================
COLOR_EXP = "#2E86C1"
COLOR_PRED = "black"

COLOR_LINEAR = "#2878B5"
COLOR_LOG = "#E67E22"
COLOR_RESIDUAL = "#8064A2"

FIGSIZE = (8, 5)
RESIDUAL_FIGSIZE = (8, 3)  # half-width layout; height unchanged
RANDOM_SEED = 42

matplotlib.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 20,
    "axes.titlesize": 13,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "axes.unicode_minus": False,
    "axes.linewidth": 1.2,
    "svg.fonttype": "none",
})

Q_MIN = 0.039
Q_MAX = 0.30

# Must match the preprocessing used to train the original formula.
# Options: "none", "max", "minmax".
NORMALIZATION = "minmax"

EXCLUDE_DUPLICATE_CURVES = True
REQUIRE_GUINIER_CONSISTENT = False
REQUIRE_MW_AVAILABLE = True
PLOT_EACH_CURVE = True

SAVE_FORMAT = "png"  # "png" or "svg"
FIGURE_DPI = 300
N_Q_BINS = 12

# Residual plot y-axis limits
RESIDUAL_YLIM = (-1, 1)

np.random.seed(RANDOM_SEED)


# ============================================================
# 2. FROZEN BEST-1 FORMULA
# ============================================================

def best1_formula(mw_kda, dmax_A, rg_A, q_A):
    """Return the original frozen Best-1 prediction; do not refit on SASBDB."""
    X0 = mw_kda
    X1 = dmax_A
    X2 = rg_A
    X3 = np.asarray(q_A, dtype=float)

    numerator = (
            (X0 + 0.923 * X2)
            * (-X1 + 2 * X2 + 1.158)
            * (-X0 * X2 * X3 * (X0 + X2) + X0 + X3)
    )

    denominator = (
            X1 * X3 * (X0 - X3)
            * (
                    0.396 * X2 * (X0 + 0.923 * X2) * (X0 + X2)
                    - X3 * (X1 * X2 * X3 - 1)
                    * (X1 ** 3 * X3 ** 8 * (X0 + X2) + 0.923)
                    * (-X0 * X2 * X3 * (X0 + X2) + X0 + X3)
            )
    )

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        prediction = numerator / denominator

    return np.asarray(prediction, dtype=float)


# ============================================================
# 3. NORMALIZATION AND FILE HELPERS
# ============================================================

def normalize_experimental_intensity(intensity, sigma):
    """Apply the selected normalization to experimental intensity and sigma."""
    intensity = np.asarray(intensity, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    if NORMALIZATION is None:
        raise ValueError(
            "Set NORMALIZATION after verifying original training preprocessing."
        )

    if NORMALIZATION == "none":
        return intensity.copy(), sigma.copy()

    if NORMALIZATION == "max":
        scale = np.nanmax(intensity)
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("Invalid maximum intensity.")
        return intensity / scale, sigma / abs(scale)

    if NORMALIZATION == "minmax":
        low = np.nanmin(intensity)
        high = np.nanmax(intensity)
        scale = high - low
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("Constant or invalid intensity curve.")
        return (intensity - low) / scale, sigma / abs(scale)

    raise ValueError(f"Unsupported NORMALIZATION: {NORMALIZATION}")


def inverse_normalize_prediction(prediction, reference_intensity):
    """
    Convert formula predictions from normalized units back to the original
    intensity scale using the same q evaluation interval used for validation.
    """
    prediction = np.asarray(prediction, dtype=float)
    reference_intensity = np.asarray(reference_intensity, dtype=float)

    if NORMALIZATION == "none":
        return prediction.copy()

    if NORMALIZATION == "max":
        scale = np.nanmax(reference_intensity)
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("Cannot inverse-normalize: invalid maximum intensity.")
        return prediction * scale

    if NORMALIZATION == "minmax":
        low = np.nanmin(reference_intensity)
        high = np.nanmax(reference_intensity)
        scale = high - low
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("Cannot inverse-normalize: invalid min-max range.")
        return prediction * scale + low

    raise ValueError(f"Unsupported NORMALIZATION: {NORMALIZATION}")


def read_csv_flexible(path):
    """
    Read metadata CSVs and SAXS curve files using common encodings.
    UTF-8 is tried first; GB18030/GBK are fallback options.
    """
    encodings = ["utf-8-sig", "utf-8", "gb18030", "gbk", "cp1252"]
    last_error = None

    for encoding in encodings:
        try:
            df = pd.read_csv(
                path,
                sep=None,
                engine="python",
                comment="#",
                encoding=encoding,
            )
            df.columns = (
                df.columns.astype(str)
                .str.replace("\ufeff", "", regex=False)
                .str.strip()
            )
            print(f"[READ] {Path(path).name} | encoding={encoding}")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Could not decode {path} using {encodings}. Last error: {last_error}",
    )


def normalize_metadata_columns(df):
    """Map actual SASBDB metadata headers to the names used by this script."""
    aliases = {
        "SASBDB Name": "SASBDB_Name",
        "Protein Name": "protein_name",
        "Expected MW (kDa)": "MW_expected_kDa",
    }

    lookup = {str(col).strip().casefold(): col for col in df.columns}
    rename_map = {}

    for source, target in aliases.items():
        actual = lookup.get(source.casefold())
        if actual is not None and actual != target:
            rename_map[actual] = target

    if rename_map:
        df = df.rename(columns=rename_map)

    df.columns = (
        df.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )
    return df


def resolve_curve_path(curve_file, sasbdb_code, metadata_path):
    """
    Use curve_file when supplied. Otherwise find a curve under CURVE_DIR
    whose filename is exactly SASBDB_code or starts with SASBDB_code plus
    a separator. Ambiguous matches are reported instead of guessed.
    """
    if curve_file is not None and not pd.isna(curve_file):
        value = str(curve_file).strip()
        if value:
            raw = Path(value)
            candidates = [raw] if raw.is_absolute() else [
                metadata_path.parent / raw,
                CURVE_DIR / raw,
                CURVE_DIR / raw.name,
                METADATA_DIR / raw,
                METADATA_DIR / raw.name,
            ]

            for candidate in candidates:
                if candidate.is_file():
                    return candidate.resolve()

    code = str(sasbdb_code).strip()
    if not code:
        raise FileNotFoundError("Empty SASBDB_code; cannot match a curve.")

    if not CURVE_DIR.exists():
        raise FileNotFoundError(f"Curve directory does not exist: {CURVE_DIR}")

    all_files = [p for p in CURVE_DIR.rglob("*") if p.is_file()]
    code_cf = code.casefold()

    exact_matches = [
        p for p in all_files if p.stem.casefold() == code_cf
    ]

    if len(exact_matches) == 1:
        return exact_matches[0].resolve()

    if len(exact_matches) > 1:
        raise FileNotFoundError(
            f"Multiple exact curve files found for {code}: "
            + "; ".join(str(p) for p in exact_matches)
        )

    prefix_matches = [
        p for p in all_files
        if re.match(
            rf"^{re.escape(code_cf)}(?:[_\-. ].*)$",
            p.stem.casefold(),
        )
    ]

    if len(prefix_matches) == 1:
        return prefix_matches[0].resolve()

    if len(prefix_matches) > 1:
        raise FileNotFoundError(
            f"Multiple curve files found for {code}; manual selection required: "
            + "; ".join(str(p) for p in prefix_matches)
        )

    raise FileNotFoundError(
        f"No SAXS curve matched SASBDB_code={code} in {CURVE_DIR}. "
        "Expected a filename such as CODE.dat or CODE_suffix.dat. "
        "If filenames use another convention, provide a curve_file column "
        "or adapt this matching rule."
    )


def as_bool(value, default=False):
    if pd.isna(value):
        return default

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    value = str(value).strip().lower()

    if value in {"true", "1", "yes", "y"}:
        return True

    if value in {"false", "0", "no", "n", ""}:
        return False

    return default


def find_column(df, candidates, required=True):
    normalized = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    if required:
        raise KeyError(
            f"Missing one of {candidates}; columns={list(df.columns)}"
        )

    return None


def load_curve(curve_path):
    curve = read_csv_flexible(curve_path)

    q_col = find_column(
        curve, ["q_A", "q", "Q", "q (A-1)", "q_A^-1"]
    )
    i_col = find_column(
        curve, ["I", "I(Q)", "Iq", "intensity"]
    )
    s_col = find_column(
        curve,
        ["sigma", "Sigma", "error", "uncertainty", "dI"],
        required=False,
    )

    q = pd.to_numeric(curve[q_col], errors="coerce").to_numpy(float)
    intensity = pd.to_numeric(curve[i_col], errors="coerce").to_numpy(float)

    if s_col is None:
        sigma = np.full_like(intensity, np.nan, dtype=float)
    else:
        sigma = pd.to_numeric(
            curve[s_col], errors="coerce"
        ).to_numpy(float)

    valid = np.isfinite(q) & np.isfinite(intensity)
    q = q[valid]
    intensity = intensity[valid]
    sigma = sigma[valid]

    order = np.argsort(q)
    q = q[order]
    intensity = intensity[order]
    sigma = sigma[order]

    _, unique_idx = np.unique(q, return_index=True)
    unique_idx = np.sort(unique_idx)

    return q[unique_idx], intensity[unique_idx], sigma[unique_idx]


# ============================================================
# 4. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    """Calculate prediction R2, Pearson r/r2, MSE, MAE, RMSE and log errors."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[valid]
    yp = yp[valid]

    if len(yt) < 2:
        raise ValueError("Fewer than two valid paired points.")

    residual = yp - yt

    mse = float(np.mean(residual ** 2))
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(mse))

    denom = np.sum((yt - np.mean(yt)) ** 2)
    prediction_r2 = (
        float(1 - np.sum(residual ** 2) / denom)
        if denom > 0 else np.nan
    )

    if np.std(yt) > 0 and np.std(yp) > 0:
        pearson_r = float(np.corrcoef(yt, yp)[0, 1])
        pearson_r2 = float(pearson_r ** 2)
    else:
        pearson_r = np.nan
        pearson_r2 = np.nan

    positive = (yt > 0) & (yp > 0)

    if np.sum(positive) >= 2:
        log_true = np.log10(yt[positive])
        log_pred = np.log10(yp[positive])
        log_resid = log_pred - log_true

        log_rmse = float(np.sqrt(np.mean(log_resid ** 2)))
        log_mae = float(np.mean(np.abs(log_resid)))

    else:
        log_rmse = np.nan
        log_mae = np.nan

    return {
        "n_points": int(len(yt)),
        "Prediction_R2": prediction_r2,
        "Pearson_r": pearson_r,
        "Pearson_r2": pearson_r2,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Log_RMSE": log_rmse,
        "Log_MAE": log_mae,
    }


# ============================================================
# 5. PLOTTING FUNCTIONS
# ============================================================

def save_curve_plot(
        q, i_exp, i_pred, metrics, code, category, scale, out_path
):
    """Save either log-log or linear-linear SAXS curve plot."""
    if scale == "log":
        mask = (q > 0) & (i_exp > 0) & (i_pred > 0)
    else:
        mask = (
                np.isfinite(q)
                & np.isfinite(i_exp)
                & np.isfinite(i_pred)
        )

    if np.sum(mask) < 2:
        return

    fig, ax = plt.subplots(figsize=FIGSIZE)
    # Experimental data: different colors for linear and log plots
    exp_color = COLOR_LOG if scale == "log" else COLOR_LINEAR

    ax.plot(
        q[mask], i_exp[mask], "o",
        ms=3.5, color=exp_color, label="SASBDB data"
    )
    ax.plot(
        q[mask], i_pred[mask], "-",
        lw=1.8, color=COLOR_PRED, label="Best-1 prediction"
    )

    if scale == "log":
        ax.set_xscale("log")
        ax.set_yscale("log")
        suffix = "loglog"
    else:
        suffix = "linear"

    ax.set_title(
        f"{code} | {CATEGORY_NAMES[category]}\n"
        f"Prediction R²={metrics['Prediction_R2']:.3f}, "
        f"MSE={metrics['MSE']:.3g}, MAE={metrics['MAE']:.3g}"
    )

    if scale == "log":
        ax.set_xlabel(r"$\log q$ ($\mathrm{\AA}^{-1}$)")
        ax.set_ylabel((r"$\log I(q)$ (a.u.)"))
    else:
        ax.set_xlabel(r"$q$ ($\mathrm{\AA}^{-1}$)")
        ax.set_ylabel(r"$I(q)$ (a.u.)")
    ax.legend(frameon=False)
    ax.tick_params(which="both", direction="in")

    fig.tight_layout()
    fig.savefig(
        out_path / f"{code}_{suffix}.{SAVE_FORMAT}",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_individual_residual_plot(
        q, residual, code, category, out_path, residual_type="linear"
):
    """Save one-protein residual-vs-q plot in linear or log intensity space."""
    q = np.asarray(q, dtype=float)
    residual = np.asarray(residual, dtype=float)

    valid = (
            np.isfinite(q)
            & (q > 0)
            & np.isfinite(residual)
    )

    if not np.any(valid):
        return

    if residual_type == "log":
        suffix = "log_residual"
        ylabel = (
            r"$\Delta \log_ I(q)$"
        )
        title_prefix = "Log-space residuals"
    else:
        suffix = "linear_residual"
        ylabel = r"$\Delta I(q)$"
        title_prefix = "Linear-space residuals"

    fig, ax = plt.subplots(figsize=RESIDUAL_FIGSIZE)

    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.scatter(
        q[valid],
        residual[valid],
        s=16,
        alpha=0.75,
        color=COLOR_RESIDUAL,
    )

    if residual_type == "linear":
        ax.set_xlim(Q_MIN, Q_MAX)
        ax.set_xlabel(r"$q$ ($\mathrm{\AA}^{-1}$)")
    else:
        ax.set_xscale("log")
        ax.set_xlabel(r"$\log_(q)$ ($\mathrm{\AA}^{-1}$)")

    ax.set_ylim(*RESIDUAL_YLIM)
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"{title_prefix} | {code} | {CATEGORY_NAMES[category]}"
    )
    ax.tick_params(which="both", direction="in")

    fig.tight_layout()
    fig.savefig(
        out_path / f"{code}_{suffix}.{SAVE_FORMAT}",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_category_residual_plot(
        category_residuals, category, out_path, residual_type="linear"
):
    """Save pooled category residual-vs-q plot in linear/log intensity space."""
    if residual_type == "log":
        residual_col = "log10_residual_pred_minus_exp"
        suffix = "pooled_log_residuals"
        ylabel = (
            r"Log residual: "
            r"$\log_{10}(I_{pred})-\log_{10}(I_{exp})$"
        )
        title_prefix = "Log-space residual analysis"
    else:
        residual_col = "residual_pred_minus_exp"
        suffix = "pooled_linear_residuals"
        ylabel = r"$\Delta I(q)$"
        title_prefix = "Linear-space residual analysis"

    tmp = category_residuals[["q_A", residual_col]].copy()
    tmp["q_A"] = pd.to_numeric(tmp["q_A"], errors="coerce")
    tmp[residual_col] = pd.to_numeric(
        tmp[residual_col], errors="coerce"
    )

    tmp = tmp[
        np.isfinite(tmp["q_A"])
        & (tmp["q_A"] > 0)
        & np.isfinite(tmp[residual_col])
        ]

    if tmp.empty:
        return

    fig, ax = plt.subplots(figsize=RESIDUAL_FIGSIZE)

    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.scatter(
        tmp["q_A"],
        tmp[residual_col],
        s=7,
        alpha=0.18,
        color=COLOR_RESIDUAL,
        label="Individual points",
    )

    # Median residual in shared logarithmic q bins
    edges = np.logspace(
        np.log10(Q_MIN),
        np.log10(Q_MAX),
        N_Q_BINS + 1,
    )

    tmp = tmp.copy()
    tmp["q_bin"] = pd.cut(
        tmp["q_A"],
        bins=edges,
        include_lowest=True,
    )

    grouped = tmp.groupby(
        "q_bin", observed=False
    )[residual_col].median()

    centers = []
    medians = []

    for interval, value in grouped.items():
        if pd.notna(value):
            centers.append(
                np.sqrt(interval.left * interval.right)
            )
            medians.append(value)

    if centers:
        ax.plot(
            centers,
            medians,
            color="black",
            marker="o",
            ms=4,
            lw=1.8,
            label="Median residual per q bin",
        )

    ax.set_xscale("log")
    ax.set_ylim(*RESIDUAL_YLIM)
    ax.set_xlabel(r"$q$ ($\mathrm{\AA^{-1}}$)")
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"{title_prefix} | {CATEGORY_NAMES[category]}"
    )
    ax.legend(frameon=False)
    ax.tick_params(which="both", direction="in")

    fig.tight_layout()
    fig.savefig(
        out_path / f"{category}_{suffix}.{SAVE_FORMAT}",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# 6. OUTPUT FOLDERS AND MAIN VALIDATION
# ============================================================

def main():
    if NORMALIZATION is None:
        raise RuntimeError(
            "Set NORMALIZATION after checking original training preprocessing."
        )

    if NORMALIZATION not in {"none", "max", "minmax"}:
        raise ValueError(
            "NORMALIZATION must be 'none', 'max' or 'minmax'."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    overall_dir = OUTPUT_DIR / "00_overall"
    overall_dir.mkdir(exist_ok=True)

    all_metrics = []
    all_residuals = []
    qc_records = []

    for category, filename in CATEGORY_FILES.items():
        category_dir = OUTPUT_DIR / category

        prediction_dir = category_dir / "01_predictions"
        residual_dir = category_dir / "02_residuals"
        figure_dir = category_dir / "03_figures"
        metrics_dir = category_dir / "04_metrics"

        for folder in [
            prediction_dir,
            residual_dir,
            figure_dir,
            metrics_dir,
        ]:
            folder.mkdir(parents=True, exist_ok=True)

        category_count = 0
        category_formula_tables = []

        metadata_path = METADATA_DIR / filename

        if not metadata_path.exists():
            warnings.warn(f"Metadata file missing: {metadata_path}")
            continue

        meta = read_csv_flexible(metadata_path)
        meta = normalize_metadata_columns(meta)

        required = [
            "SASBDB_code",
            "Rg_A",
            "Dmax_A",
            "MW_experimental_kDa",
        ]

        missing = [
            col for col in required if col not in meta.columns
        ]

        if missing:
            raise KeyError(
                f"{filename} missing columns: {missing}. "
                f"Actual columns: {meta.columns.tolist()}"
            )

        print(f"\nProcessing {filename}: {len(meta)} records")

        for _, row in meta.iterrows():
            code = str(row["SASBDB_code"]).strip()

            qc = {
                "category": category,
                "source_file": filename,
                "SASBDB_code": code,
                "status": "pending",
                "reason": "",
            }

            try:
                if EXCLUDE_DUPLICATE_CURVES and as_bool(
                        row.get("is_duplicate_curve", False),
                        False,
                ):
                    raise ValueError("Flagged as duplicate curve.")

                if REQUIRE_MW_AVAILABLE and not as_bool(
                        row.get("MW_experimental_available", True),
                        True,
                ):
                    raise ValueError("Experimental MW unavailable.")

                if REQUIRE_GUINIER_CONSISTENT and not as_bool(
                        row.get("guinier_consistent", False),
                        False,
                ):
                    raise ValueError(
                        "Guinier consistency requirement failed."
                    )

                mw = float(row["MW_experimental_kDa"])
                dmax = float(row["Dmax_A"])
                rg = float(row["Rg_A"])

                if (
                        not np.all(np.isfinite([mw, dmax, rg]))
                        or min(mw, dmax, rg) <= 0
                ):
                    raise ValueError(
                        "Invalid or non-positive MW, Dmax or Rg."
                    )

                curve_file_value = row.get("curve_file", None)

                curve_path = resolve_curve_path(
                    curve_file_value,
                    code,
                    metadata_path,
                )

                q, i_raw, sigma_raw = load_curve(curve_path)

                # Restrict evaluation and normalization to the selected q range.
                qmask = (
                        (q >= Q_MIN)
                        & (q <= Q_MAX)
                        & (q > 0)
                )

                q_eval = q[qmask]
                i_raw_eval = i_raw[qmask]
                sigma_eval = sigma_raw[qmask]

                if len(q_eval) < 3:
                    raise ValueError(
                        f"Insufficient q points in [{Q_MIN}, {Q_MAX}]."
                    )

                i_exp, sigma = normalize_experimental_intensity(
                    i_raw_eval,
                    sigma_eval,
                )

                i_pred = np.asarray(
                    best1_formula(mw, dmax, rg, q_eval),
                    dtype=float,
                )

                if i_pred.ndim == 0:
                    i_pred = np.full_like(
                        q_eval, float(i_pred)
                    )

                if len(i_pred) != len(q_eval):
                    raise ValueError(
                        "Formula output length mismatch."
                    )

                finite = (
                        np.isfinite(i_exp)
                        & np.isfinite(i_pred)
                        & np.isfinite(q_eval)
                )

                q_eval = q_eval[finite]
                i_exp = i_exp[finite]
                i_pred = i_pred[finite]
                sigma = sigma[finite]

                if len(q_eval) < 3:
                    raise ValueError(
                        "Too few finite paired prediction points."
                    )

                metrics = calculate_metrics(i_exp, i_pred)
                residual = i_pred - i_exp

                # Predict over the complete measured q range.
                i_pred_all_norm = np.asarray(
                    best1_formula(mw, dmax, rg, q),
                    dtype=float,
                )

                if i_pred_all_norm.ndim == 0:
                    i_pred_all_norm = np.full_like(
                        q, float(i_pred_all_norm)
                    )

                # Inverse normalization uses the same q-window reference
                # values as the evaluation normalization above.
                i_pred_all = inverse_normalize_prediction(
                    i_pred_all_norm,
                    i_raw_eval,
                )

                # Replace invalid formula outputs with NaN for safe CSV export.
                i_pred_all[~np.isfinite(i_pred_all)] = np.nan

                # Complete per-protein prediction table.
                df_formula = pd.DataFrame({
                    "SASBDB_code": code,
                    "q": q,
                    "I(Q)": i_raw,
                    "Error": sigma_raw,
                    "MW": mw,
                    "dmax": dmax,
                    "Rg": rg,
                    "pre_I(Q)": i_pred_all,
                })

                category_formula_tables.append(df_formula)

                # Log residuals are only defined for positive intensities.
                positive = (i_exp > 0) & (i_pred > 0)

                log_residual = np.full(
                    len(q_eval), np.nan, dtype=float
                )

                log_residual[positive] = (
                        np.log10(i_pred[positive])
                        - np.log10(i_exp[positive])
                )

                relative_residual = np.full(
                    len(q_eval), np.nan, dtype=float
                )

                nonzero = i_exp != 0
                relative_residual[nonzero] = (
                        residual[nonzero] / i_exp[nonzero]
                )

                in_domain = (
                        1.251 <= mw <= 198.8
                        and 17.65 <= dmax <= 321.4
                        and 6.576 <= rg <= 88.1
                )

                metric_row = {
                    "category": category,
                    "category_name": CATEGORY_NAMES[category],
                    "source_file": filename,
                    "SASBDB_code": code,
                    "protein_name": row.get("protein_name", ""),
                    "protein_key": row.get("protein_key", ""),
                    "MW_experimental_kDa": mw,
                    "Rg_A": rg,
                    "Dmax_A": dmax,
                    "in_training_domain": in_domain,
                    **metrics,
                    "status": "success",
                }

                all_metrics.append(metric_row)
                category_count += 1

                residual_df = pd.DataFrame({
                    "category": category,
                    "SASBDB_code": code,
                    "protein_name": row.get("protein_name", ""),
                    "q_A": q_eval,
                    "I_experimental_processed": i_exp,
                    "I_predicted": i_pred,
                    "sigma_processed": sigma,
                    "residual_pred_minus_exp": residual,
                    "relative_residual": relative_residual,
                    "log10_residual_pred_minus_exp": log_residual,
                })

                all_residuals.append(residual_df)

                residual_df.to_csv(
                    residual_dir / f"{code}_residuals.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                pd.DataFrame([metric_row]).to_csv(
                    metrics_dir / f"{code}_metrics.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                if PLOT_EACH_CURVE:
                    save_curve_plot(
                        q_eval, i_exp, i_pred, metrics,
                        code, category, "log", figure_dir,
                    )

                    save_curve_plot(
                        q_eval, i_exp, i_pred, metrics,
                        code, category, "linear", figure_dir,
                    )

                    save_individual_residual_plot(
                        q_eval,
                        residual,
                        code,
                        category,
                        figure_dir,
                        residual_type="linear",
                    )

                    save_individual_residual_plot(
                        q_eval,
                        log_residual,
                        code,
                        category,
                        figure_dir,
                        residual_type="log",
                    )

                qc["status"] = "success"
                qc["reason"] = ""

            except Exception as exc:
                qc["status"] = "excluded_or_failed"
                qc["reason"] = str(exc)
                print(f"  [SKIP] {code}: {exc}")

            qc_records.append(qc)

        print(
            f"\nCategory {CATEGORY_NAMES[category]}: "
            f"{category_count} successful proteins"
        )

        # Save category-level complete predicted-I(Q) master table.
        if category_formula_tables:
            df_category_formula = pd.concat(
                category_formula_tables,
                ignore_index=True,
            )

            output_file = (
                    prediction_dir
                    / "yuanshi_merged_dataset_with_predicted_IQ.csv"
            )

            df_category_formula.to_csv(
                output_file,
                index=False,
                encoding="utf-8-sig",
            )

            print(
                f"[Saved complete prediction table] "
                f"{CATEGORY_NAMES[category]}"
            )
            print("Rows:", len(df_category_formula))
            print("Proteins:", category_count)
            print("File:", output_file)
        else:
            print(
                f"[Warning] No prediction table generated for {category}"
            )

    # ========================================================
    # 7. MASTER TABLES AND CATEGORY-LEVEL MEAN METRICS
    # ========================================================

    pd.DataFrame(qc_records).to_csv(
        overall_dir / "quality_control_log.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if not all_metrics:
        raise RuntimeError(
            "No successful predictions. Check paths, formula and settings."
        )

    metrics_df = pd.DataFrame(all_metrics)
    residuals_df = pd.concat(
        all_residuals,
        ignore_index=True,
    )

    metrics_df.to_csv(
        overall_dir / "all_protein_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    residuals_df.to_csv(
        overall_dir / "all_residuals.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Mean metrics are calculated across proteins (one metric record per
    # protein), not by pooling every q-point across the entire category.
    metric_columns = [
        "Prediction_R2",
        "Pearson_r",
        "Pearson_r2",
        "MSE",
        "RMSE",
        "MAE",
        "Log_RMSE",
        "Log_MAE",
    ]

    summary = (
        metrics_df.groupby(
            ["category", "category_name"],
            as_index=False,
        )
        .agg(
            n_proteins=("SASBDB_code", "nunique"),
            **{
                f"mean_{col}": (col, "mean")
                for col in metric_columns
            },
            **{
                f"median_{col}": (col, "median")
                for col in metric_columns
            },
            n_in_training_domain=("in_training_domain", "sum"),
        )
    )

    summary.to_csv(
        overall_dir / "three_category_mean_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Save each category's metrics and pooled residual plot/table.
    for category in CATEGORY_FILES:
        cat_metrics = metrics_df[
            metrics_df["category"] == category
            ].copy()

        cat_residuals = residuals_df[
            residuals_df["category"] == category
            ].copy()

        cat_dir = OUTPUT_DIR / category

        cat_metrics.to_csv(
            cat_dir / "04_metrics" / "protein_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )

        cat_residuals.to_csv(
            cat_dir / "02_residuals" / "all_protein_residuals.csv",
            index=False,
            encoding="utf-8-sig",
        )

        if not cat_residuals.empty:
            save_category_residual_plot(
                cat_residuals,
                category,
                cat_dir / "03_figures",
                residual_type="linear",
            )

            save_category_residual_plot(
                cat_residuals,
                category,
                cat_dir / "03_figures",
                residual_type="log",
            )

    # ========================================================
    # 8. RESIDUAL SUMMARY BY q REGION
    # ========================================================

    q_edges = np.logspace(
        np.log10(Q_MIN),
        np.log10(Q_MAX),
        N_Q_BINS + 1,
    )

    residuals_df["q_bin"] = pd.cut(
        residuals_df["q_A"],
        bins=q_edges,
        include_lowest=True,
    )

    q_summary = (
        residuals_df.groupby(
            ["category", "q_bin"],
            observed=False,
        )
        .agg(
            n=("residual_pred_minus_exp", "count"),
            mean_residual=("residual_pred_minus_exp", "mean"),
            median_residual=("residual_pred_minus_exp", "median"),
            sd_residual=("residual_pred_minus_exp", "std"),
            mean_absolute_residual=(
                "residual_pred_minus_exp",
                lambda x: np.mean(np.abs(x)),
            ),
        )
        .reset_index()
    )

    q_summary.to_csv(
        overall_dir / "residual_summary_by_q_region.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # 9. SUMMARY REPORT
    # ========================================================

    report = [
        "SASBDB Best-1 three-category independent validation",
        f"Normalization: {NORMALIZATION}",
        f"q range: {Q_MIN} to {Q_MAX} Å^-1",
        "Category mapping:",
        "Globular Proteins = globular_30.csv",
        "Disordered/Flexible Proteins = "
        "high_confidence_disordered_flexible_100.csv",
        "Complex Assemblies = "
        "high_confidence_complex_assemblie_100.csv",
        "Only high-confidence entries were included.",
        "",
        "Metrics are calculated for each protein first; category means are",
        "unweighted averages across successfully evaluated proteins.",
        "Pearson_r2 is the square of the Pearson correlation coefficient.",
        "Prediction_R2 is the conventional 1 - SSE/SST metric; "
        "they are not interchangeable.",
        "",
        summary.to_string(index=False),
        "",
        f"Successful protein records: {len(metrics_df)}",
        f"Unique SASBDB codes: {metrics_df['SASBDB_code'].nunique()}",
    ]

    (overall_dir / "validation_summary.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("VALIDATION FINISHED")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")
    print(summary.to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
