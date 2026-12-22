"""
Compositional Log-Ratio (ILR / CLR) Runner & Ablation Benchmark (Step 5):
- Applies post-BDL 0.5 * DL zero guard + closure + CLR (8) + ILR (7) transforms
- Saves transformed datasets for +/-10% and +/-5% CBE clean pools
- Benchmarks raw ions vs. closed proportions vs. log1p vs. CLR vs. ILR on:
  1. Matrix rank & condition number (collinearity / closure distortion)
  2. K-Means clustering quality (Silhouette, Davies-Bouldin) & bootstrap ARI stability
  3. 5-Fold Ridge regression predicting pH from ion composition
- Emits report in reports/cgwb_ilr_clr_ablation_report.md
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import PROCESSED_DATA_DIR, REPORTS_DIR  # noqa: E402
from app.services.chemistry.ilr_clr import (  # noqa: E402
    COMPOSITIONAL_IONS,
    apply_closure,
    compute_clr_array,
    compute_ilr_array,
    compute_ilr_clr_columns,
    prepare_positive_ion_matrix,
)

IN_CLEAN_10 = PROCESSED_DATA_DIR / "cgwb_2019_2024_clean_10pct_matched.parquet"
IN_CLEAN_5 = PROCESSED_DATA_DIR / "cgwb_2019_2024_qa_5pct_sio2.parquet"
OUT_ILR_10 = PROCESSED_DATA_DIR / "cgwb_2019_2024_clean_10pct_ilr_clr.parquet"
OUT_ILR_5 = PROCESSED_DATA_DIR / "cgwb_2019_2024_clean_5pct_ilr_clr.parquet"
OUT_REPORT = REPORTS_DIR / "cgwb_ilr_clr_ablation_report.md"


def _evaluate_representation(
    feature_matrix: np.ndarray,
    ph_values: np.ndarray,
    subsample_indices: np.ndarray,
    random_state: int = 42,
) -> dict[str, float]:
    """Compute rank/conditioning, clustering metrics, bootstrap ARI, and 5-fold pH Ridge metrics."""
    cov_matrix = np.cov(feature_matrix, rowvar=False)
    singular_values = np.linalg.svd(cov_matrix, compute_uv=False)
    effective_rank = int(np.sum(singular_values > 1e-10))
    condition_number = (
        float(singular_values[0] / singular_values[-1]) if singular_values[-1] > 1e-12 else float("inf")
    )

    # K-Means clustering on deterministic 12,000-sample subset for Silhouette/DB/ARI speed
    cluster_sample = feature_matrix[subsample_indices]
    kmeans_full = KMeans(n_clusters=5, random_state=random_state, n_init=10)
    full_labels = kmeans_full.fit_predict(cluster_sample)
    sil_score = float(silhouette_score(cluster_sample, full_labels))
    db_score = float(davies_bouldin_score(cluster_sample, full_labels))
    ch_score = float(calinski_harabasz_score(cluster_sample, full_labels))

    # Subsample stability (ARI across 5 random 80% subsamples compared against reference labels)
    rng = np.random.default_rng(random_state)
    ari_scores: list[float] = []
    sample_size = len(cluster_sample)
    boot_size = int(0.8 * sample_size)
    for seed_offset in range(5):
        boot_idx = rng.choice(sample_size, size=boot_size, replace=False)
        boot_labels = KMeans(n_clusters=5, random_state=random_state + seed_offset + 1, n_init=10).fit_predict(
            cluster_sample[boot_idx]
        )
        ari_scores.append(float(adjusted_rand_score(full_labels[boot_idx], boot_labels)))

    # 5-Fold Ridge regression predicting pH strictly inside folds
    kfold = KFold(n_splits=5, shuffle=True, random_state=random_state)
    oof_preds = np.zeros(len(ph_values), dtype=float)
    for train_idx, test_idx in kfold.split(feature_matrix):
        ridge = Ridge(alpha=1.0)
        ridge.fit(feature_matrix[train_idx], ph_values[train_idx])
        oof_preds[test_idx] = ridge.predict(feature_matrix[test_idx])

    return {
        "dim": int(feature_matrix.shape[1]),
        "effective_rank": effective_rank,
        "condition_number": condition_number,
        "silhouette_k5": sil_score,
        "davies_bouldin_k5": db_score,
        "calinski_harabasz_k5": ch_score,
        "stability_ari_k5": float(np.mean(ari_scores)),
        "ph_ridge_rmse": float(root_mean_squared_error(ph_values, oof_preds)),
        "ph_ridge_r2": float(r2_score(ph_values, oof_preds)),
    }


def run_ilr_clr_pipeline() -> None:
    start_time = time.time()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    clean_10pct_df = pd.read_parquet(IN_CLEAN_10)
    clean_5pct_df = pd.read_parquet(IN_CLEAN_5)

    # 1. Compute CLR (8) and ILR (7) columns on meq/L basis
    transformed_10pct_df, zero_counts_10pct = compute_ilr_clr_columns(
        clean_10pct_df,
        ions=COMPOSITIONAL_IONS,
        unit_basis="meq_l",
        include_closure=False,
    )
    transformed_5pct_df, _ = compute_ilr_clr_columns(
        clean_5pct_df,
        ions=COMPOSITIONAL_IONS,
        unit_basis="meq_l",
        include_closure=False,
    )

    # Mathematical sanity checks on full dataset
    clr_cols = [f"clr_{ion_name}" for ion_name in COMPOSITIONAL_IONS]
    ilr_cols = [f"ilr_{coord_idx}" for coord_idx in range(1, len(COMPOSITIONAL_IONS))]
    clr_matrix = transformed_10pct_df[clr_cols].to_numpy(dtype=float)
    ilr_matrix = transformed_10pct_df[ilr_cols].to_numpy(dtype=float)

    max_clr_row_sum_err = float(np.max(np.abs(clr_matrix.sum(axis=1))))
    max_isometry_norm_err = float(
        np.max(np.abs(np.linalg.norm(ilr_matrix, axis=1) - np.linalg.norm(clr_matrix, axis=1)))
    )

    transformed_10pct_df.to_parquet(OUT_ILR_10, index=False)
    transformed_5pct_df.to_parquet(OUT_ILR_5, index=False)

    # 2. Ablation comparison: Raw vs. Closed Proportions vs. Log1p vs. CLR vs. ILR
    positive_meq_matrix, _ = prepare_positive_ion_matrix(
        clean_10pct_df, ions=COMPOSITIONAL_IONS, unit_basis="meq_l"
    )
    raw_mg_matrix = clean_10pct_df[list(COMPOSITIONAL_IONS)].to_numpy(dtype=float)
    closed_meq_matrix = apply_closure(positive_meq_matrix)

    representations: dict[str, np.ndarray] = {
        "Raw Ions (mg/L, Z-scored)": StandardScaler().fit_transform(raw_mg_matrix),
        "Closed Proportions (meq/L)": closed_meq_matrix,
        "Log1p Ions (mg/L, Z-scored)": StandardScaler().fit_transform(np.log1p(np.clip(raw_mg_matrix, 0.0, None))),
        "CLR (meq/L, D=8)": clr_matrix,
        "ILR (meq/L, D-1=7)": ilr_matrix,
        "ILR Standardized (meq/L, D-1=7)": StandardScaler().fit_transform(ilr_matrix),
    }

    rng = np.random.default_rng(42)
    subsample_indices = np.sort(rng.choice(len(clean_10pct_df), size=min(12000, len(clean_10pct_df)), replace=False))
    ph_values = clean_10pct_df["ph"].to_numpy(dtype=float)

    ablation_rows: list[dict[str, object]] = []
    for rep_name, feature_matrix in representations.items():
        metrics = _evaluate_representation(feature_matrix, ph_values, subsample_indices, random_state=42)
        ablation_rows.append({"representation": rep_name, **metrics})

    # 3. Also compare mg/L vs. meq/L ILR basis
    positive_mg_matrix, _ = prepare_positive_ion_matrix(
        clean_10pct_df, ions=COMPOSITIONAL_IONS, unit_basis="mg_l"
    )
    ilr_mg_metrics = _evaluate_representation(
        compute_ilr_array(positive_mg_matrix), ph_values, subsample_indices, random_state=42
    )
    ablation_rows.append({"representation": "ILR (mg/L, D-1=7)", **ilr_mg_metrics})

    # Build Markdown Report
    report_lines: list[str] = []
    report_lines.append("# CGWB 2019–2024 Compositional Log-Ratio (`ILR` / `CLR`) & Ablation Report\n")
    report_lines.append(f"- **Output (`|CBE| <= 10%` clean):** `{OUT_ILR_10}` (`{len(transformed_10pct_df):,}` rows)")
    report_lines.append(f"- **Output (`|CBE| <= 5%` clean):** `{OUT_ILR_5}` (`{len(transformed_5pct_df):,}` rows)")
    report_lines.append(f"- **Compositional Ions ($D=8$):** `{', '.join(COMPOSITIONAL_IONS)}` (`meq/L` basis)")
    report_lines.append(f"- **Max `|sum(CLR)|` numerical error:** `{max_clr_row_sum_err:.2e}`")
    report_lines.append(f"- **Max `| ||ILR||_2 - ||CLR||_2 |` isometry error:** `{max_isometry_norm_err:.2e}`")
    report_lines.append("")

    report_lines.append("## 1. Zero / Non-Positive Replacement (`0.5 × DL`) Before Log-Ratio Transform\n")
    report_lines.append("| Ion | Zero / Non-Positive Rows Guarded | % of Clean Pool (`69,334`) |")
    report_lines.append("|---|---:|---:|")
    total_rows = len(clean_10pct_df)
    for ion_name, zero_count in zero_counts_10pct.items():
        report_lines.append(f"| `{ion_name}` | {zero_count:,} | {100.0 * zero_count / total_rows:.2f}% |")
    report_lines.append("")

    report_lines.append("## 2. Ablation: With vs. Without Compositional Log-Ratio Transforms (`K-Means k=5` & `5-Fold Ridge pH`)\n")
    report_lines.append(
        "| Feature Representation | Dims | Eff. Rank | Cond. Number | Silhouette (`k=5`) ↑ | "
        "Davies–Bouldin ↓ | Bootstrap ARI ↑ | Ridge pH RMSE ↓ | Ridge pH $R^2$ ↑ |"
    )
    report_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in ablation_rows:
        cond_str = "∞ (singular)" if np.isinf(row["condition_number"]) else f"{row['condition_number']:.2f}"
        report_lines.append(
            f"| {row['representation']} | {row['dim']} | {row['effective_rank']} | {cond_str} | "
            f"{row['silhouette_k5']:.4f} | {row['davies_bouldin_k5']:.4f} | {row['stability_ari_k5']:.4f} | "
            f"{row['ph_ridge_rmse']:.4f} | {row['ph_ridge_r2']:.4f} |"
        )
    report_lines.append("")

    report_lines.append("## 3. Summary Statistics of `ILR` Coordinates (`meq/L`, `n = 69,334`)\n")
    report_lines.append("| Coordinate | Mean | Std | Median | P05 | P95 |")
    report_lines.append("|---|---:|---:|---:|---:|---:|")
    for col_name in ilr_cols:
        series = transformed_10pct_df[col_name]
        report_lines.append(
            f"| `{col_name}` | {series.mean():+.3f} | {series.std():.3f} | "
            f"{series.median():+.3f} | {series.quantile(0.05):+.3f} | {series.quantile(0.95):+.3f} |"
        )
    report_lines.append("")
    report_lines.append(f"_Completed in {time.time() - start_time:.1f}s._")

    OUT_REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {OUT_ILR_10}")
    print(f"Wrote {OUT_ILR_5}")
    print(f"Wrote {OUT_REPORT} in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    run_ilr_clr_pipeline()
