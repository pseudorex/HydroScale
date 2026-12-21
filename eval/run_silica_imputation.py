"""
Random Forest Silica (SiO2) Estimation Runner (Step 3):
- Audits measured SiO2 availability and excluded anomalies (Karnataka 2019 batch, >150 mg/L spikes)
- Benchmarks Chem-Only vs. Chem+Spatial RF-SiO2 across Random 5-Fold, Spatial Block 5-Fold,
  and Leave-State-Group 5-Fold CV
- Imputes missing/corrupted SiO2 values with `is_silica_estimated` flags for both +/-10% and +/-5% CBE datasets
- Emits report in reports/cgwb_silica_imputation_report.md
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import PROCESSED_DATA_DIR, REPORTS_DIR  # noqa: E402
from app.services.qa.rf_silica import (  # noqa: E402
    SilicaRandomForestImputer,
    evaluate_silica_rf_cv,
    identify_corrupted_silica_batch,
    identify_preservable_measured_silica,
    identify_valid_silica_training_mask,
)

IN_QA_10 = PROCESSED_DATA_DIR / "cgwb_2019_2024_qa_10pct.parquet"
IN_QA_5 = PROCESSED_DATA_DIR / "cgwb_2019_2024_qa_5pct.parquet"
OUT_QA_10_SIO2 = PROCESSED_DATA_DIR / "cgwb_2019_2024_qa_10pct_sio2.parquet"
OUT_QA_5_SIO2 = PROCESSED_DATA_DIR / "cgwb_2019_2024_qa_5pct_sio2.parquet"
OUT_REPORT = REPORTS_DIR / "cgwb_silica_imputation_report.md"


def run_silica_imputation() -> None:
    start_time = time.time()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cbe_10pct_df = pd.read_parquet(IN_QA_10)
    cbe_5pct_df = pd.read_parquet(IN_QA_5)

    # Audit measured silica pool on primary (+/-10% CBE) dataset
    sio2_non_null_mask = cbe_10pct_df["sio2"].notna()
    corrupted_batch_mask = identify_corrupted_silica_batch(cbe_10pct_df)
    spike_gt_150_mask = sio2_non_null_mask & (cbe_10pct_df["sio2"] > 150.0)
    valid_zero_mask = sio2_non_null_mask & (cbe_10pct_df["sio2"] == 0.0) & (~corrupted_batch_mask)
    preservable_mask = identify_preservable_measured_silica(cbe_10pct_df)
    training_mask_10pct = identify_valid_silica_training_mask(cbe_10pct_df)

    # Cross-validation ablation: Chem-Only vs Chem+LatLon on +/-10% CBE pool
    cv_chem_only = evaluate_silica_rf_cv(
        cbe_10pct_df,
        include_spatial=False,
        n_splits=5,
        n_spatial_blocks=25,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )
    cv_chem_spatial = evaluate_silica_rf_cv(
        cbe_10pct_df,
        include_spatial=True,
        n_splits=5,
        n_spatial_blocks=25,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )

    # Also check strict +/-5% CBE pool under Spatial CV
    cv_5pct_spatial = evaluate_silica_rf_cv(
        cbe_5pct_df,
        include_spatial=True,
        n_splits=5,
        n_spatial_blocks=25,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )

    # Fit final imputer per CBE tier (no cross-tier leakage)
    imputer_10pct = SilicaRandomForestImputer(
        include_spatial=True,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )
    cbe_10pct_imputed_df = imputer_10pct.fit_transform(cbe_10pct_df, overwrite_corrupted=True)
    cbe_10pct_imputed_df.to_parquet(OUT_QA_10_SIO2, index=False)

    imputer_5pct = SilicaRandomForestImputer(
        include_spatial=True,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )
    cbe_5pct_imputed_df = imputer_5pct.fit_transform(cbe_5pct_df, overwrite_corrupted=True)
    cbe_5pct_imputed_df.to_parquet(OUT_QA_5_SIO2, index=False)

    feature_importances = imputer_10pct.feature_importances()

    # Build Markdown report
    report_lines: list[str] = []
    report_lines.append("# CGWB 2019–2024 Random Forest Silica ($\\text{SiO}_2$) Imputation Report\n")
    report_lines.append(
        f"- **Output (`|CBE| <= 10%`):** `{OUT_QA_10_SIO2}` (`{len(cbe_10pct_imputed_df):,}` rows, zero missing `sio2`)"
    )
    report_lines.append(
        f"- **Output (`|CBE| <= 5%` clean):** `{OUT_QA_5_SIO2}` (`{len(cbe_5pct_imputed_df):,}` rows, zero missing `sio2`)"
    )
    report_lines.append(
        "- **Notes:** Pre-step-9 baseline uses hydrochemistry + coordinates (`latitude`, `longitude`); "
        "`SilicaRandomForestImputer` accepts `geology_cols` for Step 9 GSI lithology integration."
    )
    report_lines.append("")

    report_lines.append("## 1. Measured $\\text{SiO}_2$ Audit (`|CBE| <= 10%` Pool)\n")
    report_lines.append("| Category | Count | % of Pool (`70,035`) |")
    report_lines.append("|---|---:|---:|")
    audit_rows = [
        ("Raw non-null `sio2` rows", int(sio2_non_null_mask.sum())),
        ("Missing `sio2` rows", int((~sio2_non_null_mask).sum())),
        ("Corrupted batch excluded & re-estimated (`Karnataka 2019`)", int((sio2_non_null_mask & corrupted_batch_mask).sum())),
        ("Extreme spikes excluded & re-estimated (`sio2 > 150 mg/L`)", int(spike_gt_150_mask.sum())),
        ("Preserved valid zero/BDL `sio2` (e.g. West Bengal 2024)", int(valid_zero_mask.sum())),
        ("Preserved measured `sio2` (`is_silica_estimated = False`)", int(preservable_mask.sum())),
        ("RF-estimated `sio2` (`is_silica_estimated = True`)", int(cbe_10pct_imputed_df["is_silica_estimated"].sum())),
        ("Clean positive inlier training pool (`RF-SiO2`)", int(training_mask_10pct.sum())),
    ]
    total_rows = len(cbe_10pct_df)
    for category_label, category_count in audit_rows:
        report_lines.append(f"| {category_label} | {category_count:,} | {100.0 * category_count / total_rows:.2f}% |")
    report_lines.append("")

    report_lines.append("## 2. Out-of-Fold Cross-Validation Benchmarks\n")
    report_lines.append("| Model Variant | Dataset | CV Scheme | OOF RMSE (mg/L) | OOF MAE (mg/L) | OOF $R^2$ |")
    report_lines.append("|---|---|---|---:|---:|---:|")
    scheme_labels = {
        "random_5fold": "Random 5-Fold",
        "spatial_block_5fold": "Spatial Block 5-Fold (25 clusters)",
        "leave_state_group_5fold": "Leave-State-Group 5-Fold",
    }
    for model_label, cbe_label, cv_results in [
        ("Chem-Only RF", "`|CBE| <= 10%`", cv_chem_only),
        ("Chem + Lat/Lon RF", "`|CBE| <= 10%`", cv_chem_spatial),
        ("Chem + Lat/Lon RF", "`|CBE| <= 5%`", cv_5pct_spatial),
    ]:
        for scheme_key, scheme_metrics in cv_results["schemes"].items():
            report_lines.append(
                f"| {model_label} | {cbe_label} | {scheme_labels.get(scheme_key, scheme_key)} | "
                f"{scheme_metrics['oof_rmse']:.3f} | {scheme_metrics['oof_mae']:.3f} | {scheme_metrics['oof_r2']:.3f} |"
            )
    report_lines.append("")

    report_lines.append("## 3. Top 10 Feature Importances (`Chem + Lat/Lon RF`, `|CBE| <= 10%`)\n")
    report_lines.append("| Rank | Feature | Importance |")
    report_lines.append("|---:|---|---:|")
    for rank, (feature_name, importance) in enumerate(feature_importances.head(10).items(), start=1):
        report_lines.append(f"| {rank} | `{feature_name}` | {importance:.4f} |")
    report_lines.append("")

    report_lines.append("## 4. Post-Imputation $\\text{SiO}_2$ Summary Across Key Data Center Hub States\n")
    hub_states = [
        "Maharashtra",
        "Tamil Nadu",
        "Karnataka",
        "Telangana",
        "Uttar Pradesh",
        "Haryana",
        "Delhi",
        "Gujarat",
        "West Bengal",
        "Madhya Pradesh",
    ]
    report_lines.append(
        "| State | Total Rows | Measured Rows | Estimated Rows | Median Measured (mg/L) | Median Estimated (mg/L) | Overall Median (mg/L) |"
    )
    report_lines.append("|---|---:|---:|---:|---:|---:|---:|")
    clean_imputed_df = cbe_10pct_imputed_df[~cbe_10pct_imputed_df["is_outlier_iforest"]]
    for state_name in hub_states:
        state_subset_df = clean_imputed_df[clean_imputed_df["state_norm"] == state_name]
        if state_subset_df.empty:
            continue
        measured_series = state_subset_df.loc[~state_subset_df["is_silica_estimated"], "sio2"]
        estimated_series = state_subset_df.loc[state_subset_df["is_silica_estimated"], "sio2"]
        median_measured_str = f"{measured_series.median():.2f}" if not measured_series.empty else "—"
        median_estimated_str = f"{estimated_series.median():.2f}" if not estimated_series.empty else "—"
        report_lines.append(
            f"| {state_name} | {len(state_subset_df):,} | {len(measured_series):,} | {len(estimated_series):,} | "
            f"{median_measured_str} | {median_estimated_str} | {state_subset_df['sio2'].median():.2f} |"
        )
    report_lines.append("")
    report_lines.append(f"_Completed in {time.time() - start_time:.1f}s._")

    OUT_REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {OUT_QA_10_SIO2}")
    print(f"Wrote {OUT_QA_5_SIO2}")
    print(f"Wrote {OUT_REPORT} in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    run_silica_imputation()
