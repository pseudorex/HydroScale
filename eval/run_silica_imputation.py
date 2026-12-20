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
    t0 = time.time()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_10 = pd.read_parquet(IN_QA_10)
    df_5 = pd.read_parquet(IN_QA_5)

    # Audit measured silica pool on primary (+/-10% CBE) dataset
    sio2_non_null = df_10["sio2"].notna()
    corrupted_batch = identify_corrupted_silica_batch(df_10)
    spike_gt_150 = sio2_non_null & (df_10["sio2"] > 150.0)
    zero_values = sio2_non_null & (df_10["sio2"] == 0.0) & (~corrupted_batch)
    preservable_mask = identify_preservable_measured_silica(df_10)
    train_mask_10 = identify_valid_silica_training_mask(df_10)

    # Cross-validation ablation: Chem-Only vs Chem+LatLon on +/-10% CBE pool
    cv_chem = evaluate_silica_rf_cv(
        df_10,
        include_spatial=False,
        n_splits=5,
        n_spatial_blocks=25,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )
    cv_spatial = evaluate_silica_rf_cv(
        df_10,
        include_spatial=True,
        n_splits=5,
        n_spatial_blocks=25,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )

    # Also check strict +/-5% CBE pool under Spatial CV
    cv_5pct_spatial = evaluate_silica_rf_cv(
        df_5,
        include_spatial=True,
        n_splits=5,
        n_spatial_blocks=25,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )

    # Fit final imputer per CBE tier (no cross-tier leakage)
    imputer_10 = SilicaRandomForestImputer(
        include_spatial=True,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )
    df_10_out = imputer_10.fit_transform(df_10, overwrite_corrupted=True)
    df_10_out.to_parquet(OUT_QA_10_SIO2, index=False)

    imputer_5 = SilicaRandomForestImputer(
        include_spatial=True,
        n_estimators=200,
        min_samples_leaf=5,
        random_state=42,
    )
    df_5_out = imputer_5.fit_transform(df_5, overwrite_corrupted=True)
    df_5_out.to_parquet(OUT_QA_5_SIO2, index=False)

    importances = imputer_10.feature_importances()

    # Build Markdown report
    lines: list[str] = []
    lines.append("# CGWB 2019–2024 Random Forest Silica ($\\text{SiO}_2$) Imputation Report\n")
    lines.append(f"- **Output (`|CBE| <= 10%`):** `{OUT_QA_10_SIO2}` (`{len(df_10_out):,}` rows, zero missing `sio2`)")
    lines.append(f"- **Output (`|CBE| <= 5%` clean):** `{OUT_QA_5_SIO2}` (`{len(df_5_out):,}` rows, zero missing `sio2`)")
    lines.append(f"- **Notes:** Pre-step-9 baseline uses hydrochemistry + coordinates (`latitude`, `longitude`); `SilicaRandomForestImputer` accepts `geology_cols` for Step 9 GSI lithology integration.")
    lines.append("")

    lines.append("## 1. Measured $\\text{SiO}_2$ Audit (`|CBE| <= 10%` Pool)\n")
    lines.append("| Category | Count | % of Pool (`70,035`) |")
    lines.append("|---|---:|---:|")
    audit_rows = [
        ("Raw non-null `sio2` rows", int(sio2_non_null.sum())),
        ("Missing `sio2` rows", int((~sio2_non_null).sum())),
        ("Corrupted batch excluded & re-estimated (`Karnataka 2019`)", int((sio2_non_null & corrupted_batch).sum())),
        ("Extreme spikes excluded & re-estimated (`sio2 > 150 mg/L`)", int(spike_gt_150.sum())),
        ("Preserved valid zero/BDL `sio2` (e.g. West Bengal 2024)", int(zero_values.sum())),
        ("Preserved measured `sio2` (`is_silica_estimated = False`)", int(preservable_mask.sum())),
        ("RF-estimated `sio2` (`is_silica_estimated = True`)", int(df_10_out["is_silica_estimated"].sum())),
        ("Clean positive inlier training pool (`RF-SiO2`)", int(train_mask_10.sum())),
    ]
    total_n = len(df_10)
    for label, cnt in audit_rows:
        lines.append(f"| {label} | {cnt:,} | {100.0 * cnt / total_n:.2f}% |")
    lines.append("")

    lines.append("## 2. Out-of-Fold Cross-Validation Benchmarks\n")
    lines.append("| Model Variant | Dataset | CV Scheme | OOF RMSE (mg/L) | OOF MAE (mg/L) | OOF $R^2$ |")
    lines.append("|---|---|---|---:|---:|---:|")
    scheme_labels = {
        "random_5fold": "Random 5-Fold",
        "spatial_block_5fold": "Spatial Block 5-Fold (25 clusters)",
        "leave_state_group_5fold": "Leave-State-Group 5-Fold",
    }
    for model_label, cbe_label, cv_res in [
        ("Chem-Only RF", "`|CBE| <= 10%`", cv_chem),
        ("Chem + Lat/Lon RF", "`|CBE| <= 10%`", cv_spatial),
        ("Chem + Lat/Lon RF", "`|CBE| <= 5%`", cv_5pct_spatial),
    ]:
        for key, metrics in cv_res["schemes"].items():
            lines.append(
                f"| {model_label} | {cbe_label} | {scheme_labels.get(key, key)} | "
                f"{metrics['oof_rmse']:.3f} | {metrics['oof_mae']:.3f} | {metrics['oof_r2']:.3f} |"
            )
    lines.append("")

    lines.append("## 3. Top 10 Feature Importances (`Chem + Lat/Lon RF`, `|CBE| <= 10%`)\n")
    lines.append("| Rank | Feature | Importance |")
    lines.append("|---:|---|---:|")
    for rank, (feat, imp) in enumerate(importances.head(10).items(), start=1):
        lines.append(f"| {rank} | `{feat}` | {imp:.4f} |")
    lines.append("")

    lines.append("## 4. Post-Imputation $\\text{SiO}_2$ Summary Across Key Data Center Hub States\n")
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
    lines.append("| State | Total Rows | Measured Rows | Estimated Rows | Median Measured (mg/L) | Median Estimated (mg/L) | Overall Median (mg/L) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    clean_out = df_10_out[~df_10_out["is_outlier_iforest"]]
    for st in hub_states:
        sub_st = clean_out[clean_out["state_norm"] == st]
        if sub_st.empty:
            continue
        meas = sub_st.loc[~sub_st["is_silica_estimated"], "sio2"]
        est = sub_st.loc[sub_st["is_silica_estimated"], "sio2"]
        med_m = f"{meas.median():.2f}" if not meas.empty else "—"
        med_e = f"{est.median():.2f}" if not est.empty else "—"
        lines.append(
            f"| {st} | {len(sub_st):,} | {len(meas):,} | {len(est):,} | "
            f"{med_m} | {med_e} | {sub_st['sio2'].median():.2f} |"
        )
    lines.append("")
    lines.append(f"_Completed in {time.time() - t0:.1f}s._")

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_QA_10_SIO2}")
    print(f"Wrote {OUT_QA_5_SIO2}")
    print(f"Wrote {OUT_REPORT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_silica_imputation()
