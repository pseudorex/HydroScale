"""
Hydrochemical QA Runner (Step 2):
- Resolves BDL values to 0.5 * Detection Limit
- Filters geographic & physical validity
- Evaluates Ionic Charge-Balance Error (CBE%) at +/-5% and +/-10% cut-offs
- Imputes secondary missing ions via MICE
- Flags multivariate anomalies via Isolation Forest
- Saves clean datasets and emits comparison report in reports/cgwb_hydrochemical_qa_report.md
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import PROCESSED_DATA_DIR, RAW_EXTRACTED_DIR, REPORTS_DIR  # noqa: E402
from app.services.qa.hydrochemical_qa import (  # noqa: E402
    compute_ionic_charge_balance,
    detect_iforest_outliers,
    filter_physical_validity,
    impute_secondary_ions_mice,
    resolve_bdl_values,
)

IN_PARQUET = RAW_EXTRACTED_DIR / "cgwb_2019_2024_raw.parquet"
OUT_QA_10 = PROCESSED_DATA_DIR / "cgwb_2019_2024_qa_10pct.parquet"
OUT_QA_10_CSV = PROCESSED_DATA_DIR / "cgwb_2019_2024_qa_10pct.csv"
OUT_QA_5 = PROCESSED_DATA_DIR / "cgwb_2019_2024_qa_5pct.parquet"
OUT_REPORT = REPORTS_DIR / "cgwb_hydrochemical_qa_report.md"


def run_qa_pipeline() -> None:
    start_time = time.time()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_parquet(IN_PARQUET)

    # 1. BDL = 0.5 * DL
    bdl_resolved_df, bdl_counts = resolve_bdl_values(raw_df)

    # 2. Coordinate, core ion presence & physical bounds
    physical_df, attrition = filter_physical_validity(bdl_resolved_df)

    # 3. Compute primary CBE on measured + BDL-resolved ions BEFORE MICE
    cbe_df = compute_ionic_charge_balance(physical_df, prefix="")
    cbe_10pct_total = int(cbe_df["passes_cbe_10pct"].sum())
    cbe_5pct_total = int(cbe_df["passes_cbe_5pct"].sum())
    attrition["passes_cbe_10pct"] = cbe_10pct_total
    attrition["passes_cbe_5pct"] = cbe_5pct_total

    # Retain +/-10% CBE rows as the primary clean pool (preserving passes_cbe_5pct flag)
    cbe_10pct_df = cbe_df[cbe_df["passes_cbe_10pct"]].copy()

    # 4. MICE imputation for missing secondary ions (e.g., SO4, NO3, CO3, F)
    cbe_10pct_df, mice_counts = impute_secondary_ions_mice(cbe_10pct_df, random_state=42)
    cbe_10pct_df = compute_ionic_charge_balance(cbe_10pct_df, prefix="post_mice_")

    # 5. Isolation Forest anomaly detection
    cbe_10pct_df = detect_iforest_outliers(cbe_10pct_df, contamination=0.01, random_state=42)
    iforest_outliers_count = int(cbe_10pct_df["is_outlier_iforest"].sum())
    clean_10pct_count = int((~cbe_10pct_df["is_outlier_iforest"]).sum())
    clean_5pct_count = int((cbe_10pct_df["passes_cbe_5pct"] & (~cbe_10pct_df["is_outlier_iforest"])).sum())
    attrition["clean_10pct_no_iforest_outliers"] = clean_10pct_count
    attrition["clean_5pct_no_iforest_outliers"] = clean_5pct_count

    # Save outputs
    cbe_10pct_df.to_parquet(OUT_QA_10, index=False)
    cbe_10pct_df.to_csv(OUT_QA_10_CSV, index=False)
    cbe_5pct_clean_df = cbe_10pct_df[cbe_10pct_df["passes_cbe_5pct"] & (~cbe_10pct_df["is_outlier_iforest"])].copy()
    cbe_5pct_clean_df.to_parquet(OUT_QA_5, index=False)

    # Build Markdown QA Report
    report_lines: list[str] = []
    report_lines.append("# CGWB 2019–2024 Hydrochemical Quality Assurance Report\n")
    report_lines.append(
        f"- **Primary QA dataset (`|CBE| <= 10%`, includes `passes_cbe_5pct` & `is_outlier_iforest` flags):** "
        f"`{OUT_QA_10}` (`{len(cbe_10pct_df):,}` rows)"
    )
    report_lines.append(
        f"- **Strict clean dataset (`|CBE| <= 5%`, Isolation Forest inliers only):** "
        f"`{OUT_QA_5}` (`{len(cbe_5pct_clean_df):,}` rows)"
    )
    report_lines.append("")

    report_lines.append("## 1. Sample Filtering & Attrition Summary\n")
    report_lines.append("| Pipeline Gate | Surviving Samples | Removed at Gate | % of Raw (`75,156`) |")
    report_lines.append("|---|---:|---:|---:|")
    gate_order = [
        ("Raw extracted CGWB rows", "raw_total"),
        ("Valid India coordinates (`lat ∈ [6,38], lon ∈ [68,98]`)", "valid_india_coords"),
        ("Core ions present (`pH, EC, Ca, Mg, Na, K, HCO3, Cl`)", "core_ions_present"),
        ("Physically plausible (`pH ∈ [3,12], EC > 0, ions >= 0`)", "physically_plausible"),
        ("Ionic Charge Balance `|CBE| <= 10%`", "passes_cbe_10pct"),
        ("`+` Isolation Forest inliers (`|CBE| <= 10%`, clean)", "clean_10pct_no_iforest_outliers"),
        ("Ionic Charge Balance `|CBE| <= 5%` (strict)", "passes_cbe_5pct"),
        ("`+` Isolation Forest inliers (`|CBE| <= 5%`, clean)", "clean_5pct_no_iforest_outliers"),
    ]
    raw_count = attrition["raw_total"]
    previous_count = raw_count
    for gate_label, gate_key in gate_order:
        surviving_count = attrition[gate_key]
        removed_count = 0 if gate_key == "raw_total" else max(0, previous_count - surviving_count)
        if gate_key not in {"passes_cbe_5pct", "clean_5pct_no_iforest_outliers"}:
            previous_count = surviving_count
        elif gate_key == "passes_cbe_5pct":
            removed_count = attrition["passes_cbe_10pct"] - surviving_count
            previous_count = surviving_count
        else:
            removed_count = attrition["passes_cbe_5pct"] - surviving_count
        report_lines.append(
            f"| {gate_label} | {surviving_count:,} | {removed_count:,} | {100.0 * surviving_count / raw_count:.2f}% |"
        )
    report_lines.append("")

    report_lines.append("## 2. Comparison: `±5%` vs. `±10%` Charge-Balance Cut-offs (Inliers Only)\n")
    cbe_10pct_clean_df = cbe_10pct_df[~cbe_10pct_df["is_outlier_iforest"]]
    compare_params = ["ph", "ec", "ca", "mg", "na", "k", "hco3", "co3", "cl", "so4", "no3", "sio2"]
    report_lines.append(
        "| Metric / Parameter (Median) | `|CBE| <= 10%` Clean (`n="
        + f"{len(cbe_10pct_clean_df):,}"
        + "`) | `|CBE| <= 5%` Clean (`n="
        + f"{len(cbe_5pct_clean_df):,}"
        + "`) | Diff (%) |"
    )
    report_lines.append("|---|---:|---:|---:|")
    for parameter in compare_params:
        median_10pct = float(cbe_10pct_clean_df[parameter].median())
        median_5pct = float(cbe_5pct_clean_df[parameter].median())
        percent_diff = 0.0 if median_10pct == 0 else 100.0 * (median_5pct - median_10pct) / median_10pct
        report_lines.append(f"| `{parameter}` | {median_10pct:.2f} | {median_5pct:.2f} | {percent_diff:+.2f}% |")
    report_lines.append("")

    report_lines.append("### Year-wise Survival Across `±5%` and `±10%` Cut-offs\n")
    report_lines.append(
        "| Year | Physically Valid | `|CBE| <= 10%` Clean | `|CBE| <= 5%` Clean | `|CBE| <= 5%` Retention vs `10%` |"
    )
    report_lines.append("|---|---:|---:|---:|---:|")
    for report_year in sorted(cbe_df["source_year"].unique()):
        physically_valid_count = int((cbe_df["source_year"] == report_year).sum())
        cbe_10pct_year_count = int((cbe_10pct_clean_df["source_year"] == report_year).sum())
        cbe_5pct_year_count = int((cbe_5pct_clean_df["source_year"] == report_year).sum())
        retention_pct = 100.0 * cbe_5pct_year_count / cbe_10pct_year_count if cbe_10pct_year_count else 0.0
        report_lines.append(
            f"| {report_year} | {physically_valid_count:,} | {cbe_10pct_year_count:,} | "
            f"{cbe_5pct_year_count:,} | {retention_pct:.1f}% |"
        )
    report_lines.append("")

    report_lines.append("## 3. BDL Replacements (`0.5 × DL`) and MICE Imputation Counts\n")
    report_lines.append("| Parameter | BDL Replaced (`0.5 × DL`, Raw Pool) | MICE Imputed (`|CBE| <= 10%` Pool) |")
    report_lines.append("|---|---:|---:|")
    for parameter in ["co3", "so4", "no3", "mg", "k", "f", "sio2"]:
        report_lines.append(
            f"| `{parameter}` | {bdl_counts.get(parameter, 0):,} | {mice_counts.get(parameter, 0):,} |"
        )
    report_lines.append("")
    report_lines.append(
        "> **Note:** `sio2` is intentionally excluded from MICE imputation here and reserved for geology-informed Random Forest estimation."
    )
    report_lines.append("")

    report_lines.append("## 4. Isolation Forest Anomaly Summary\n")
    report_lines.append(
        f"- **Flagged anomalies (`contamination=0.01`):** `{iforest_outliers_count:,}` out of `{len(cbe_10pct_df):,}` samples passing `|CBE| <= 10%`."
    )
    top_outliers_df = cbe_10pct_df[cbe_10pct_df["is_outlier_iforest"]].sort_values("iforest_score").head(8)
    if len(top_outliers_df):
        report_lines.append("\n| Year | State | District | pH | EC (`µS/cm`) | Ca | Mg | Cl | SO4 | CBE (%) |")
        report_lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, outlier_row in top_outliers_df.iterrows():
            report_lines.append(
                f"| {int(outlier_row['source_year'])} | {outlier_row.get('state_norm','')} | {outlier_row.get('district','')} | "
                f"{outlier_row['ph']:.2f} | {outlier_row['ec']:.0f} | {outlier_row['ca']:.1f} | "
                f"{outlier_row['mg']:.1f} | {outlier_row['cl']:.1f} | {outlier_row['so4']:.1f} | {outlier_row['cbe_pct']:+.2f}% |"
            )
    report_lines.append("")

    OUT_REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Hydrochemical QA complete in {time.time() - start_time:.1f}s -> {OUT_REPORT}")


if __name__ == "__main__":
    run_qa_pipeline()
