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
    t0 = time.time()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_parquet(IN_PARQUET)

    # 1. BDL = 0.5 * DL
    df_bdl, bdl_counts = resolve_bdl_values(df_raw)

    # 2. Coordinate, core ion presence & physical bounds
    df_phys, attrition = filter_physical_validity(df_bdl)

    # 3. Compute primary CBE on measured + BDL-resolved ions BEFORE MICE
    df_cbe = compute_ionic_charge_balance(df_phys, prefix="")
    n_cbe_10 = int(df_cbe["passes_cbe_10pct"].sum())
    n_cbe_5 = int(df_cbe["passes_cbe_5pct"].sum())
    attrition["passes_cbe_10pct"] = n_cbe_10
    attrition["passes_cbe_5pct"] = n_cbe_5

    # Retain +/-10% CBE rows as the primary clean pool (preserving passes_cbe_5pct flag)
    df_10 = df_cbe[df_cbe["passes_cbe_10pct"]].copy()

    # 4. MICE imputation for missing secondary ions (e.g., SO4, NO3, CO3, F)
    df_10, mice_counts = impute_secondary_ions_mice(df_10, random_state=42)
    df_10 = compute_ionic_charge_balance(df_10, prefix="post_mice_")

    # 5. Isolation Forest anomaly detection
    df_10 = detect_iforest_outliers(df_10, contamination=0.01, random_state=42)
    n_outliers_10 = int(df_10["is_outlier_iforest"].sum())
    n_clean_10 = int((~df_10["is_outlier_iforest"]).sum())
    n_clean_5 = int((df_10["passes_cbe_5pct"] & (~df_10["is_outlier_iforest"])).sum())
    attrition["clean_10pct_no_iforest_outliers"] = n_clean_10
    attrition["clean_5pct_no_iforest_outliers"] = n_clean_5

    # Save outputs
    df_10.to_parquet(OUT_QA_10, index=False)
    df_10.to_csv(OUT_QA_10_CSV, index=False)
    df_5_clean = df_10[df_10["passes_cbe_5pct"] & (~df_10["is_outlier_iforest"])].copy()
    df_5_clean.to_parquet(OUT_QA_5, index=False)

    # Build Markdown QA Report
    lines: list[str] = []
    lines.append("# CGWB 2019–2024 Hydrochemical Quality Assurance Report\n")
    lines.append(f"- **Primary QA dataset (`|CBE| <= 10%`, includes `passes_cbe_5pct` & `is_outlier_iforest` flags):** `{OUT_QA_10}` (`{len(df_10):,}` rows)")
    lines.append(f"- **Strict clean dataset (`|CBE| <= 5%`, Isolation Forest inliers only):** `{OUT_QA_5}` (`{len(df_5_clean):,}` rows)")
    lines.append("")

    lines.append("## 1. Sample Filtering & Attrition Summary\n")
    lines.append("| Pipeline Gate | Surviving Samples | Removed at Gate | % of Raw (`75,156`) |")
    lines.append("|---|---:|---:|---:|")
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
    raw_n = attrition["raw_total"]
    prev_n = raw_n
    for label, key in gate_order:
        val = attrition[key]
        diff = 0 if key == "raw_total" else max(0, prev_n - val)
        if key not in {"passes_cbe_5pct", "clean_5pct_no_iforest_outliers"}:
            prev_n = val
        elif key == "passes_cbe_5pct":
            diff = attrition["passes_cbe_10pct"] - val
            prev_n = val
        else:
            diff = attrition["passes_cbe_5pct"] - val
        lines.append(f"| {label} | {val:,} | {diff:,} | {100.0 * val / raw_n:.2f}% |")
    lines.append("")

    lines.append("## 2. Comparison: `±5%` vs. `±10%` Charge-Balance Cut-offs (Inliers Only)\n")
    df_10_clean = df_10[~df_10["is_outlier_iforest"]]
    compare_params = ["ph", "ec", "ca", "mg", "na", "k", "hco3", "co3", "cl", "so4", "no3", "sio2"]
    lines.append("| Metric / Parameter (Median) | `|CBE| <= 10%` Clean (`n=" + f"{len(df_10_clean):,}" + "`) | `|CBE| <= 5%` Clean (`n=" + f"{len(df_5_clean):,}" + "`) | Diff (%) |")
    lines.append("|---|---:|---:|---:|")
    for p in compare_params:
        m10 = float(df_10_clean[p].median())
        m5 = float(df_5_clean[p].median())
        pct_diff = 0.0 if m10 == 0 else 100.0 * (m5 - m10) / m10
        lines.append(f"| `{p}` | {m10:.2f} | {m5:.2f} | {pct_diff:+.2f}% |")
    lines.append("")

    lines.append("### Year-wise Survival Across `±5%` and `±10%` Cut-offs\n")
    lines.append("| Year | Physically Valid | `|CBE| <= 10%` Clean | `|CBE| <= 5%` Clean | `|CBE| <= 5%` Retention vs `10%` |")
    lines.append("|---|---:|---:|---:|---:|")
    for yr in sorted(df_cbe["source_year"].unique()):
        n_p = int((df_cbe["source_year"] == yr).sum())
        n10_y = int((df_10_clean["source_year"] == yr).sum())
        n5_y = int((df_5_clean["source_year"] == yr).sum())
        ret = 100.0 * n5_y / n10_y if n10_y else 0.0
        lines.append(f"| {yr} | {n_p:,} | {n10_y:,} | {n5_y:,} | {ret:.1f}% |")
    lines.append("")

    lines.append("## 3. BDL Replacements (`0.5 × DL`) and MICE Imputation Counts\n")
    lines.append("| Parameter | BDL Replaced (`0.5 × DL`, Raw Pool) | MICE Imputed (`|CBE| <= 10%` Pool) |")
    lines.append("|---|---:|---:|")
    for p in ["co3", "so4", "no3", "mg", "k", "f", "sio2"]:
        lines.append(f"| `{p}` | {bdl_counts.get(p, 0):,} | {mice_counts.get(p, 0):,} |")
    lines.append("")
    lines.append("> **Note:** `sio2` is intentionally excluded from MICE imputation here and reserved for geology-informed Random Forest estimation.")
    lines.append("")

    lines.append("## 4. Isolation Forest Anomaly Summary\n")
    lines.append(f"- **Flagged anomalies (`contamination=0.01`):** `{n_outliers_10:,}` out of `{len(df_10):,}` samples passing `|CBE| <= 10%`.")
    top_out = df_10[df_10["is_outlier_iforest"]].sort_values("iforest_score").head(8)
    if len(top_out):
        lines.append("\n| Year | State | District | pH | EC (`µS/cm`) | Ca | Mg | Cl | SO4 | CBE (%) |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in top_out.iterrows():
            lines.append(
                f"| {int(r['source_year'])} | {r.get('state_norm','')} | {r.get('district','')} | "
                f"{r['ph']:.2f} | {r['ec']:.0f} | {r['ca']:.1f} | {r['mg']:.1f} | {r['cl']:.1f} | {r['so4']:.1f} | {r['cbe_pct']:+.2f}% |"
            )
    lines.append("")

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Hydrochemical QA complete in {time.time() - t0:.1f}s -> {OUT_REPORT}")


if __name__ == "__main__":
    run_qa_pipeline()
