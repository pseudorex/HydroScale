"""
100 m Repeat-Well Matching & Temporal Variance Runner (Step 4):
- Links repeat monitoring wells across 2019-2024 via <=100 m Haversine BallTree
  and spatially validated `well_id` matching
- Computes per-well temporal CV%, IQR, and P90/median bad-year multipliers
- Computes paired Pre- vs. Post-Monsoon seasonal chemical shifts
- Summarizes state, district, and Indian DC hub temporal variability
- Emits report in reports/cgwb_repeat_well_report.md
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import PROCESSED_DATA_DIR, REPORTS_DIR  # noqa: E402
from app.services.qa.well_matcher_100m import (  # noqa: E402
    compute_seasonal_paired_deltas,
    compute_well_temporal_variance,
    match_repeat_wells,
    summarize_dc_hub_variance,
    summarize_regional_variance,
)

IN_PARQUET = PROCESSED_DATA_DIR / "cgwb_2019_2024_qa_10pct_sio2.parquet"
OUT_MATCHED = PROCESSED_DATA_DIR / "cgwb_2019_2024_clean_10pct_matched.parquet"
OUT_WELL_STATS = PROCESSED_DATA_DIR / "cgwb_2019_2024_repeat_well_stats.parquet"
OUT_SEASONAL = PROCESSED_DATA_DIR / "cgwb_2019_2024_seasonal_paired_deltas.parquet"
OUT_HUB_CSV = PROCESSED_DATA_DIR / "cgwb_2019_2024_dc_hub_temporal_variance.csv"
OUT_REPORT = REPORTS_DIR / "cgwb_repeat_well_report.md"


def run_repeat_well_matching() -> None:
    start_time = time.time()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    silica_qa_df = pd.read_parquet(IN_PARQUET)
    clean_inliers_df = silica_qa_df[~silica_qa_df["is_outlier_iforest"]].reset_index(drop=True)

    # 1. Match repeat wells (<= 100 m spatial + spatially guarded <= 500 m well_id)
    matched_wells_df = match_repeat_wells(
        clean_inliers_df,
        max_distance_m=100.0,
        max_well_id_distance_m=500.0,
    )
    matched_wells_df.to_parquet(OUT_MATCHED, index=False)

    # 2. Per-well temporal variance (multi-observation & multi-year subset)
    well_stats_all = compute_well_temporal_variance(matched_wells_df, min_obs=2, require_multi_year=False)
    well_stats_multi_year = compute_well_temporal_variance(matched_wells_df, min_obs=2, require_multi_year=True)
    well_stats_all.to_parquet(OUT_WELL_STATS, index=False)

    # 3. Paired Pre vs Post-Monsoon seasonal shifts
    seasonal_deltas = compute_seasonal_paired_deltas(matched_wells_df)
    seasonal_deltas.to_parquet(OUT_SEASONAL, index=False)

    # 4. Regional & DC hub aggregations (on multi-year wells for bad-year Monte Carlo)
    state_summary = summarize_regional_variance(well_stats_multi_year, group_cols=("state_norm",))
    district_summary = summarize_regional_variance(well_stats_multi_year, group_cols=("state_norm", "district"))
    hub_summary = summarize_dc_hub_variance(well_stats_multi_year)
    hub_summary.to_csv(OUT_HUB_CSV, index=False)

    # Build report
    total_rows = len(matched_wells_df)
    unique_well_count = matched_wells_df["matched_well_id"].nunique()
    repeat_well_count = len(well_stats_all)
    multi_year_well_count = len(well_stats_multi_year)
    repeat_row_count = int(matched_wells_df["well_is_repeat"].sum())
    multi_year_row_count = int(matched_wells_df["well_is_multi_year"].sum())
    method_counts = matched_wells_df.groupby("matched_well_id")["well_match_method"].first().value_counts()

    report_lines: list[str] = []
    report_lines.append("# CGWB 2019–2024 100 m Repeat-Well Matching & Temporal Variance Report\n")
    report_lines.append(f"- **Matched clean dataset (`|CBE| <= 10%`, inliers):** `{OUT_MATCHED}` (`{total_rows:,}` rows)")
    report_lines.append(f"- **Per-well temporal stats:** `{OUT_WELL_STATS}` (`{repeat_well_count:,}` repeat wells)")
    report_lines.append(f"- **Paired seasonal deltas:** `{OUT_SEASONAL}` (`{len(seasonal_deltas):,}` pre/post pairs)")
    report_lines.append(f"- **DC Hub temporal variance CSV (for Step 13 Monte Carlo):** `{OUT_HUB_CSV}`")
    report_lines.append("")

    report_lines.append("## 1. Matching Coverage Summary\n")
    report_lines.append("| Metric | Value |")
    report_lines.append("|---|---:|")
    report_lines.append(f"| Clean inlier samples matched | {total_rows:,} |")
    report_lines.append(f"| Distinct `matched_well_id` clusters | {unique_well_count:,} |")
    report_lines.append(
        f"| Repeat wells (`>= 2` observations) | {repeat_well_count:,} "
        f"({repeat_row_count:,} rows, {100 * repeat_row_count / total_rows:.1f}%) |"
    )
    report_lines.append(
        f"| Multi-year repeat wells (`>= 2` distinct years) | {multi_year_well_count:,} "
        f"({multi_year_row_count:,} rows, {100 * multi_year_row_count / total_rows:.1f}%) |"
    )
    report_lines.append(f"| Paired same-year Pre vs. Post-Monsoon well observations | {len(seasonal_deltas):,} |")
    report_lines.append(
        f"| Median cluster span across repeat wells (m) | {well_stats_all['well_cluster_span_m'].median():.1f} |"
    )
    report_lines.append(
        f"| 95th-pct cluster span across repeat wells (m) | {well_stats_all['well_cluster_span_m'].quantile(0.95):.1f} |"
    )
    report_lines.append("")

    report_lines.append("### Well Cluster Breakdown by Match Method\n")
    report_lines.append("| Match Method | Unique Wells |")
    report_lines.append("|---|---:|")
    for method_name, method_count in method_counts.items():
        report_lines.append(f"| `{method_name}` | {method_count:,} |")
    report_lines.append("")

    report_lines.append(
        "## 2. Multi-Year Temporal Variability by Cooling Parameter (`n = " + f"{multi_year_well_count:,}" + "` wells)\n"
    )
    report_lines.append("| Parameter | Median Within-Well CV (%) | Median P90/Median Ratio | 90th-Pct P90/Median Ratio |")
    report_lines.append("|---|---:|---:|---:|")
    for parameter in [
        "ph",
        "ec",
        "ca",
        "mg",
        "na",
        "hco3",
        "cl",
        "so4",
        "sio2",
        "total_hardness_caco3",
        "total_alkalinity_caco3",
    ]:
        cv_column = f"{parameter}_cv_pct"
        ratio_column = f"{parameter}_p90_to_median"
        if cv_column in well_stats_multi_year.columns:
            report_lines.append(
                f"| `{parameter}` | {well_stats_multi_year[cv_column].median():.2f}% | "
                f"{well_stats_multi_year[ratio_column].median():.3f}x | "
                f"{well_stats_multi_year[ratio_column].quantile(0.90):.3f}x |"
            )
    report_lines.append("")

    report_lines.append("## 3. Indian Data Center Hub Temporal Variability (50–60 km Radius, Multi-Year Wells)\n")
    report_lines.append(
        "| Hub | Radius (km) | Repeat Wells | EC Median CV (%) | EC P90/Med (Med / P90) | "
        "Hardness Median CV (%) | Hardness P90/Med (Med / P90) | HCO3 Median CV (%) |"
    )
    report_lines.append("|---|---:|---:|---:|---|---:|---|---:|")
    for _, hub_row in hub_summary.iterrows():
        report_lines.append(
            f"| {hub_row['hub']} | {hub_row['radius_km']:.0f} | {int(hub_row['n_repeat_wells']):,} | "
            f"{hub_row['ec_median_cv_pct']:.1f}% | "
            f"{hub_row['ec_median_p90_ratio']:.2f}x / {hub_row['ec_p90_p90_ratio']:.2f}x | "
            f"{hub_row['total_hardness_caco3_median_cv_pct']:.1f}% | "
            f"{hub_row['total_hardness_caco3_median_p90_ratio']:.2f}x / "
            f"{hub_row['total_hardness_caco3_p90_p90_ratio']:.2f}x | "
            f"{hub_row['hco3_median_cv_pct']:.1f}% |"
        )
    report_lines.append("")

    if not seasonal_deltas.empty:
        report_lines.append("## 4. Paired Pre- vs. Post-Monsoon Seasonal Shift (Median Post/Pre Ratio)\n")
        report_lines.append("| Parameter | Paired Wells | Median Pre | Median Post | Median Post/Pre Ratio |")
        report_lines.append("|---|---:|---:|---:|---:|")
        for parameter in ["ph", "ec", "ca", "mg", "hco3", "cl", "so4", "sio2"]:
            if f"{parameter}_post_to_pre_ratio" in seasonal_deltas.columns:
                report_lines.append(
                    f"| `{parameter}` | {len(seasonal_deltas):,} | "
                    f"{seasonal_deltas[f'{parameter}_pre'].median():.2f} | "
                    f"{seasonal_deltas[f'{parameter}_post'].median():.2f} | "
                    f"{seasonal_deltas[f'{parameter}_post_to_pre_ratio'].median():.3f}x |"
                )
        report_lines.append("")

    report_lines.append("## 5. Top 10 States by Multi-Year Repeat Well Count\n")
    report_lines.append(
        "| State | Multi-Year Wells | Median Obs/Well | EC Median CV (%) | "
        "Hardness Median CV (%) | HCO3 Median CV (%) | SiO2 Median CV (%) |"
    )
    report_lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, state_row in state_summary.head(10).iterrows():
        report_lines.append(
            f"| {state_row['state_norm']} | {int(state_row['n_repeat_wells']):,} | "
            f"{state_row['median_obs_per_well']:.1f} | "
            f"{state_row['ec_median_cv_pct']:.1f}% | {state_row['total_hardness_caco3_median_cv_pct']:.1f}% | "
            f"{state_row['hco3_median_cv_pct']:.1f}% | {state_row['sio2_median_cv_pct']:.1f}% |"
        )
    report_lines.append("")

    report_lines.append(
        f"_Total districts with multi-year repeat wells: `{len(district_summary):,}`. "
        f"Completed in {time.time() - start_time:.1f}s._"
    )

    OUT_REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {OUT_MATCHED}")
    print(f"Wrote {OUT_WELL_STATS}")
    print(f"Wrote {OUT_SEASONAL}")
    print(f"Wrote {OUT_HUB_CSV}")
    print(f"Wrote {OUT_REPORT} in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    run_repeat_well_matching()
