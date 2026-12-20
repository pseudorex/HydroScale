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
    t0 = time.time()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(IN_PARQUET)
    df_clean = df[~df["is_outlier_iforest"]].reset_index(drop=True)

    # 1. Match repeat wells (<= 100 m spatial + spatially guarded <= 500 m well_id)
    df_matched = match_repeat_wells(
        df_clean,
        max_distance_m=100.0,
        max_well_id_distance_m=500.0,
    )
    df_matched.to_parquet(OUT_MATCHED, index=False)

    # 2. Per-well temporal variance (multi-observation & multi-year subset)
    well_stats_all = compute_well_temporal_variance(df_matched, min_obs=2, require_multi_year=False)
    well_stats_multi_year = compute_well_temporal_variance(df_matched, min_obs=2, require_multi_year=True)
    well_stats_all.to_parquet(OUT_WELL_STATS, index=False)

    # 3. Paired Pre vs Post-Monsoon seasonal shifts
    seasonal_deltas = compute_seasonal_paired_deltas(df_matched)
    seasonal_deltas.to_parquet(OUT_SEASONAL, index=False)

    # 4. Regional & DC hub aggregations (on multi-year wells for bad-year Monte Carlo)
    state_summary = summarize_regional_variance(well_stats_multi_year, group_cols=("state_norm",))
    district_summary = summarize_regional_variance(well_stats_multi_year, group_cols=("state_norm", "district"))
    hub_summary = summarize_dc_hub_variance(well_stats_multi_year)
    hub_summary.to_csv(OUT_HUB_CSV, index=False)

    # Build report
    n_rows = len(df_matched)
    n_unique_wells = df_matched["matched_well_id"].nunique()
    n_repeat_wells = len(well_stats_all)
    n_multi_year_wells = len(well_stats_multi_year)
    n_repeat_rows = int(df_matched["well_is_repeat"].sum())
    n_multi_year_rows = int(df_matched["well_is_multi_year"].sum())
    method_counts = df_matched.groupby("matched_well_id")["well_match_method"].first().value_counts()

    lines: list[str] = []
    lines.append("# CGWB 2019–2024 100 m Repeat-Well Matching & Temporal Variance Report\n")
    lines.append(f"- **Matched clean dataset (`|CBE| <= 10%`, inliers):** `{OUT_MATCHED}` (`{n_rows:,}` rows)")
    lines.append(f"- **Per-well temporal stats:** `{OUT_WELL_STATS}` (`{n_repeat_wells:,}` repeat wells)")
    lines.append(f"- **Paired seasonal deltas:** `{OUT_SEASONAL}` (`{len(seasonal_deltas):,}` pre/post pairs)")
    lines.append(f"- **DC Hub temporal variance CSV (for Step 13 Monte Carlo):** `{OUT_HUB_CSV}`")
    lines.append("")

    lines.append("## 1. Matching Coverage Summary\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Clean inlier samples matched | {n_rows:,} |")
    lines.append(f"| Distinct `matched_well_id` clusters | {n_unique_wells:,} |")
    lines.append(f"| Repeat wells (`>= 2` observations) | {n_repeat_wells:,} ({n_repeat_rows:,} rows, {100*n_repeat_rows/n_rows:.1f}%) |")
    lines.append(f"| Multi-year repeat wells (`>= 2` distinct years) | {n_multi_year_wells:,} ({n_multi_year_rows:,} rows, {100*n_multi_year_rows/n_rows:.1f}%) |")
    lines.append(f"| Paired same-year Pre vs. Post-Monsoon well observations | {len(seasonal_deltas):,} |")
    lines.append(f"| Median cluster span across repeat wells (m) | {well_stats_all['well_cluster_span_m'].median():.1f} |")
    lines.append(f"| 95th-pct cluster span across repeat wells (m) | {well_stats_all['well_cluster_span_m'].quantile(0.95):.1f} |")
    lines.append("")

    lines.append("### Well Cluster Breakdown by Match Method\n")
    lines.append("| Match Method | Unique Wells |")
    lines.append("|---|---:|")
    for method, cnt in method_counts.items():
        lines.append(f"| `{method}` | {cnt:,} |")
    lines.append("")

    lines.append("## 2. Multi-Year Temporal Variability by Cooling Parameter (`n = " + f"{n_multi_year_wells:,}" + "` wells)\n")
    lines.append("| Parameter | Median Within-Well CV (%) | Median P90/Median Ratio | 90th-Pct P90/Median Ratio |")
    lines.append("|---|---:|---:|---:|")
    for p in ["ph", "ec", "ca", "mg", "na", "hco3", "cl", "so4", "sio2", "total_hardness_caco3", "total_alkalinity_caco3"]:
        cv_c = f"{p}_cv_pct"
        rat_c = f"{p}_p90_to_median"
        if cv_c in well_stats_multi_year.columns:
            lines.append(
                f"| `{p}` | {well_stats_multi_year[cv_c].median():.2f}% | "
                f"{well_stats_multi_year[rat_c].median():.3f}x | "
                f"{well_stats_multi_year[rat_c].quantile(0.90):.3f}x |"
            )
    lines.append("")

    lines.append("## 3. Indian Data Center Hub Temporal Variability (50–60 km Radius, Multi-Year Wells)\n")
    lines.append("| Hub | Radius (km) | Repeat Wells | EC Median CV (%) | EC P90/Med (Med / P90) | Hardness Median CV (%) | Hardness P90/Med (Med / P90) | HCO3 Median CV (%) |")
    lines.append("|---|---:|---:|---:|---|---:|---|---:|")
    for _, r in hub_summary.iterrows():
        lines.append(
            f"| {r['hub']} | {r['radius_km']:.0f} | {int(r['n_repeat_wells']):,} | "
            f"{r['ec_median_cv_pct']:.1f}% | {r['ec_median_p90_ratio']:.2f}x / {r['ec_p90_p90_ratio']:.2f}x | "
            f"{r['total_hardness_caco3_median_cv_pct']:.1f}% | "
            f"{r['total_hardness_caco3_median_p90_ratio']:.2f}x / {r['total_hardness_caco3_p90_p90_ratio']:.2f}x | "
            f"{r['hco3_median_cv_pct']:.1f}% |"
        )
    lines.append("")

    if not seasonal_deltas.empty:
        lines.append("## 4. Paired Pre- vs. Post-Monsoon Seasonal Shift (Median Post/Pre Ratio)\n")
        lines.append("| Parameter | Paired Wells | Median Pre | Median Post | Median Post/Pre Ratio |")
        lines.append("|---|---:|---:|---:|---:|")
        for p in ["ph", "ec", "ca", "mg", "hco3", "cl", "so4", "sio2"]:
            if f"{p}_post_to_pre_ratio" in seasonal_deltas.columns:
                lines.append(
                    f"| `{p}` | {len(seasonal_deltas):,} | "
                    f"{seasonal_deltas[f'{p}_pre'].median():.2f} | "
                    f"{seasonal_deltas[f'{p}_post'].median():.2f} | "
                    f"{seasonal_deltas[f'{p}_post_to_pre_ratio'].median():.3f}x |"
                )
        lines.append("")

    lines.append("## 5. Top 10 States by Multi-Year Repeat Well Count\n")
    lines.append("| State | Multi-Year Wells | Median Obs/Well | EC Median CV (%) | Hardness Median CV (%) | HCO3 Median CV (%) | SiO2 Median CV (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in state_summary.head(10).iterrows():
        lines.append(
            f"| {r['state_norm']} | {int(r['n_repeat_wells']):,} | {r['median_obs_per_well']:.1f} | "
            f"{r['ec_median_cv_pct']:.1f}% | {r['total_hardness_caco3_median_cv_pct']:.1f}% | "
            f"{r['hco3_median_cv_pct']:.1f}% | {r['sio2_median_cv_pct']:.1f}% |"
        )
    lines.append("")

    lines.append(f"_Total districts with multi-year repeat wells: `{len(district_summary):,}`. Completed in {time.time() - t0:.1f}s._")

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MATCHED}")
    print(f"Wrote {OUT_WELL_STATS}")
    print(f"Wrote {OUT_SEASONAL}")
    print(f"Wrote {OUT_HUB_CSV}")
    print(f"Wrote {OUT_REPORT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_repeat_well_matching()
