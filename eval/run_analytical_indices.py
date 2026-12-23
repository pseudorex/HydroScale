"""
Analytical Scaling & Corrosion Indices Runner (Step 6):
- Evaluates LSI, RSI, PSI, CCPP, and risk classes across T in {30, 35, 40, 45, 50} °C
- Computes Larson-Skold corrosivity index & risk tiers
- Compares +/-10% vs +/-5% CBE datasets and summarizes Indian DC hubs at 40 °C
- Emits report in reports/cgwb_analytical_indices_report.md
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import PROCESSED_DATA_DIR, REPORTS_DIR  # noqa: E402
from app.services.chemistry.analytical_indices import (  # noqa: E402
    SCENARIO_TEMPERATURES_C,
    compute_all_analytical_indices,
)
from app.services.qa.well_matcher_100m import INDIAN_DC_HUBS, haversine_distance_m  # noqa: E402

IN_10PCT = PROCESSED_DATA_DIR / "cgwb_2019_2024_clean_10pct_ilr_clr.parquet"
IN_5PCT = PROCESSED_DATA_DIR / "cgwb_2019_2024_clean_5pct_ilr_clr.parquet"
OUT_10PCT = PROCESSED_DATA_DIR / "cgwb_2019_2024_clean_10pct_indices.parquet"
OUT_5PCT = PROCESSED_DATA_DIR / "cgwb_2019_2024_clean_5pct_indices.parquet"
OUT_REPORT = REPORTS_DIR / "cgwb_analytical_indices_report.md"


def run_analytical_indices_pipeline() -> None:
    start_time = time.time()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    clean_10pct_df = pd.read_parquet(IN_10PCT)
    clean_5pct_df = pd.read_parquet(IN_5PCT)

    indices_10pct_df = compute_all_analytical_indices(
        clean_10pct_df,
        temperatures_c=SCENARIO_TEMPERATURES_C,
        compute_ccpp=True,
    )
    indices_5pct_df = compute_all_analytical_indices(
        clean_5pct_df,
        temperatures_c=SCENARIO_TEMPERATURES_C,
        compute_ccpp=True,
    )

    indices_10pct_df.to_parquet(OUT_10PCT, index=False)
    indices_5pct_df.to_parquet(OUT_5PCT, index=False)

    total_rows = len(indices_10pct_df)
    report_lines: list[str] = []
    report_lines.append("# CGWB 2019–2024 Analytical Scaling & Corrosivity Indices Report (30–50 °C)\n")
    report_lines.append(f"- **Output (`|CBE| <= 10%` clean):** `{OUT_10PCT}` (`{total_rows:,}` rows)")
    report_lines.append(f"- **Output (`|CBE| <= 5%` clean):** `{OUT_5PCT}` (`{len(indices_5pct_df):,}` rows)")
    report_lines.append(
        "- **Formulation:** Plummer–Busenberg (1982) / Harned–Owen constants, exact ion-based ionic strength, "
        "Davies activity corrections, and closed-system equilibrium CCPP."
    )
    report_lines.append("")

    report_lines.append("## 1. Condenser Temperature Sweep (`|CBE| <= 10%`, `n = " + f"{total_rows:,}" + "`)\n")
    report_lines.append(
        "| Temp (°C) | Median `pHs` | Median `LSI` | Median `RSI` | Median `PSI` | "
        "Median `CCPP` (mg/L) | High Risk (`LSI>=0.5`) | Medium Risk (`0..0.5`) | Low Risk (`LSI<0`) |"
    )
    report_lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for temp_c in SCENARIO_TEMPERATURES_C:
        temp_tag = f"{temp_c}c"
        risk_counts = indices_10pct_df[f"scaling_risk_{temp_tag}"].value_counts()
        high_pct = 100.0 * risk_counts.get("high", 0) / total_rows
        med_pct = 100.0 * risk_counts.get("medium", 0) / total_rows
        low_pct = 100.0 * risk_counts.get("low", 0) / total_rows
        report_lines.append(
            f"| {temp_c} | {indices_10pct_df[f'phs_{temp_tag}'].median():.3f} | "
            f"{indices_10pct_df[f'lsi_{temp_tag}'].median():+.3f} | "
            f"{indices_10pct_df[f'rsi_{temp_tag}'].median():.3f} | "
            f"{indices_10pct_df[f'psi_{temp_tag}'].median():.3f} | "
            f"{indices_10pct_df[f'ccpp_{temp_tag}'].median():+.2f} | "
            f"{high_pct:.1f}% | {med_pct:.1f}% | {low_pct:.1f}% |"
        )
    report_lines.append("")

    report_lines.append("## 2. Larson–Skold Corrosivity & `±5%` vs. `±10%` CBE Comparison (40 °C Baseline)\n")
    corr_counts = indices_10pct_df["corrosion_risk"].value_counts()
    report_lines.append(
        f"- **Larson–Skold (`|CBE| <= 10%`):** median = `{indices_10pct_df['larson_skold'].median():.3f}` | "
        f"Low (`<0.8`): `{100.0 * corr_counts.get('low', 0) / total_rows:.1f}%`, "
        f"Medium (`0.8–1.2`): `{100.0 * corr_counts.get('medium', 0) / total_rows:.1f}%`, "
        f"High (`>1.2`): `{100.0 * corr_counts.get('high', 0) / total_rows:.1f}%`."
    )
    dual_risk_count = int(
        ((indices_10pct_df["scaling_risk_40c"] == "high") & (indices_10pct_df["corrosion_risk"] == "high")).sum()
    )
    report_lines.append(
        f"- **Dual high-risk waters (High Scaling at 40 °C AND High Corrosion):** "
        f"`{dual_risk_count:,}` samples ({100.0 * dual_risk_count / total_rows:.1f}%)."
    )
    report_lines.append("")
    report_lines.append("| Metric (40 °C Median) | `|CBE| <= 10%` (`n=" + f"{total_rows:,}" + "`) | `|CBE| <= 5%` (`n=" + f"{len(indices_5pct_df):,}" + "`) | Diff |")
    report_lines.append("|---|---:|---:|---:|")
    for col_name in ["lsi_40c", "rsi_40c", "psi_40c", "ccpp_40c", "larson_skold", "lsi_safe_coc_40c"]:
        val_10pct = float(indices_10pct_df[col_name].median())
        val_5pct = float(indices_5pct_df[col_name].median())
        report_lines.append(f"| `{col_name}` | {val_10pct:+.3f} | {val_5pct:+.3f} | {val_5pct - val_10pct:+.3f} |")
    report_lines.append("")

    report_lines.append("## 3. Indian Data Center Hub Analytical Summary (40 °C Condenser Scenario)\n")
    report_lines.append(
        "| Hub | Radius (km) | Samples | Median Hardness | Median Alk | Median `LSI` (40 °C) | "
        "Median `CCPP` (mg/L) | Median `Larson–Skold` | High Scaling (%) |"
    )
    report_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    sample_lats = indices_10pct_df["latitude"].to_numpy(dtype=float)
    sample_lons = indices_10pct_df["longitude"].to_numpy(dtype=float)
    for hub_name, (hub_lat, hub_lon, radius_km) in INDIAN_DC_HUBS.items():
        distances_km = haversine_distance_m(sample_lats, sample_lons, hub_lat, hub_lon) / 1000.0
        hub_df = indices_10pct_df.loc[distances_km <= radius_km]
        if hub_df.empty:
            continue
        high_scaling_pct = 100.0 * (hub_df["scaling_risk_40c"] == "high").mean()
        report_lines.append(
            f"| {hub_name} | {radius_km:.0f} | {len(hub_df):,} | "
            f"{hub_df['total_hardness_caco3'].median():.1f} | {hub_df['total_alkalinity_caco3'].median():.1f} | "
            f"{hub_df['lsi_40c'].median():+.3f} | {hub_df['ccpp_40c'].median():+.2f} | "
            f"{hub_df['larson_skold'].median():.3f} | {high_scaling_pct:.1f}% |"
        )
    report_lines.append("")
    report_lines.append(f"_Completed in {time.time() - start_time:.1f}s._")

    OUT_REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {OUT_10PCT}")
    print(f"Wrote {OUT_5PCT}")
    print(f"Wrote {OUT_REPORT} in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    run_analytical_indices_pipeline()
