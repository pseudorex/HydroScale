"""
CGWB 2019-2024 Groundwater Dataset Ingestion & Schema Audit.

Runs parallel PDF extraction (or re-audits from extracted CSV) and generates
a complete state, year, season, coordinate, and parameter availability report.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import (  # noqa: E402
    CGWB_YEARS,
    INDIA_LAT_MAX,
    INDIA_LAT_MIN,
    INDIA_LON_MAX,
    INDIA_LON_MIN,
    RAW_EXTRACTED_DIR,
    RAW_PDF_DIR,
    REPORTS_DIR,
)
from app.services.ingest.cgwb_extractor import (  # noqa: E402
    extract_pdf_year,
    normalize_state,
    parse_coordinate,
)

OUT_REPORT = REPORTS_DIR / "cgwb_ingestion_audit.md"

CHEM_RAW_COLS = [
    "ph_raw",
    "ec_raw",
    "tds_raw",
    "co3_raw",
    "hco3_raw",
    "total_alk_raw",
    "cl_raw",
    "so4_raw",
    "no3_raw",
    "po4_raw",
    "th_raw",
    "ca_raw",
    "mg_raw",
    "na_raw",
    "k_raw",
    "f_raw",
    "sio2_raw",
]

BDL_RE = re.compile(r"^(?:bdl|<\s*\d+(?:\.\d+)?|nd|traces?)$", re.IGNORECASE)


def parse_chem_value(raw_value: object) -> tuple[float | None, str]:
    """Return numeric float (or None) and status: valid, bdl, missing, or unparseable."""
    if raw_value is None:
        return None, "missing"
    value_text = str(raw_value).strip()
    if not value_text or value_text.lower() in {"-", "--", "─", "na", "#n/a", "n/a", "n.a.", "n.a", "null", "nil", "nan"}:
        return None, "missing"
    if BDL_RE.match(value_text):
        return None, "bdl"
    cleaned_text = value_text.replace(",", "").strip().rstrip(".")
    try:
        return float(cleaned_text), "valid"
    except ValueError:
        return None, "unparseable"


def run_ingestion_audit(from_csv: bool = False) -> None:
    """Execute ingestion/normalization and emit the Markdown audit report."""
    start_time = time.time()
    RAW_EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_csv_path = RAW_EXTRACTED_DIR / "cgwb_2019_2024_raw.csv"

    file_metadata_list: list[dict] = []
    if from_csv and output_csv_path.exists():
        print(f"Re-auditing from existing extracted CSV: {output_csv_path}")
        records_df = pd.read_csv(output_csv_path, low_memory=False)
        for report_year in CGWB_YEARS:
            filename = f"{report_year}.pdf"
            year_subset_df = records_df[records_df["source_file"] == filename]
            pages_seen = int(year_subset_df["source_page"].max()) if len(year_subset_df) else 0
            file_metadata_list.append(
                {
                    "file": filename,
                    "pages": pages_seen,
                    "pages_without_table": [],
                    "rows_extracted": len(year_subset_df),
                }
            )
    else:
        yearly_frames: list[pd.DataFrame] = []
        for report_year in CGWB_YEARS:
            pdf_path = RAW_PDF_DIR / f"{report_year}.pdf"
            if not pdf_path.exists():
                print(f"[WARN] Missing {pdf_path}")
                continue
            year_start_time = time.time()
            yearly_df, year_metadata = extract_pdf_year(pdf_path, report_year)
            year_metadata["elapsed_s"] = round(time.time() - year_start_time, 2)
            file_metadata_list.append(year_metadata)
            yearly_frames.append(yearly_df)
            print(
                f"Extracted {report_year}.pdf: {year_metadata['rows_extracted']} rows across {year_metadata['pages']} pages "
                f"(pages without table: {len(year_metadata['pages_without_table'])}) in {year_metadata['elapsed_s']}s"
            )
        records_df = pd.concat(yearly_frames, ignore_index=True, sort=False)

    records_df["state_norm"] = records_df["state"].apply(normalize_state) if "state" in records_df.columns else None
    if "season" not in records_df.columns:
        records_df["season"] = None
    records_df["season_norm"] = (
        records_df["season"]
        .astype(str)
        .str.strip()
        .replace({"None": None, "nan": None, "": None, "-": None})
    )

    lat_parsed = records_df.get("latitude_raw", pd.Series([None] * len(records_df))).apply(parse_coordinate)
    lon_parsed = records_df.get("longitude_raw", pd.Series([None] * len(records_df))).apply(parse_coordinate)
    records_df["latitude"] = [parsed_item[0] for parsed_item in lat_parsed]
    records_df["lat_fmt"] = [parsed_item[1] for parsed_item in lat_parsed]
    records_df["longitude"] = [parsed_item[0] for parsed_item in lon_parsed]
    records_df["lon_fmt"] = [parsed_item[1] for parsed_item in lon_parsed]

    swapped_mask = (
        records_df["latitude"].between(INDIA_LON_MIN, INDIA_LON_MAX, inclusive="both")
        & records_df["longitude"].between(INDIA_LAT_MIN, INDIA_LAT_MAX, inclusive="both")
    )
    records_df["coords_swapped_detected"] = swapped_mask
    if swapped_mask.any():
        swapped_lat_backup = records_df.loc[swapped_mask, "latitude"].copy()
        records_df.loc[swapped_mask, "latitude"] = records_df.loc[swapped_mask, "longitude"]
        records_df.loc[swapped_mask, "longitude"] = swapped_lat_backup

    records_df["coords_valid_india"] = (
        records_df["latitude"].between(INDIA_LAT_MIN, INDIA_LAT_MAX, inclusive="both")
        & records_df["longitude"].between(INDIA_LON_MIN, INDIA_LON_MAX, inclusive="both")
    )

    chem_summary: list[dict] = []
    for raw_col in CHEM_RAW_COLS:
        clean_col = raw_col.replace("_raw", "")
        if raw_col not in records_df.columns:
            records_df[clean_col] = float("nan")
            records_df[f"{clean_col}_status"] = "not_in_schema"
            chem_summary.append(
                {"parameter": clean_col, "valid_pct": 0.0, "bdl_count": 0, "missing_pct": 100.0}
            )
            continue
        parsed_values = records_df[raw_col].apply(parse_chem_value)
        records_df[clean_col] = [parsed_item[0] for parsed_item in parsed_values]
        statuses = pd.Series([parsed_item[1] for parsed_item in parsed_values], index=records_df.index)
        records_df[f"{clean_col}_status"] = statuses
        total_count = len(records_df)
        valid_count = int((statuses == "valid").sum())
        bdl_count = int((statuses == "bdl").sum())
        missing_count = int((statuses == "missing").sum())
        unparseable_count = int((statuses == "unparseable").sum())
        chem_summary.append(
            {
                "parameter": clean_col,
                "valid_count": valid_count,
                "valid_pct": round(100.0 * valid_count / total_count, 2),
                "bdl_count": bdl_count,
                "missing_count": missing_count,
                "unparseable_count": unparseable_count,
            }
        )

    records_df.to_csv(output_csv_path, index=False)
    saved_parquet = False
    try:
        output_parquet_path = RAW_EXTRACTED_DIR / "cgwb_2019_2024_raw.parquet"
        records_df.to_parquet(output_parquet_path, index=False)
        saved_parquet = True
    except Exception:
        pass

    report_lines: list[str] = []
    report_lines.append("# CGWB 2019–2024 Groundwater Dataset Ingestion & Schema Audit\n")
    report_lines.append(f"- **Total raw rows extracted:** `{len(records_df):,}`")
    report_lines.append(f"- **Unique normalized States/UTs:** `{records_df['state_norm'].nunique(dropna=True)}`")
    report_lines.append(
        f"- **Rows with valid India coordinates (`lat ∈ [6,38], lon ∈ [68,98]`):** "
        f"`{int(records_df['coords_valid_india'].sum()):,}` ({100*records_df['coords_valid_india'].mean():.2f}%)"
    )
    report_lines.append(
        f"- **DMS coordinates parsed:** lat=`{int((records_df['lat_fmt']=='dms').sum()):,}`, "
        f"lon=`{int((records_df['lon_fmt']=='dms').sum()):,}`"
    )
    report_lines.append(f"- **Swapped Lat/Lon rows corrected:** `{int(swapped_mask.sum()):,}`")
    report_lines.append(f"- **Unified output:** `{output_csv_path}`" + (" (and Parquet)" if saved_parquet else ""))
    report_lines.append("")

    report_lines.append("## 1. Per-File Extraction Summary (2019–2024)\n")
    report_lines.append(
        "| Year File | Pages | Pages w/o Table | Rows Extracted | Valid India Coords | Has `Well_ID` | Has `Season` | Has `SiO2` | Has `TDS` |"
    )
    report_lines.append("|---|---:|---:|---:|---:|---|---|---|---|")
    for file_meta in file_metadata_list:
        file_subset_df = records_df[records_df["source_file"] == file_meta["file"]]
        has_well_id = (
            "Yes"
            if (
                "well_id" in file_subset_df.columns
                and file_subset_df["well_id"].notna().any()
                and (file_subset_df["well_id"].astype(str).str.strip() != "").any()
            )
            else "No"
        )
        has_season = "Yes" if file_subset_df["season_norm"].notna().any() else "No"
        sio2_pct = f"{100*(file_subset_df['sio2_status']=='valid').mean():.1f}%"
        tds_pct = f"{100*(file_subset_df['tds_status']=='valid').mean():.1f}%"
        valid_coord_count = int(file_subset_df["coords_valid_india"].sum())
        report_lines.append(
            f"| `{file_meta['file']}` | {file_meta['pages']} | {len(file_meta['pages_without_table'])} | "
            f"{file_meta['rows_extracted']:,} | {valid_coord_count:,} | {has_well_id} | {has_season} | "
            f"{sio2_pct} | {tds_pct} |"
        )
    report_lines.append("")

    report_lines.append("## 2. Parameter Availability & BDL Summary (All Years Combined)\n")
    report_lines.append("| Parameter | Valid Count | Valid (%) | BDL / `<x` Count | Missing | Unparseable |")
    report_lines.append("|---|---:|---:|---:|---:|---:|")
    for chem_stat in chem_summary:
        report_lines.append(
            f"| `{chem_stat['parameter']}` | {chem_stat.get('valid_count', 0):,} | {chem_stat['valid_pct']:.2f}% | "
            f"{chem_stat['bdl_count']:,} | {chem_stat.get('missing_count', 0):,} | "
            f"{chem_stat.get('unparseable_count', 0):,} |"
        )
    report_lines.append("")

    report_lines.append("## 3. Sample Counts by State/UT and Year\n")
    state_year_pivot = records_df.fillna({"state_norm": "UNKNOWN"}).pivot_table(
        index="state_norm", columns="source_year", values="source_page", aggfunc="count", fill_value=0
    )
    state_year_pivot["Total"] = state_year_pivot.sum(axis=1)
    state_year_pivot = state_year_pivot.sort_values("Total", ascending=False)
    year_columns = [col_name for col_name in state_year_pivot.columns if col_name != "Total"]
    report_lines.append("| State / UT | " + " | ".join(str(year_col) for year_col in year_columns) + " | Total |")
    report_lines.append("|---|" + "|".join(["---:"] * (len(year_columns) + 1)) + "|")
    for state_name, pivot_row in state_year_pivot.iterrows():
        formatted_values = " | ".join(f"{int(pivot_row[year_col]):,}" for year_col in year_columns)
        report_lines.append(f"| {state_name} | {formatted_values} | {int(pivot_row['Total']):,} |")
    report_lines.append("")

    if records_df["season_norm"].notna().any():
        report_lines.append("## 4. Season Breakdown (Where Reported)\n")
        season_counts = records_df["season_norm"].fillna("Not Specified").value_counts()
        report_lines.append("| Season | Count |")
        report_lines.append("|---|---:|")
        for season_label, sample_count in season_counts.items():
            report_lines.append(f"| {season_label} | {int(sample_count):,} |")
        report_lines.append("")

    OUT_REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Ingestion audit complete in {time.time() - start_time:.1f}s -> {OUT_REPORT}")


if __name__ == "__main__":
    run_ingestion_audit(from_csv="--from-csv" in sys.argv)
