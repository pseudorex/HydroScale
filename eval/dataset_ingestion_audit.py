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


def parse_chem_value(val: object) -> tuple[float | None, str]:
    """Return numeric float (or None) and status: valid, bdl, missing, or unparseable."""
    if val is None:
        return None, "missing"
    s = str(val).strip()
    if not s or s.lower() in {"-", "--", "─", "na", "#n/a", "n/a", "n.a.", "n.a", "null", "nil", "nan"}:
        return None, "missing"
    if BDL_RE.match(s):
        return None, "bdl"
    s_clean = s.replace(",", "").strip().rstrip(".")
    try:
        return float(s_clean), "valid"
    except ValueError:
        return None, "unparseable"


def run_ingestion_audit(from_csv: bool = False) -> None:
    """Execute ingestion/normalization and emit the Markdown audit report."""
    t0 = time.time()
    RAW_EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RAW_EXTRACTED_DIR / "cgwb_2019_2024_raw.csv"

    file_metas: list[dict] = []
    if from_csv and out_csv.exists():
        print(f"Re-auditing from existing extracted CSV: {out_csv}")
        df = pd.read_csv(out_csv, low_memory=False)
        for yr in CGWB_YEARS:
            fname = f"{yr}.pdf"
            sub = df[df["source_file"] == fname]
            pages_seen = int(sub["source_page"].max()) if len(sub) else 0
            file_metas.append(
                {"file": fname, "pages": pages_seen, "pages_without_table": [], "rows_extracted": len(sub)}
            )
    else:
        dfs: list[pd.DataFrame] = []
        for yr in CGWB_YEARS:
            pdf_path = RAW_PDF_DIR / f"{yr}.pdf"
            if not pdf_path.exists():
                print(f"[WARN] Missing {pdf_path}")
                continue
            t_yr = time.time()
            df_yr, meta = extract_pdf_year(pdf_path, yr)
            meta["elapsed_s"] = round(time.time() - t_yr, 2)
            file_metas.append(meta)
            dfs.append(df_yr)
            print(
                f"Extracted {yr}.pdf: {meta['rows_extracted']} rows across {meta['pages']} pages "
                f"(pages without table: {len(meta['pages_without_table'])}) in {meta['elapsed_s']}s"
            )
        df = pd.concat(dfs, ignore_index=True, sort=False)

    df["state_norm"] = df["state"].apply(normalize_state) if "state" in df.columns else None
    if "season" not in df.columns:
        df["season"] = None
    df["season_norm"] = (
        df["season"]
        .astype(str)
        .str.strip()
        .replace({"None": None, "nan": None, "": None, "-": None})
    )

    lat_parsed = df.get("latitude_raw", pd.Series([None] * len(df))).apply(parse_coordinate)
    lon_parsed = df.get("longitude_raw", pd.Series([None] * len(df))).apply(parse_coordinate)
    df["latitude"] = [x[0] for x in lat_parsed]
    df["lat_fmt"] = [x[1] for x in lat_parsed]
    df["longitude"] = [x[0] for x in lon_parsed]
    df["lon_fmt"] = [x[1] for x in lon_parsed]

    swapped_mask = (
        df["latitude"].between(INDIA_LON_MIN, INDIA_LON_MAX, inclusive="both")
        & df["longitude"].between(INDIA_LAT_MIN, INDIA_LAT_MAX, inclusive="both")
    )
    df["coords_swapped_detected"] = swapped_mask
    if swapped_mask.any():
        lat_tmp = df.loc[swapped_mask, "latitude"].copy()
        df.loc[swapped_mask, "latitude"] = df.loc[swapped_mask, "longitude"]
        df.loc[swapped_mask, "longitude"] = lat_tmp

    df["coords_valid_india"] = (
        df["latitude"].between(INDIA_LAT_MIN, INDIA_LAT_MAX, inclusive="both")
        & df["longitude"].between(INDIA_LON_MIN, INDIA_LON_MAX, inclusive="both")
    )

    chem_summary: list[dict] = []
    for raw_col in CHEM_RAW_COLS:
        clean_col = raw_col.replace("_raw", "")
        if raw_col not in df.columns:
            df[clean_col] = float("nan")
            df[f"{clean_col}_status"] = "not_in_schema"
            chem_summary.append(
                {"parameter": clean_col, "valid_pct": 0.0, "bdl_count": 0, "missing_pct": 100.0}
            )
            continue
        parsed = df[raw_col].apply(parse_chem_value)
        df[clean_col] = [x[0] for x in parsed]
        statuses = pd.Series([x[1] for x in parsed], index=df.index)
        df[f"{clean_col}_status"] = statuses
        n_total = len(df)
        n_valid = int((statuses == "valid").sum())
        n_bdl = int((statuses == "bdl").sum())
        n_miss = int((statuses == "missing").sum())
        n_unp = int((statuses == "unparseable").sum())
        chem_summary.append(
            {
                "parameter": clean_col,
                "valid_count": n_valid,
                "valid_pct": round(100.0 * n_valid / n_total, 2),
                "bdl_count": n_bdl,
                "missing_count": n_miss,
                "unparseable_count": n_unp,
            }
        )

    df.to_csv(out_csv, index=False)
    saved_parquet = False
    try:
        out_pq = RAW_EXTRACTED_DIR / "cgwb_2019_2024_raw.parquet"
        df.to_parquet(out_pq, index=False)
        saved_parquet = True
    except Exception:
        pass

    lines: list[str] = []
    lines.append("# CGWB 2019–2024 Groundwater Dataset Ingestion & Schema Audit\n")
    lines.append(f"- **Total raw rows extracted:** `{len(df):,}`")
    lines.append(f"- **Unique normalized States/UTs:** `{df['state_norm'].nunique(dropna=True)}`")
    lines.append(
        f"- **Rows with valid India coordinates (`lat ∈ [6,38], lon ∈ [68,98]`):** "
        f"`{int(df['coords_valid_india'].sum()):,}` ({100*df['coords_valid_india'].mean():.2f}%)"
    )
    lines.append(
        f"- **DMS coordinates parsed:** lat=`{int((df['lat_fmt']=='dms').sum()):,}`, "
        f"lon=`{int((df['lon_fmt']=='dms').sum()):,}`"
    )
    lines.append(f"- **Swapped Lat/Lon rows corrected:** `{int(swapped_mask.sum()):,}`")
    lines.append(f"- **Unified output:** `{out_csv}`" + (" (and Parquet)" if saved_parquet else ""))
    lines.append("")

    lines.append("## 1. Per-File Extraction Summary (2019–2024)\n")
    lines.append(
        "| Year File | Pages | Pages w/o Table | Rows Extracted | Valid India Coords | Has `Well_ID` | Has `Season` | Has `SiO2` | Has `TDS` |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---|---|---|")
    for m in file_metas:
        sub = df[df["source_file"] == m["file"]]
        has_wid = (
            "Yes"
            if (
                "well_id" in sub.columns
                and sub["well_id"].notna().any()
                and (sub["well_id"].astype(str).str.strip() != "").any()
            )
            else "No"
        )
        has_sea = "Yes" if sub["season_norm"].notna().any() else "No"
        has_sio2 = f"{100*(sub['sio2_status']=='valid').mean():.1f}%"
        has_tds = f"{100*(sub['tds_status']=='valid').mean():.1f}%"
        valid_c = int(sub["coords_valid_india"].sum())
        lines.append(
            f"| `{m['file']}` | {m['pages']} | {len(m['pages_without_table'])} | {m['rows_extracted']:,} | "
            f"{valid_c:,} | {has_wid} | {has_sea} | {has_sio2} | {has_tds} |"
        )
    lines.append("")

    lines.append("## 2. Parameter Availability & BDL Summary (All Years Combined)\n")
    lines.append("| Parameter | Valid Count | Valid (%) | BDL / `<x` Count | Missing | Unparseable |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for cs in chem_summary:
        lines.append(
            f"| `{cs['parameter']}` | {cs.get('valid_count', 0):,} | {cs['valid_pct']:.2f}% | "
            f"{cs['bdl_count']:,} | {cs.get('missing_count', 0):,} | {cs.get('unparseable_count', 0):,} |"
        )
    lines.append("")

    lines.append("## 3. Sample Counts by State/UT and Year\n")
    piv = df.fillna({"state_norm": "UNKNOWN"}).pivot_table(
        index="state_norm", columns="source_year", values="source_page", aggfunc="count", fill_value=0
    )
    piv["Total"] = piv.sum(axis=1)
    piv = piv.sort_values("Total", ascending=False)
    years = [c for c in piv.columns if c != "Total"]
    lines.append("| State / UT | " + " | ".join(str(y) for y in years) + " | Total |")
    lines.append("|---|" + "|".join(["---:"] * (len(years) + 1)) + "|")
    for st, row in piv.iterrows():
        vals = " | ".join(f"{int(row[y]):,}" for y in years)
        lines.append(f"| {st} | {vals} | {int(row['Total']):,} |")
    lines.append("")

    if df["season_norm"].notna().any():
        lines.append("## 4. Season Breakdown (Where Reported)\n")
        sc = df["season_norm"].fillna("Not Specified").value_counts()
        lines.append("| Season | Count |")
        lines.append("|---|---:|")
        for k, v in sc.items():
            lines.append(f"| {k} | {int(v):,} |")
        lines.append("")

    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Ingestion audit complete in {time.time() - t0:.1f}s -> {OUT_REPORT}")


if __name__ == "__main__":
    run_ingestion_audit(from_csv="--from-csv" in sys.argv)
