"""
CGWB 2019-2024 Groundwater Quality PDF Extractor & Schema Normalizer.

Extracts ruled groundwater-quality tables from annual CGWB PDFs using PyMuPDF,
normalizes varying column schemas across years (including swapped Lat/Lon order,
repeating headers/banners, DMS coordinate parsing, and state name standardization),
and emits records ready for hydrochemical QA without modifying source PDFs.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf

# Canonical column names mapped from year-specific header strings
HEADER_ALIASES: dict[str, str] = {
    "well_id": "well_id",
    "well id": "well_id",
    "gems_id__w": "well_id",
    "s. no.": "s_no",
    "s.no": "s_no",
    "sl_no": "s_no",
    "state": "state",
    "state/ ut": "state",
    "district": "district",
    "block": "block",
    "taluka": "block",
    "block/ taluka": "block",
    "village": "location",
    "site": "location",
    "location": "location",
    "station name/ location": "location",
    "latitude": "latitude_raw",
    "latitude (dd)": "latitude_raw",
    "longitude": "longitude_raw",
    "longitude\n(dd)": "longitude_raw",
    "longitude (dd)": "longitude_raw",
    "year": "year",
    "season": "season",
    "ph": "ph_raw",
    "ec": "ec_raw",
    "ec in μs/cm": "ec_raw",
    "ec in µs/cm": "ec_raw",
    "ec (µs/cm at": "ec_raw",
    "ec\n(µ s/cm at 25\n° c)": "ec_raw",
    "tds": "tds_raw",
    "tds\n(mg/l)": "tds_raw",
    "co3": "co3_raw",
    "co3 (mg/l)": "co3_raw",
    "co3\n(mg/l)": "co3_raw",
    "hco3": "hco3_raw",
    "hco3\n(mg/l)": "hco3_raw",
    "total\nalkalinity\n(mg/l)": "total_alk_raw",
    "cl": "cl_raw",
    "cl (mg/l)": "cl_raw",
    "cl\n(mg/l)": "cl_raw",
    "so4": "so4_raw",
    "so4\n(mg/l)": "so4_raw",
    "no3": "no3_raw",
    "no3\n(mg/l)": "no3_raw",
    "po4": "po4_raw",
    "po4\n(mg/l)": "po4_raw",
    "th": "th_raw",
    "total hardness": "th_raw",
    "total\nhardness\n(mg/l)": "th_raw",
    "ca": "ca_raw",
    "ca (mg/l)": "ca_raw",
    "ca\n(mg/l)": "ca_raw",
    "mg": "mg_raw",
    "mg (mg/l)": "mg_raw",
    "mg\n(mg/l)": "mg_raw",
    "na": "na_raw",
    "na (mg/l)": "na_raw",
    "na\n(mg/l)": "na_raw",
    "k": "k_raw",
    "k (mg/l)": "k_raw",
    "k\n(mg/l)": "k_raw",
    "f": "f_raw",
    "f (mg/l)": "f_raw",
    "f\n(mg/l)": "f_raw",
    "sio2": "sio2_raw",
    "sio2\n(mg/l)": "sio2_raw",
    "fe (ppm)": "fe_raw",
    "fe\n(mg/l)": "fe_raw",
    "as (ppb)": "as_ppb_raw",
    "as\n(ppb)": "as_ppb_raw",
    "u(ppb)": "u_ppb_raw",
    "u_ppb_": "u_ppb_raw",
    "u (ppb)": "u_ppb_raw",
    "u\n(ppb)": "u_ppb_raw",
}

STATE_NORMALIZATION: dict[str, str] = {
    "a&n islands": "Andaman & Nicobar Islands",
    "andaman & nicobar islands": "Andaman & Nicobar Islands",
    "a.p.": "Andhra Pradesh",
    "andhra pradesh": "Andhra Pradesh",
    "orissa": "Odisha",
    "odisha": "Odisha",
    "pondicherry": "Puducherry",
    "puducherry": "Puducherry",
    "ut of puducherry": "Puducherry",
    "jammu & kashmir": "Jammu & Kashmir",
    "jammu and kashmir": "Jammu & Kashmir",
    "j&k": "Jammu & Kashmir",
    "dadra & nagar haveli": "Dadra & Nagar Haveli and Daman & Diu",
    "dadra and nagar": "Dadra & Nagar Haveli and Daman & Diu",
    "dadra and nagar hav": "Dadra & Nagar Haveli and Daman & Diu",
    "dadra and nagar haveli": "Dadra & Nagar Haveli and Daman & Diu",
    "daman & diu": "Dadra & Nagar Haveli and Daman & Diu",
    "daman and diu": "Dadra & Nagar Haveli and Daman & Diu",
    "diu": "Dadra & Nagar Haveli and Daman & Diu",
    "dadra & nagar haveli and daman & diu": "Dadra & Nagar Haveli and Daman & Diu",
    "chattisgarh": "Chhattisgarh",
    "chhattisgarh": "Chhattisgarh",
    "uttaranchal": "Uttarakhand",
    "uttrakhand": "Uttarakhand",
    "uttarakhand": "Uttarakhand",
    "himanchal pradesh": "Himachal Pradesh",
    "hp": "Himachal Pradesh",
    "himachal pradesh": "Himachal Pradesh",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "nct of delhi": "Delhi",
    "chandigarh ut": "Chandigarh",
    "chandigarh": "Chandigarh",
    "telengana": "Telangana",
    "telangana": "Telangana",
    "tamilnadu": "Tamil Nadu",
    "tamil nadu": "Tamil Nadu",
    "m p": "Madhya Pradesh",
    "mp": "Madhya Pradesh",
    "madhya pradesh": "Madhya Pradesh",
    "u.p": "Uttar Pradesh",
    "u p": "Uttar Pradesh",
    "up": "Uttar Pradesh",
    "uttar pradesh": "Uttar Pradesh",
    "wb": "West Bengal",
    "west bengal": "West Bengal",
}

DMS_PATTERN = re.compile(
    r"""^\s*(\d{1,3})\s*[°ºd]\s*(\d{1,2})\s*['’′]\s*(\d{1,2}(?:\.\d+)?)\s*["”″]?\s*([NSEW])?\s*$""",
    re.IGNORECASE,
)


def _norm_header(cell: Any) -> str:
    if cell is None:
        return ""
    text = str(cell).strip()
    # Collapse multiple spaces inside line while preserving single newlines for lookup fallback
    cleaned = re.sub(r"[ \t]+", " ", text).lower()
    if cleaned in HEADER_ALIASES:
        return HEADER_ALIASES[cleaned]
    one_line = re.sub(r"\s+", " ", text).strip().lower()
    if one_line in HEADER_ALIASES:
        return HEADER_ALIASES[one_line]
    # Slugify unknown headers (e.g., Mn, Cu, Pb, Zn, Ni, Cd, Cr)
    slug = re.sub(r"[^a-z0-9]+", "_", one_line).strip("_")
    return slug or "unknown"


def _is_header_or_banner_row(row: list[Any]) -> bool:
    first = str(row[0] or "").strip().lower()
    second = str(row[1] or "").strip().lower() if len(row) > 1 else ""
    if first.startswith("central ground water board"):
        return True
    if first in {"well_id", "well id", "s. no.", "s.no", "sl_no"}:
        return True
    if second in {"s. no.", "s.no", "year", "gems_id__w"}:
        return True
    return False


def parse_coordinate(val: Any) -> tuple[float | None, str]:
    """Parse decimal degree or DMS coordinate string into decimal degrees and format tag."""
    if val is None:
        return None, "missing"
    s = str(val).strip()
    if not s or s.lower() in {"-", "--", "na", "#n/a", "n/a", "null", "nil", "bdl"}:
        return None, "missing"
    # Direct float
    try:
        num = float(s)
        return num, "decimal"
    except ValueError:
        pass
    # DMS format (e.g., 23°22'12")
    m = DMS_PATTERN.match(s)
    if m:
        deg, mins, secs, hemi = m.groups()
        dd = float(deg) + float(mins) / 60.0 + float(secs) / 3600.0
        if hemi and hemi.upper() in {"S", "W"}:
            dd = -dd
        return dd, "dms"
    return None, "unparseable"


def normalize_state(val: Any) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val)).strip()
    if not s or s.lower() in {"-", "#n/a", "na", "null"}:
        return None
    key = s.lower()
    if key in STATE_NORMALIZATION:
        return STATE_NORMALIZATION[key]
    return s.title()


def _extract_page_chunk(
    args: tuple[str, int, int, int, list[str] | None]
) -> tuple[int, list[dict[str, Any]], list[int], int]:
    """Worker function extracting tables for pages [start_idx, end_idx)."""
    pdf_path_str, source_year, start_idx, end_idx, initial_cols = args
    doc = pymupdf.open(pdf_path_str)
    pdf_name = Path(pdf_path_str).name
    canonical_cols = list(initial_cols) if initial_cols else None
    records: list[dict[str, Any]] = []
    pages_without_table: list[int] = []
    header_variants_seen: set[tuple[str, ...]] = set()

    for page_idx in range(start_idx, end_idx):
        page = doc[page_idx]
        tables = page.find_tables()
        if not tables.tables:
            pages_without_table.append(page_idx + 1)
            continue

        for tbl in tables.tables:
            rows = tbl.extract()
            if not rows:
                continue
            for r in rows:
                first_cell = str(r[0] or "").strip().lower()
                if first_cell.startswith("central ground water board"):
                    continue
                if _is_header_or_banner_row(r):
                    mapped = [_norm_header(c) for c in r]
                    canonical_cols = mapped
                    header_variants_seen.add(tuple(mapped))
                    continue

                if canonical_cols is None:
                    continue

                row_vals = list(r)
                if len(row_vals) < len(canonical_cols):
                    row_vals.extend([None] * (len(canonical_cols) - len(row_vals)))
                elif len(row_vals) > len(canonical_cols):
                    row_vals = row_vals[: len(canonical_cols)]

                if all(v is None or str(v).strip() == "" for v in row_vals):
                    continue

                rec = dict(zip(canonical_cols, row_vals))
                rec["source_file"] = pdf_name
                rec["source_year"] = source_year
                rec["source_page"] = page_idx + 1
                records.append(rec)

    doc.close()
    return start_idx, records, pages_without_table, len(header_variants_seen)


def _detect_initial_columns(pdf_path: Path) -> tuple[int, list[str] | None]:
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    initial_cols: list[str] | None = None
    for page_idx in range(min(3, total_pages)):
        tables = doc[page_idx].find_tables()
        if not tables.tables:
            continue
        for r in tables.tables[0].extract():
            if _is_header_or_banner_row(r) and not str(r[0] or "").strip().lower().startswith("central ground water board"):
                initial_cols = [_norm_header(c) for c in r]
                break
        if initial_cols:
            break
    doc.close()
    return total_pages, initial_cols


def extract_pdf_year(
    pdf_path: Path, source_year: int, max_workers: int | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract all ruled tables from a single CGWB annual PDF using multiprocessing."""
    total_pages, initial_cols = _detect_initial_columns(pdf_path)
    workers = max_workers or min(12, max(1, (os.cpu_count() or 4) - 2))
    chunk_size = max(8, (total_pages + workers - 1) // workers)

    tasks = [
        (str(pdf_path), source_year, s, min(total_pages, s + chunk_size), initial_cols)
        for s in range(0, total_pages, chunk_size)
    ]

    chunk_results: list[tuple[int, list[dict[str, Any]], list[int], int]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_extract_page_chunk, t) for t in tasks]
        for fut in as_completed(futures):
            chunk_results.append(fut.result())

    chunk_results.sort(key=lambda x: x[0])
    all_records: list[dict[str, Any]] = []
    pages_without_table: list[int] = []
    variants = 0
    for _, recs, missing_pgs, vcnt in chunk_results:
        all_records.extend(recs)
        pages_without_table.extend(missing_pgs)
        variants = max(variants, vcnt)

    df = pd.DataFrame(all_records)
    meta = {
        "file": pdf_path.name,
        "pages": total_pages,
        "pages_without_table": sorted(pages_without_table),
        "rows_extracted": len(df),
        "columns": list(initial_cols or []),
        "header_variants_count": variants,
    }
    return df, meta
