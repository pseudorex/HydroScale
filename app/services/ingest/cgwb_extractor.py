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
    header_text = str(cell).strip()
    # Collapse multiple spaces inside line while preserving single newlines for lookup fallback
    collapsed_header = re.sub(r"[ \t]+", " ", header_text).lower()
    if collapsed_header in HEADER_ALIASES:
        return HEADER_ALIASES[collapsed_header]
    single_line_header = re.sub(r"\s+", " ", header_text).strip().lower()
    if single_line_header in HEADER_ALIASES:
        return HEADER_ALIASES[single_line_header]
    # Slugify unknown headers (e.g., Mn, Cu, Pb, Zn, Ni, Cd, Cr)
    slug = re.sub(r"[^a-z0-9]+", "_", single_line_header).strip("_")
    return slug or "unknown"


def _is_header_or_banner_row(row_cells: list[Any]) -> bool:
    first_cell = str(row_cells[0] or "").strip().lower()
    second_cell = str(row_cells[1] or "").strip().lower() if len(row_cells) > 1 else ""
    if first_cell.startswith("central ground water board"):
        return True
    if first_cell in {"well_id", "well id", "s. no.", "s.no", "sl_no"}:
        return True
    if second_cell in {"s. no.", "s.no", "year", "gems_id__w"}:
        return True
    return False


def parse_coordinate(raw_value: Any) -> tuple[float | None, str]:
    """Parse decimal degree or DMS coordinate string into decimal degrees and format tag."""
    if raw_value is None:
        return None, "missing"
    coord_text = str(raw_value).strip()
    if not coord_text or coord_text.lower() in {"-", "--", "na", "#n/a", "n/a", "null", "nil", "bdl"}:
        return None, "missing"
    # Direct float
    try:
        numeric_coord = float(coord_text)
        return numeric_coord, "decimal"
    except ValueError:
        pass
    # DMS format (e.g., 23°22'12")
    dms_match = DMS_PATTERN.match(coord_text)
    if dms_match:
        degrees, minutes, seconds, hemisphere = dms_match.groups()
        decimal_degrees = float(degrees) + float(minutes) / 60.0 + float(seconds) / 3600.0
        if hemisphere and hemisphere.upper() in {"S", "W"}:
            decimal_degrees = -decimal_degrees
        return decimal_degrees, "dms"
    return None, "unparseable"


def normalize_state(raw_value: Any) -> str | None:
    if raw_value is None:
        return None
    state_text = re.sub(r"\s+", " ", str(raw_value)).strip()
    if not state_text or state_text.lower() in {"-", "#n/a", "na", "null"}:
        return None
    lookup_key = state_text.lower()
    if lookup_key in STATE_NORMALIZATION:
        return STATE_NORMALIZATION[lookup_key]
    return state_text.title()


def _extract_page_chunk(
    chunk_args: tuple[str, int, int, int, list[str] | None]
) -> tuple[int, list[dict[str, Any]], list[int], int]:
    """Worker function extracting tables for pages [start_index, end_index)."""
    pdf_path_str, source_year, start_index, end_index, initial_columns = chunk_args
    pdf_document = pymupdf.open(pdf_path_str)
    pdf_name = Path(pdf_path_str).name
    canonical_columns = list(initial_columns) if initial_columns else None
    records: list[dict[str, Any]] = []
    pages_without_table: list[int] = []
    header_variants_seen: set[tuple[str, ...]] = set()

    for page_index in range(start_index, end_index):
        page = pdf_document[page_index]
        found_tables = page.find_tables()
        if not found_tables.tables:
            pages_without_table.append(page_index + 1)
            continue

        for pdf_table in found_tables.tables:
            extracted_rows = pdf_table.extract()
            if not extracted_rows:
                continue
            for table_row in extracted_rows:
                first_cell = str(table_row[0] or "").strip().lower()
                if first_cell.startswith("central ground water board"):
                    continue
                if _is_header_or_banner_row(table_row):
                    mapped_columns = [_norm_header(cell) for cell in table_row]
                    canonical_columns = mapped_columns
                    header_variants_seen.add(tuple(mapped_columns))
                    continue

                if canonical_columns is None:
                    continue

                row_values = list(table_row)
                if len(row_values) < len(canonical_columns):
                    row_values.extend([None] * (len(canonical_columns) - len(row_values)))
                elif len(row_values) > len(canonical_columns):
                    row_values = row_values[: len(canonical_columns)]

                if all(cell_value is None or str(cell_value).strip() == "" for cell_value in row_values):
                    continue

                record = dict(zip(canonical_columns, row_values))
                record["source_file"] = pdf_name
                record["source_year"] = source_year
                record["source_page"] = page_index + 1
                records.append(record)

    pdf_document.close()
    return start_index, records, pages_without_table, len(header_variants_seen)


def _detect_initial_columns(pdf_path: Path) -> tuple[int, list[str] | None]:
    pdf_document = pymupdf.open(pdf_path)
    total_pages = len(pdf_document)
    initial_columns: list[str] | None = None
    for page_index in range(min(3, total_pages)):
        found_tables = pdf_document[page_index].find_tables()
        if not found_tables.tables:
            continue
        for table_row in found_tables.tables[0].extract():
            if _is_header_or_banner_row(table_row) and not str(table_row[0] or "").strip().lower().startswith(
                "central ground water board"
            ):
                initial_columns = [_norm_header(cell) for cell in table_row]
                break
        if initial_columns:
            break
    pdf_document.close()
    return total_pages, initial_columns


def extract_pdf_year(
    pdf_path: Path, source_year: int, max_workers: int | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract all ruled tables from a single CGWB annual PDF using multiprocessing."""
    total_pages, initial_columns = _detect_initial_columns(pdf_path)
    worker_count = max_workers or min(12, max(1, (os.cpu_count() or 4) - 2))
    chunk_size = max(8, (total_pages + worker_count - 1) // worker_count)

    chunk_tasks = [
        (str(pdf_path), source_year, start_page, min(total_pages, start_page + chunk_size), initial_columns)
        for start_page in range(0, total_pages, chunk_size)
    ]

    chunk_results: list[tuple[int, list[dict[str, Any]], list[int], int]] = []
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(_extract_page_chunk, task_args) for task_args in chunk_tasks]
        for completed_future in as_completed(futures):
            chunk_results.append(completed_future.result())

    chunk_results.sort(key=lambda item: item[0])
    all_records: list[dict[str, Any]] = []
    pages_without_table: list[int] = []
    max_header_variants = 0
    for _, chunk_records, missing_pages, variant_count in chunk_results:
        all_records.extend(chunk_records)
        pages_without_table.extend(missing_pages)
        max_header_variants = max(max_header_variants, variant_count)

    extracted_df = pd.DataFrame(all_records)
    metadata = {
        "file": pdf_path.name,
        "pages": total_pages,
        "pages_without_table": sorted(pages_without_table),
        "rows_extracted": len(extracted_df),
        "columns": list(initial_columns or []),
        "header_variants_count": max_header_variants,
    }
    return extracted_df, metadata
