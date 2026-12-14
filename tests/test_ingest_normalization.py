"""Unit tests for CGWB ingestion normalization and parsing utilities."""

from __future__ import annotations

import pytest

from app.services.ingest.cgwb_extractor import normalize_state, parse_coordinate
from eval.dataset_ingestion_audit import parse_chem_value


def test_parse_coordinate_decimal_and_dms():
    val_dec, fmt_dec = parse_coordinate("22.376073")
    assert fmt_dec == "decimal"
    assert val_dec == pytest.approx(22.376073, abs=1e-6)

    val_dms, fmt_dms = parse_coordinate("23°22'12\"")
    assert fmt_dms == "dms"
    assert val_dms == pytest.approx(23.37, abs=1e-4)

    val_miss, fmt_miss = parse_coordinate("#N/A")
    assert val_miss is None and fmt_miss == "missing"


def test_normalize_state_variants():
    assert normalize_state("Tamilnadu") == "Tamil Nadu"
    assert normalize_state("M P") == "Madhya Pradesh"
    assert normalize_state("U.P") == "Uttar Pradesh"
    assert normalize_state("Orissa") == "Odisha"
    assert normalize_state("A&N Islands") == "Andaman & Nicobar Islands"


def test_parse_chem_value_bdl_and_typos():
    assert parse_chem_value("BDL") == (None, "bdl")
    assert parse_chem_value("<0.1") == (None, "bdl")
    assert parse_chem_value("Traces") == (None, "bdl")
    assert parse_chem_value("─") == (None, "missing")
    assert parse_chem_value("N.A.") == (None, "missing")
    assert parse_chem_value("23.73.") == (23.73, "valid")
