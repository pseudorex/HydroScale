"""Unit tests for CGWB ingestion normalization and parsing utilities."""

from __future__ import annotations

import pytest

from app.services.ingest.cgwb_extractor import normalize_state, parse_coordinate
from eval.dataset_ingestion_audit import parse_chem_value


def test_parse_coordinate_decimal_and_dms():
    decimal_value, decimal_format = parse_coordinate("22.376073")
    assert decimal_format == "decimal"
    assert decimal_value == pytest.approx(22.376073, abs=1e-6)

    dms_value, dms_format = parse_coordinate("23°22'12\"")
    assert dms_format == "dms"
    assert dms_value == pytest.approx(23.37, abs=1e-4)

    missing_value, missing_format = parse_coordinate("#N/A")
    assert missing_value is None and missing_format == "missing"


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
