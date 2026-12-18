"""Unit tests for hydrochemical QA: BDL handling, CBE meq/L math, physical bounds, and MICE."""

from __future__ import annotations

import pandas as pd
import pytest

from app.services.qa.hydrochemical_qa import (
    compute_ionic_charge_balance,
    detect_iforest_outliers,
    filter_physical_validity,
    impute_secondary_ions_mice,
    parse_bdl_replacement,
    resolve_bdl_values,
)


def test_parse_bdl_replacement():
    assert parse_bdl_replacement("<5", "mg") == pytest.approx(2.5)
    assert parse_bdl_replacement("<0.20", "no3") == pytest.approx(0.10)
    assert parse_bdl_replacement("Traces", "co3") == pytest.approx(0.5)
    assert parse_bdl_replacement("BDL", "so4") == pytest.approx(0.5)


def test_ionic_charge_balance_exact_zero():
    # 2 meq/L Ca (40.078 mg/L) + 2 meq/L HCO3 (122.034 mg/L) -> CBE = 0%
    df = pd.DataFrame([{"ca": 40.078, "mg": 0.0, "na": 0.0, "k": 0.0, "hco3": 122.034, "co3": 0.0, "cl": 0.0, "so4": 0.0, "no3": 0.0, "f": 0.0}])
    res = compute_ionic_charge_balance(df)
    assert res["cations_meq"].iloc[0] == pytest.approx(2.0, abs=1e-4)
    assert res["anions_meq"].iloc[0] == pytest.approx(2.0, abs=1e-4)
    assert res["cbe_pct"].iloc[0] == pytest.approx(0.0, abs=1e-4)
    assert bool(res["passes_cbe_5pct"].iloc[0]) is True
    assert bool(res["passes_cbe_10pct"].iloc[0]) is True


def test_filter_physical_validity_rejects_negative_and_bad_coords():
    df = pd.DataFrame([
        {"coords_valid_india": True, "ph": 7.5, "ec": 500.0, "ca": 40.0, "mg": 20.0, "na": 30.0, "k": 2.0, "hco3": 200.0, "cl": 40.0, "so4": 10.0},
        {"coords_valid_india": True, "ph": 7.5, "ec": 500.0, "ca": 40.0, "mg": -197.0, "na": 30.0, "k": 2.0, "hco3": 200.0, "cl": 40.0, "so4": 10.0},
        {"coords_valid_india": False, "ph": 7.5, "ec": 500.0, "ca": 40.0, "mg": 20.0, "na": 30.0, "k": 2.0, "hco3": 200.0, "cl": 40.0, "so4": 10.0},
    ])
    clean, attrition = filter_physical_validity(df)
    assert len(clean) == 1
    assert attrition["removed_negative_or_bad_ph_ec"] == 1


def test_bdl_mice_and_iforest_pipeline():
    rows = []
    for i in range(60):
        rows.append({
            "coords_valid_india": True,
            "ph": 7.4 + (i % 5) * 0.1,
            "ec": 600.0 + i * 5.0,
            "ca": 45.0,
            "mg": 22.0,
            "na": 40.0,
            "k": 3.0,
            "hco3": 220.0,
            "co3": None if i % 10 == 0 else 0.0,
            "co3_status": "bdl" if i % 10 == 0 else "valid",
            "co3_raw": "Traces" if i % 10 == 0 else "0",
            "cl": 50.0,
            "so4": None if i == 1 else 30.0,
            "no3": 10.0,
            "f": 0.4,
        })
    # Inject one extreme chemical outlier
    rows[0]["ec"] = 90000.0
    rows[0]["cl"] = 45000.0

    df = pd.DataFrame(rows)
    df, bdl_counts = resolve_bdl_values(df)
    assert bdl_counts["co3"] == 6
    df, mice_counts = impute_secondary_ions_mice(df)
    assert mice_counts["so4"] == 1
    assert (df["so4"] >= 0.0).all()

    df_out = detect_iforest_outliers(df, contamination=0.02)
    assert bool(df_out.loc[0, "is_outlier_iforest"]) is True
