"""Unit tests for Step 6 analytical scaling, corrosivity, and CCPP indices."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.chemistry.analytical_indices import (
    SCENARIO_TEMPERATURES_C,
    compute_all_analytical_indices,
    compute_carbonate_equilibrium_constants,
    compute_indices_at_temperature,
    compute_ionic_strength_mol_l,
    compute_larson_skold_index,
)


def _make_reference_waters_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Scaling hard groundwater
            {"ph": 7.8, "ca": 80.0, "mg": 30.0, "na": 60.0, "k": 4.0, "hco3": 280.0, "co3": 0.0, "cl": 70.0, "so4": 40.0, "no3": 10.0, "f": 0.5},
            # Soft aggressive/corrosive groundwater
            {"ph": 6.5, "ca": 20.0, "mg": 8.0, "na": 45.0, "k": 2.0, "hco3": 60.0, "co3": 0.0, "cl": 90.0, "so4": 50.0, "no3": 5.0, "f": 0.2},
            # Rare zero-Ca / zero-HCO3 edge case (should stay finite via 0.5*DL guard)
            {"ph": 7.2, "ca": 0.0, "mg": 5.0, "na": 20.0, "k": 1.0, "hco3": 0.0, "co3": 0.0, "cl": 30.0, "so4": 10.0, "no3": 2.0, "f": 0.1},
        ]
    )


def test_carbonate_constants_at_25c():
    k1, k2, ksp, kw, debye_a = compute_carbonate_equilibrium_constants(25.0)
    assert -np.log10(k1) == pytest.approx(6.352, abs=0.01)
    assert -np.log10(k2) == pytest.approx(10.329, abs=0.01)
    assert -np.log10(ksp) == pytest.approx(8.480, abs=0.01)
    assert -np.log10(kw) == pytest.approx(14.000, abs=0.01)
    assert debye_a == pytest.approx(0.509, abs=0.01)


def test_temperature_monotonicity_and_index_identities():
    waters_df = _make_reference_waters_df()
    all_df = compute_all_analytical_indices(waters_df, temperatures_c=SCENARIO_TEMPERATURES_C)

    # Exact algebraic relationship RSI = 2*pHs - pH and LSI = pH - pHs
    for temp_c in SCENARIO_TEMPERATURES_C:
        temp_tag = f"{temp_c}c"
        np.testing.assert_allclose(
            all_df[f"lsi_{temp_tag}"],
            all_df["ph"] - all_df[f"phs_{temp_tag}"],
            atol=1e-3,
        )
        np.testing.assert_allclose(
            all_df[f"rsi_{temp_tag}"],
            2.0 * all_df[f"phs_{temp_tag}"] - all_df["ph"],
            atol=1e-3,
        )

    # As condenser T rises 30 -> 50 °C, pHs decreases while LSI and CCPP increase
    assert all_df.loc[0, "phs_50c"] < all_df.loc[0, "phs_30c"]
    assert all_df.loc[0, "lsi_50c"] > all_df.loc[0, "lsi_30c"]
    assert all_df.loc[0, "ccpp_50c"] > all_df.loc[0, "ccpp_30c"]

    # Sign consistency between LSI and CCPP
    assert all_df.loc[0, "lsi_40c"] > 0.0 and all_df.loc[0, "ccpp_40c"] > 0.0
    assert all_df.loc[1, "lsi_40c"] < 0.0 and all_df.loc[1, "ccpp_40c"] < 0.0

    # Zero-Ca / zero-HCO3 row stays finite with no NaNs
    numeric_cols = [col for col in all_df.columns if not col.startswith("scaling_risk") and col != "corrosion_risk"]
    assert np.isfinite(all_df[numeric_cols].to_numpy(dtype=float)).all()


def test_ccpp_is_near_zero_at_exact_saturation_ph():
    water_df = _make_reference_waters_df().iloc[[0]].copy()
    ionic_strength = compute_ionic_strength_mol_l(water_df)
    at_40c = compute_indices_at_temperature(water_df, temperature_c=40.0, ionic_strength=ionic_strength)
    water_df.loc[0, "ph"] = float(at_40c.loc[0, "phs_40c"])

    saturated_df = compute_indices_at_temperature(water_df, temperature_c=40.0, ionic_strength=ionic_strength)
    assert saturated_df.loc[0, "lsi_40c"] == pytest.approx(0.0, abs=0.02)
    assert saturated_df.loc[0, "ccpp_40c"] == pytest.approx(0.0, abs=1.0)


def test_larson_skold_index_and_risk_tiers():
    test_df = pd.DataFrame(
        [
            {"cl": 10.0, "so4": 10.0, "hco3": 300.0, "co3": 0.0},   # low (<0.8)
            {"cl": 100.0, "so4": 96.063, "hco3": 305.085, "co3": 0.0},  # ~0.96 medium
            {"cl": 354.53, "so4": 192.126, "hco3": 122.034, "co3": 0.0},  # >1.2 high
        ]
    )
    larson_skold, risk = compute_larson_skold_index(test_df)
    assert list(risk) == ["low", "medium", "high"]
    assert larson_skold[0] < 0.8
    assert 0.8 <= larson_skold[1] <= 1.2
    assert larson_skold[2] > 1.2
