"""
Hydrochemical Quality Assurance (QA) Pipeline for CGWB Groundwater Records.

Implements:
1. Below-Detection-Limit (BDL) replacement at 0.5 * Detection Limit.
2. Physical plausibility filtering (India coordinates, pH bounds, EC > 0, non-negative ions).
3. Ionic Charge-Balance Error (CBE%) in meq/L with +/-5% and +/-10% cut-off flags.
4. Secondary ion imputation via MICE (IterativeImputer), preserving SiO2 for geology-based RF.
5. Multivariate anomaly flagging via Isolation Forest on log-transformed ion chemistry.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

# Equivalent weights (atomic/molecular mass / |charge|) for mg/L -> meq/L
CATION_EQ_WEIGHTS: dict[str, float] = {
    "ca": 20.039,   # 40.078 / 2
    "mg": 12.1525,  # 24.305 / 2
    "na": 22.990,   # 22.990 / 1
    "k": 39.098,    # 39.098 / 1
}

ANION_EQ_WEIGHTS: dict[str, float] = {
    "hco3": 61.017,   # 61.017 / 1
    "co3": 30.0045,   # 60.009 / 2
    "cl": 35.453,     # 35.453 / 1
    "so4": 48.0315,   # 96.063 / 2
    "no3": 62.005,    # 62.005 / 1
    "f": 18.998,      # 18.998 / 1
}

# Standard fallback detection limits (mg/L) when raw text says "BDL", "ND", or "Traces"
DEFAULT_DETECTION_LIMITS_MG_L: dict[str, float] = {
    "co3": 1.0,
    "so4": 1.0,
    "no3": 0.5,
    "mg": 1.0,
    "k": 0.5,
    "f": 0.05,
    "sio2": 0.5,
    "ca": 1.0,
    "na": 1.0,
    "hco3": 1.0,
    "cl": 1.0,
}

MAJOR_IONS: tuple[str, ...] = ("ca", "mg", "na", "k", "hco3", "co3", "cl", "so4", "no3", "f")
CORE_REQUIRED_IONS: tuple[str, ...] = ("ph", "ec", "ca", "mg", "na", "k", "hco3", "cl")
MICE_COLS: tuple[str, ...] = ("ph", "ec", "ca", "mg", "na", "k", "hco3", "co3", "cl", "so4", "no3", "f")

LT_PATTERN = re.compile(r"^<\s*(\d+(?:\.\d+)?)$")


def parse_bdl_replacement(raw_value: Any, parameter: str) -> float:
    """Return 0.5 * DL for '<X' strings or standard fallback detection limits."""
    if raw_value is not None:
        less_than_match = LT_PATTERN.match(str(raw_value).strip())
        if less_than_match:
            return 0.5 * float(less_than_match.group(1))
    detection_limit = DEFAULT_DETECTION_LIMITS_MG_L.get(parameter, 1.0)
    return 0.5 * detection_limit


def resolve_bdl_values(records_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace BDL-flagged ion values with 0.5 * detection limit."""
    resolved_df = records_df.copy()
    bdl_counts: dict[str, int] = {}
    for ion_name in (*MAJOR_IONS, "sio2"):
        status_column = f"{ion_name}_status"
        raw_column = f"{ion_name}_raw"
        if status_column not in resolved_df.columns or ion_name not in resolved_df.columns:
            bdl_counts[ion_name] = 0
            continue
        bdl_mask = resolved_df[status_column] == "bdl"
        bdl_count = int(bdl_mask.sum())
        bdl_counts[ion_name] = bdl_count
        if bdl_count > 0:
            if raw_column in resolved_df.columns:
                resolved_df.loc[bdl_mask, ion_name] = resolved_df.loc[bdl_mask, raw_column].apply(
                    lambda cell_value, target_ion=ion_name: parse_bdl_replacement(cell_value, target_ion)
                )
            else:
                resolved_df.loc[bdl_mask, ion_name] = 0.5 * DEFAULT_DETECTION_LIMITS_MG_L.get(ion_name, 1.0)
    return resolved_df, bdl_counts


def filter_physical_validity(records_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply geographic, core-ion completeness, and physical plausibility filters."""
    attrition: dict[str, int] = {"raw_total": len(records_df)}

    valid_coords_mask = records_df["coords_valid_india"].fillna(False).astype(bool)
    coords_valid_df = records_df[valid_coords_mask].copy()
    attrition["valid_india_coords"] = len(coords_valid_df)

    # Require core ions present so CBE isn't computed on empty rows
    core_ions_mask = coords_valid_df[list(CORE_REQUIRED_IONS)].notna().all(axis=1)
    core_ions_df = coords_valid_df[core_ions_mask].copy()
    attrition["core_ions_present"] = len(core_ions_df)

    # Physical bounds: pH in [3, 12], EC > 0, no negative ion concentrations
    valid_ph_mask = core_ions_df["ph"].between(3.0, 12.0, inclusive="both")
    valid_ec_mask = core_ions_df["ec"] > 0.0
    non_negative_mask = pd.Series(True, index=core_ions_df.index)
    for ion_name in MAJOR_IONS:
        if ion_name in core_ions_df.columns:
            ion_values = core_ions_df[ion_name]
            non_negative_mask &= ion_values.isna() | (ion_values >= 0.0)
    if "sio2" in core_ions_df.columns:
        non_negative_mask &= core_ions_df["sio2"].isna() | (core_ions_df["sio2"] >= 0.0)

    physical_df = core_ions_df[valid_ph_mask & valid_ec_mask & non_negative_mask].copy()
    attrition["physically_plausible"] = len(physical_df)
    attrition["removed_negative_or_bad_ph_ec"] = len(core_ions_df) - len(physical_df)
    return physical_df, attrition


def compute_ionic_charge_balance(records_df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """
    Compute sum of cations (meq/L), sum of anions (meq/L), and CBE (%).
    Missing secondary ions (e.g. CO3, SO4, NO3, F) contribute 0 meq/L in measured CBE.
    """
    result_df = records_df.copy()
    cations_meq = pd.Series(0.0, index=result_df.index)
    for ion_name, eq_weight in CATION_EQ_WEIGHTS.items():
        if ion_name in result_df.columns:
            cations_meq += result_df[ion_name].fillna(0.0) / eq_weight

    anions_meq = pd.Series(0.0, index=result_df.index)
    for ion_name, eq_weight in ANION_EQ_WEIGHTS.items():
        if ion_name in result_df.columns:
            anions_meq += result_df[ion_name].fillna(0.0) / eq_weight

    total_meq = cations_meq + anions_meq
    cbe_percent = np.where(total_meq > 0.0, 100.0 * (cations_meq - anions_meq) / total_meq, np.nan)

    result_df[f"{prefix}cations_meq"] = cations_meq
    result_df[f"{prefix}anions_meq"] = anions_meq
    result_df[f"{prefix}cbe_pct"] = cbe_percent
    result_df[f"{prefix}passes_cbe_10pct"] = pd.Series(cbe_percent, index=result_df.index).abs() <= 10.0
    result_df[f"{prefix}passes_cbe_5pct"] = pd.Series(cbe_percent, index=result_df.index).abs() <= 5.0
    return result_df


def impute_secondary_ions_mice(
    records_df: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Impute missing secondary ions (CO3, SO4, NO3, F) via MICE with non-negativity constraint.
    SiO2 is intentionally excluded so Step 3 estimates it via geology-informed Random Forest.
    """
    imputed_df = records_df.copy()
    available_cols = [col_name for col_name in MICE_COLS if col_name in imputed_df.columns]
    imputed_counts: dict[str, int] = {}
    for col_name in available_cols:
        missing_mask = imputed_df[col_name].isna()
        imputed_counts[col_name] = int(missing_mask.sum())
        imputed_df[f"{col_name}_is_mice_imputed"] = missing_mask

    if sum(imputed_counts.values()) == 0:
        return imputed_df, imputed_counts

    mice_imputer = IterativeImputer(
        max_iter=15,
        min_value=0.0,
        random_state=random_state,
        sample_posterior=False,
    )
    imputed_array = mice_imputer.fit_transform(imputed_df[available_cols])
    imputed_df[available_cols] = imputed_array
    return imputed_df, imputed_counts


def detect_iforest_outliers(
    records_df: pd.DataFrame,
    fit_mask: pd.Series | None = None,
    contamination: float = 0.01,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Flag multivariate hydrochemical anomalies using Isolation Forest on
    pH + log1p(EC) + log1p(major ions).
    """
    flagged_df = records_df.copy()
    feature_cols = [col_name for col_name in MICE_COLS if col_name in flagged_df.columns]
    feature_matrix = flagged_df[feature_cols].copy()
    for col_name in feature_cols:
        if col_name != "ph":
            feature_matrix[col_name] = np.log1p(np.clip(feature_matrix[col_name].astype(float), 0.0, None))

    if fit_mask is not None and int(fit_mask.sum()) >= 50:
        fit_feature_matrix = feature_matrix.loc[fit_mask]
    else:
        fit_feature_matrix = feature_matrix

    isolation_forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    isolation_forest.fit(fit_feature_matrix)
    predictions = isolation_forest.predict(feature_matrix)  # -1 = outlier, 1 = inlier
    anomaly_scores = isolation_forest.decision_function(feature_matrix)

    flagged_df["is_outlier_iforest"] = predictions == -1
    flagged_df["iforest_score"] = anomaly_scores
    return flagged_df
