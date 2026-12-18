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


def parse_bdl_replacement(raw_val: Any, param: str) -> float:
    """Return 0.5 * DL for '<X' strings or standard fallback detection limits."""
    if raw_val is not None:
        m = LT_PATTERN.match(str(raw_val).strip())
        if m:
            return 0.5 * float(m.group(1))
    dl = DEFAULT_DETECTION_LIMITS_MG_L.get(param, 1.0)
    return 0.5 * dl


def resolve_bdl_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace BDL-flagged ion values with 0.5 * detection limit."""
    out = df.copy()
    bdl_counts: dict[str, int] = {}
    for ion in (*MAJOR_IONS, "sio2"):
        status_col = f"{ion}_status"
        raw_col = f"{ion}_raw"
        if status_col not in out.columns or ion not in out.columns:
            bdl_counts[ion] = 0
            continue
        mask = out[status_col] == "bdl"
        count = int(mask.sum())
        bdl_counts[ion] = count
        if count > 0:
            if raw_col in out.columns:
                out.loc[mask, ion] = out.loc[mask, raw_col].apply(
                    lambda v, p=ion: parse_bdl_replacement(v, p)
                )
            else:
                out.loc[mask, ion] = 0.5 * DEFAULT_DETECTION_LIMITS_MG_L.get(ion, 1.0)
    return out, bdl_counts


def filter_physical_validity(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply geographic, core-ion completeness, and physical plausibility filters."""
    attrition: dict[str, int] = {"raw_total": len(df)}

    m_coords = df["coords_valid_india"].fillna(False).astype(bool)
    df_coords = df[m_coords].copy()
    attrition["valid_india_coords"] = len(df_coords)

    # Require core ions present so CBE isn't computed on empty rows
    m_core = df_coords[list(CORE_REQUIRED_IONS)].notna().all(axis=1)
    df_core = df_coords[m_core].copy()
    attrition["core_ions_present"] = len(df_core)

    # Physical bounds: pH in [3, 12], EC > 0, no negative ion concentrations
    m_ph = df_core["ph"].between(3.0, 12.0, inclusive="both")
    m_ec = df_core["ec"] > 0.0
    m_non_neg = pd.Series(True, index=df_core.index)
    for ion in MAJOR_IONS:
        if ion in df_core.columns:
            col_vals = df_core[ion]
            m_non_neg &= col_vals.isna() | (col_vals >= 0.0)
    if "sio2" in df_core.columns:
        m_non_neg &= df_core["sio2"].isna() | (df_core["sio2"] >= 0.0)

    df_phys = df_core[m_ph & m_ec & m_non_neg].copy()
    attrition["physically_plausible"] = len(df_phys)
    attrition["removed_negative_or_bad_ph_ec"] = len(df_core) - len(df_phys)
    return df_phys, attrition


def compute_ionic_charge_balance(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """
    Compute sum of cations (meq/L), sum of anions (meq/L), and CBE (%).
    Missing secondary ions (e.g. CO3, SO4, NO3, F) contribute 0 meq/L in measured CBE.
    """
    out = df.copy()
    cations = pd.Series(0.0, index=out.index)
    for ion, eq_w in CATION_EQ_WEIGHTS.items():
        if ion in out.columns:
            cations += out[ion].fillna(0.0) / eq_w

    anions = pd.Series(0.0, index=out.index)
    for ion, eq_w in ANION_EQ_WEIGHTS.items():
        if ion in out.columns:
            anions += out[ion].fillna(0.0) / eq_w

    denom = cations + anions
    cbe = np.where(denom > 0.0, 100.0 * (cations - anions) / denom, np.nan)

    out[f"{prefix}cations_meq"] = cations
    out[f"{prefix}anions_meq"] = anions
    out[f"{prefix}cbe_pct"] = cbe
    out[f"{prefix}passes_cbe_10pct"] = pd.Series(cbe, index=out.index).abs() <= 10.0
    out[f"{prefix}passes_cbe_5pct"] = pd.Series(cbe, index=out.index).abs() <= 5.0
    return out


def impute_secondary_ions_mice(
    df: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Impute missing secondary ions (CO3, SO4, NO3, F) via MICE with non-negativity constraint.
    SiO2 is intentionally excluded so Step 3 estimates it via geology-informed Random Forest.
    """
    out = df.copy()
    cols = [c for c in MICE_COLS if c in out.columns]
    imputed_counts: dict[str, int] = {}
    for c in cols:
        miss_mask = out[c].isna()
        imputed_counts[c] = int(miss_mask.sum())
        out[f"{c}_is_mice_imputed"] = miss_mask

    if sum(imputed_counts.values()) == 0:
        return out, imputed_counts

    imputer = IterativeImputer(
        max_iter=15,
        min_value=0.0,
        random_state=random_state,
        sample_posterior=False,
    )
    imputed_arr = imputer.fit_transform(out[cols])
    out[cols] = imputed_arr
    return out, imputed_counts


def detect_iforest_outliers(
    df: pd.DataFrame,
    fit_mask: pd.Series | None = None,
    contamination: float = 0.01,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Flag multivariate hydrochemical anomalies using Isolation Forest on
    pH + log1p(EC) + log1p(major ions).
    """
    out = df.copy()
    feat_cols = [c for c in MICE_COLS if c in out.columns]
    X = out[feat_cols].copy()
    for c in feat_cols:
        if c != "ph":
            X[c] = np.log1p(np.clip(X[c].astype(float), 0.0, None))

    if fit_mask is not None and int(fit_mask.sum()) >= 50:
        X_fit = X.loc[fit_mask]
    else:
        X_fit = X

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_fit)
    preds = iso.predict(X)  # -1 = outlier, 1 = inlier
    scores = iso.decision_function(X)

    out["is_outlier_iforest"] = preds == -1
    out["iforest_score"] = scores
    return out
