"""
Analytical Scaling, Corrosivity & CCPP Indices Service (Step 6).

Implements temperature-dependent aqueous carbonate thermodynamics and standard cooling-water
indices at scenario condenser temperatures T in {30, 35, 40, 45, 50} °C:
1. Exact ion-based Ionic Strength (mol/L) & temperature-adjusted Davies activity coefficients.
2. Plummer–Busenberg (1982) / Harned–Owen carbonate equilibrium constants (K1, K2, Ksp_calcite, Kw).
3. Langelier Saturation Index (LSI), Ryznar Stability Index (RSI), Puckorius Scaling Index (PSI),
   and temperature-independent Larson–Skold Corrosivity Index.
4. Vectorized closed-system Calcium Carbonate Precipitation Potential (CCPP, mg/L as CaCO3).
5. Risk tier classification (low / medium / high) and static-index implied CoC baseline for Step 7.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from app.services.qa.hydrochemical_qa import DEFAULT_DETECTION_LIMITS_MG_L

SCENARIO_TEMPERATURES_C: tuple[int, ...] = (30, 35, 40, 45, 50)

CACO3_MOLAR_MASS_MG_MOL = 100_086.9

# Ion properties: (molar_mass_mg_mol, charge_z)
ION_SPECIES_DATA: dict[str, tuple[float, int]] = {
    "ca": (40_078.0, 2),
    "mg": (24_305.0, 2),
    "na": (22_990.0, 1),
    "k": (39_098.0, 1),
    "hco3": (61_017.0, 1),
    "co3": (60_009.0, 2),
    "cl": (35_453.0, 1),
    "so4": (96_063.0, 2),
    "no3": (62_005.0, 1),
    "f": (18_998.0, 1),
}

LSI_MEDIUM_THRESHOLD = 0.0
LSI_HIGH_THRESHOLD = 0.5
LARSON_SKOLD_MEDIUM_THRESHOLD = 0.8
LARSON_SKOLD_HIGH_THRESHOLD = 1.2


def compute_ionic_strength_mol_l(records_df: pd.DataFrame) -> np.ndarray:
    """Compute solution ionic strength I = 0.5 * sum(c_i * z_i^2) in mol/L."""
    ionic_strength = np.zeros(len(records_df), dtype=float)
    for ion_name, (molar_mass_mg, charge) in ION_SPECIES_DATA.items():
        if ion_name in records_df.columns:
            conc_mg_l = pd.to_numeric(records_df[ion_name], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
            conc_mol_l = conc_mg_l / molar_mass_mg
            ionic_strength += 0.5 * conc_mol_l * (charge ** 2)
    return np.maximum(ionic_strength, 1e-6)


def compute_carbonate_equilibrium_constants(
    temperature_c: float,
) -> tuple[float, float, float, float, float]:
    """
    Return (K1, K2, Ksp_calcite, Kw, debye_huckel_A) at `temperature_c` (°C).

    Uses Plummer & Busenberg (1982) carbonate/calcite fits, Harned–Owen Kw, and
    Malmberg & Maryott water dielectric constant for the Debye–Hückel A parameter.
    """
    temp_kelvin = float(temperature_c) + 273.15
    log10_tk = np.log10(temp_kelvin)

    log_k1 = (
        -356.3094
        - 0.06091964 * temp_kelvin
        + 21834.37 / temp_kelvin
        + 126.8339 * log10_tk
        - 1_684_915.0 / (temp_kelvin ** 2)
    )
    log_k2 = (
        -107.8871
        - 0.03252849 * temp_kelvin
        + 5151.79 / temp_kelvin
        + 38.92561 * log10_tk
        - 563_713.9 / (temp_kelvin ** 2)
    )
    log_ksp = (
        -171.9065
        - 0.077993 * temp_kelvin
        + 2839.319 / temp_kelvin
        + 71.595 * log10_tk
    )
    log_kw = (
        -283.9710
        - 0.05069842 * temp_kelvin
        + 13323.0 / temp_kelvin
        + 102.24447 * log10_tk
        - 1_119_669.0 / (temp_kelvin ** 2)
    )

    dielectric_const = (
        87.740
        - 0.40008 * temperature_c
        + 9.398e-4 * (temperature_c ** 2)
        - 1.410e-6 * (temperature_c ** 3)
    )
    debye_huckel_a = float(1.82e6 * ((dielectric_const * temp_kelvin) ** -1.5))

    return float(10.0 ** log_k1), float(10.0 ** log_k2), float(10.0 ** log_ksp), float(10.0 ** log_kw), debye_huckel_a


def compute_davies_activity_coefficients(
    ionic_strength: np.ndarray,
    debye_huckel_a: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute monovalent (gamma_1) and divalent (gamma_2) activity coefficients via Davies equation.

    Caps effective ionic strength at 0.5 mol/L inside the Davies empirical correction so
    extreme coastal brines remain monotonic without sign inversion.
    """
    capped_ionic_strength = np.clip(ionic_strength, 1e-7, 0.5)
    sqrt_ionic_strength = np.sqrt(capped_ionic_strength)
    log10_gamma_1 = -debye_huckel_a * (sqrt_ionic_strength / (1.0 + sqrt_ionic_strength) - 0.3 * capped_ionic_strength)
    gamma_1 = 10.0 ** log10_gamma_1
    gamma_2 = gamma_1 ** 4
    return gamma_1, gamma_2


def _extract_positive_calcium_and_alkalinity(records_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly positive (ph, calcium_mol_l, alkalinity_eq_l) arrays."""
    ph_values = pd.to_numeric(records_df["ph"], errors="coerce").to_numpy(dtype=float)
    if np.isnan(ph_values).any():
        raise ValueError("Column 'ph' contains NaN values; run QA filtering before computing scaling indices.")

    ca_mg = pd.to_numeric(records_df["ca"], errors="coerce").to_numpy(dtype=float)
    hco3_mg = pd.to_numeric(records_df["hco3"], errors="coerce").to_numpy(dtype=float)
    co3_mg = (
        pd.to_numeric(records_df["co3"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "co3" in records_df.columns
        else np.zeros(len(records_df), dtype=float)
    )

    # Guard rare 0.0 entries with 0.5 * Detection Limit so log10 saturation math stays finite
    ca_guarded = np.where(ca_mg <= 0.0, 0.5 * DEFAULT_DETECTION_LIMITS_MG_L["ca"], ca_mg)
    hco3_guarded = np.where(hco3_mg <= 0.0, 0.5 * DEFAULT_DETECTION_LIMITS_MG_L["hco3"], hco3_mg)
    co3_guarded = np.clip(co3_mg, 0.0, None)

    calcium_mol_l = ca_guarded / ION_SPECIES_DATA["ca"][0]
    alkalinity_eq_l = (
        hco3_guarded / ION_SPECIES_DATA["hco3"][0]
        + 2.0 * co3_guarded / ION_SPECIES_DATA["co3"][0]
    )
    return ph_values, calcium_mol_l, alkalinity_eq_l


def _solve_vectorized_ccpp_mg_l(
    ph_initial: np.ndarray,
    calcium_initial_mol: np.ndarray,
    alkalinity_initial_eq: np.ndarray,
    gamma_1: np.ndarray,
    gamma_2: np.ndarray,
    k1: float,
    k2: float,
    ksp: float,
    kw: float,
    outer_iters: int = 30,
    inner_iters: int = 28,
) -> np.ndarray:
    """
    Vectorized closed-system CCPP (mg/L as CaCO3) via nested bisection on precipitated CaCO3 x.

    Preserves exact solution acidity while bringing Ca * CO3 * gamma_2^2 to Ksp(T).
    Positive values indicate CaCO3 precipitation potential; negative values indicate dissolution.
    """
    k1_apparent = k1 / gamma_1
    k2_apparent = k2 * gamma_1 / gamma_2
    kw_apparent = kw / gamma_1

    h_activity_init = 10.0 ** (-ph_initial)
    h_conc_init = h_activity_init / gamma_1
    oh_conc_init = kw_apparent / h_activity_init
    denom_init = h_activity_init ** 2 + k1_apparent * h_activity_init + k1_apparent * k2_apparent
    alpha1_init = (k1_apparent * h_activity_init) / denom_init
    alpha2_init = (k1_apparent * k2_apparent) / denom_init

    carbonate_alk_init = np.maximum(alkalinity_initial_eq - oh_conc_init + h_conc_init, 1e-8)
    total_carbonate_init = carbonate_alk_init / np.maximum(alpha1_init + 2.0 * alpha2_init, 1e-12)

    lower_precip_mol = np.full(len(ph_initial), -0.05, dtype=float)
    upper_precip_mol = np.minimum(calcium_initial_mol, total_carbonate_init) * (1.0 - 1e-7)
    log_ksp = np.log10(ksp)

    def _equilibrium_ph_for_alkalinity(target_alk: np.ndarray, total_c: np.ndarray) -> np.ndarray:
        ph_low = np.full(len(target_alk), 2.0, dtype=float)
        ph_high = np.full(len(target_alk), 13.0, dtype=float)
        for _ in range(inner_iters):
            ph_mid = 0.5 * (ph_low + ph_high)
            h_act = 10.0 ** (-ph_mid)
            denom = h_act ** 2 + k1_apparent * h_act + k1_apparent * k2_apparent
            alk_calc = (
                total_c * (k1_apparent * h_act + 2.0 * k1_apparent * k2_apparent) / denom
                + kw_apparent / h_act
                - h_act / gamma_1
            )
            too_acidic = alk_calc < target_alk
            ph_low = np.where(too_acidic, ph_mid, ph_low)
            ph_high = np.where(too_acidic, ph_high, ph_mid)
        return 0.5 * (ph_low + ph_high)

    for _ in range(outer_iters):
        mid_precip = 0.5 * (lower_precip_mol + upper_precip_mol)
        ca_remaining = np.maximum(calcium_initial_mol - mid_precip, 1e-15)
        ct_remaining = np.maximum(total_carbonate_init - mid_precip, 1e-15)
        alk_remaining = alkalinity_initial_eq - 2.0 * mid_precip

        ph_eq = _equilibrium_ph_for_alkalinity(alk_remaining, ct_remaining)
        h_act_eq = 10.0 ** (-ph_eq)
        denom_eq = h_act_eq ** 2 + k1_apparent * h_act_eq + k1_apparent * k2_apparent
        co3_conc_eq = ct_remaining * (k1_apparent * k2_apparent) / denom_eq
        log_iap = np.log10(np.maximum((gamma_2 ** 2) * ca_remaining * co3_conc_eq, 1e-30))

        # log_iap > log_ksp means still supersaturated -> need MORE precipitation (raise lower bound)
        supersaturated = log_iap > log_ksp
        lower_precip_mol = np.where(supersaturated, mid_precip, lower_precip_mol)
        upper_precip_mol = np.where(supersaturated, upper_precip_mol, mid_precip)

    precip_mol_l = 0.5 * (lower_precip_mol + upper_precip_mol)
    return precip_mol_l * CACO3_MOLAR_MASS_MG_MOL


def classify_lsi_scaling_risk(lsi_values: np.ndarray) -> np.ndarray:
    """Classify LSI into low (<0.0), medium (0.0 to <0.5), or high (>=0.5) scaling risk."""
    return np.where(
        lsi_values >= LSI_HIGH_THRESHOLD,
        "high",
        np.where(lsi_values >= LSI_MEDIUM_THRESHOLD, "medium", "low"),
    )


def compute_larson_skold_index(records_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Larson–Skold Corrosivity Index = (Cl_meq + SO4_meq) / (HCO3_meq + CO3_meq)
    and classify into low (<0.8), medium (0.8-1.2), or high (>1.2) corrosion risk.
    """
    cl_mg = pd.to_numeric(records_df["cl"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
    so4_mg = (
        pd.to_numeric(records_df["so4"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
        if "so4" in records_df.columns
        else np.zeros(len(records_df), dtype=float)
    )
    hco3_mg = pd.to_numeric(records_df["hco3"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
    co3_mg = (
        pd.to_numeric(records_df["co3"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
        if "co3" in records_df.columns
        else np.zeros(len(records_df), dtype=float)
    )

    hco3_guarded = np.where(hco3_mg <= 0.0, 0.5 * DEFAULT_DETECTION_LIMITS_MG_L["hco3"], hco3_mg)

    cl_meq = cl_mg / 35.453
    so4_meq = so4_mg / 48.0315
    alk_meq = hco3_guarded / 61.017 + co3_mg / 30.0045

    larson_skold = (cl_meq + so4_meq) / np.maximum(alk_meq, 1e-6)
    corrosion_risk = np.where(
        larson_skold > LARSON_SKOLD_HIGH_THRESHOLD,
        "high",
        np.where(larson_skold >= LARSON_SKOLD_MEDIUM_THRESHOLD, "medium", "low"),
    )
    return larson_skold, corrosion_risk


def compute_indices_at_temperature(
    records_df: pd.DataFrame,
    temperature_c: float,
    ionic_strength: np.ndarray | None = None,
    compute_ccpp: bool = True,
) -> pd.DataFrame:
    """
    Compute pHs, LSI, RSI, PSI, implied safe CoC (LSI=0), scaling risk, and optionally CCPP
    at a specified condenser temperature `temperature_c` (°C).
    """
    if ionic_strength is None:
        ionic_strength = compute_ionic_strength_mol_l(records_df)

    ph_values, calcium_mol_l, alkalinity_eq_l = _extract_positive_calcium_and_alkalinity(records_df)
    k1, k2, ksp, kw, debye_huckel_a = compute_carbonate_equilibrium_constants(temperature_c)
    gamma_1, gamma_2 = compute_davies_activity_coefficients(ionic_strength, debye_huckel_a)

    # Convert total alkalinity to effective HCO3- activity/concentration per Standard Methods 2330B
    h_activity = 10.0 ** (-ph_values)
    k2_apparent = k2 * gamma_1 / gamma_2
    oh_conc = (kw / gamma_1) / h_activity
    h_conc = h_activity / gamma_1
    hco3_effective_mol = np.maximum(
        (alkalinity_eq_l - oh_conc + h_conc) / (1.0 + 2.0 * k2_apparent / h_activity),
        1e-7,
    )

    pk2 = -np.log10(k2)
    pksp = -np.log10(ksp)
    pf_monovalent = -np.log10(gamma_1)
    pf_divalent = -np.log10(gamma_2)

    phs = pk2 - pksp - np.log10(calcium_mol_l) - np.log10(hco3_effective_mol) + pf_monovalent + pf_divalent
    lsi = ph_values - phs
    rsi = 2.0 * phs - ph_values

    alk_mg_caco3 = np.maximum(alkalinity_eq_l * 50_043.45, 1.0)
    ph_eq_puckorius = 1.465 * np.log10(alk_mg_caco3) + 4.54
    psi = 2.0 * phs - ph_eq_puckorius

    # Naive static-index implied CoC where LSI(CoC) = 0 under linear concentration (constant pH)
    lsi_implied_safe_coc = np.clip(10.0 ** (-lsi / 2.0), 1.0, 20.0)
    scaling_risk = classify_lsi_scaling_risk(lsi)

    temp_tag = f"{int(round(temperature_c))}c" if float(temperature_c).is_integer() else f"{temperature_c:.1f}c"
    indices_df = pd.DataFrame(index=records_df.index)
    indices_df[f"phs_{temp_tag}"] = np.round(phs, 4)
    indices_df[f"lsi_{temp_tag}"] = np.round(lsi, 4)
    indices_df[f"rsi_{temp_tag}"] = np.round(rsi, 4)
    indices_df[f"psi_{temp_tag}"] = np.round(psi, 4)
    indices_df[f"lsi_safe_coc_{temp_tag}"] = np.round(lsi_implied_safe_coc, 3)
    indices_df[f"scaling_risk_{temp_tag}"] = scaling_risk

    if compute_ccpp:
        ccpp_mg_l = _solve_vectorized_ccpp_mg_l(
            ph_initial=ph_values,
            calcium_initial_mol=calcium_mol_l,
            alkalinity_initial_eq=alkalinity_eq_l,
            gamma_1=gamma_1,
            gamma_2=gamma_2,
            k1=k1,
            k2=k2,
            ksp=ksp,
            kw=kw,
        )
        indices_df[f"ccpp_{temp_tag}"] = np.round(ccpp_mg_l, 3)

    return indices_df


def compute_all_analytical_indices(
    records_df: pd.DataFrame,
    temperatures_c: Sequence[float] = SCENARIO_TEMPERATURES_C,
    compute_ccpp: bool = True,
) -> pd.DataFrame:
    """
    Append ionic strength, hardness/alkalinity, Larson–Skold index, and temperature-dependent
    LSI/RSI/PSI/CCPP/risk columns across all scenario temperatures to a copy of `records_df`.
    """
    result_df = records_df.copy()
    ionic_strength = compute_ionic_strength_mol_l(result_df)
    larson_skold, corrosion_risk = compute_larson_skold_index(result_df)

    ca_mg = pd.to_numeric(result_df["ca"], errors="coerce").fillna(0.0).clip(lower=0.0)
    mg_mg = pd.to_numeric(result_df["mg"], errors="coerce").fillna(0.0).clip(lower=0.0)
    hco3_mg = pd.to_numeric(result_df["hco3"], errors="coerce").fillna(0.0).clip(lower=0.0)
    co3_mg = (
        pd.to_numeric(result_df["co3"], errors="coerce").fillna(0.0).clip(lower=0.0)
        if "co3" in result_df.columns
        else 0.0
    )

    result_df["ionic_strength_mol_l"] = np.round(ionic_strength, 6)
    result_df["total_hardness_caco3"] = np.round(2.497 * ca_mg + 4.118 * mg_mg, 2)
    result_df["total_alkalinity_caco3"] = np.round(0.8202 * hco3_mg + 1.6664 * co3_mg, 2)
    result_df["larson_skold"] = np.round(larson_skold, 4)
    result_df["corrosion_risk"] = corrosion_risk

    temp_frames = [
        compute_indices_at_temperature(
            result_df,
            temperature_c=temp_c,
            ionic_strength=ionic_strength,
            compute_ccpp=compute_ccpp,
        )
        for temp_c in temperatures_c
    ]
    return pd.concat([result_df, *temp_frames], axis=1)
