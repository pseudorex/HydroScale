"""
Compositional Log-Ratio Transforms (CLR & ILR) for Major Hydrochemical Ions (Step 5).

Implements:
1. Post-BDL zero replacement (0.5 * Detection Limit) on {Ca, Mg, Na, K, HCO3, Cl, SO4, NO3}
   before log transformation to prevent ln(0) singularities.
2. Simplex closure in either meq/L (stoichiometric equivalent basis, default) or mg/L.
3. Centered Log-Ratio (CLR, D=8 coordinates) and orthonormal Helmert Isometric Log-Ratio
   (ILR, D-1=7 coordinates) plus exact inverse transforms.
4. Fold-safe `CompositionalLogRatioTransformer` with optional training-fold standardization
   for leak-free downstream clustering and spatial ML ablations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from app.services.qa.hydrochemical_qa import (
    ANION_EQ_WEIGHTS,
    CATION_EQ_WEIGHTS,
    DEFAULT_DETECTION_LIMITS_MG_L,
)

COMPOSITIONAL_IONS: tuple[str, ...] = ("ca", "mg", "na", "k", "hco3", "cl", "so4", "no3")

ION_EQ_WEIGHTS: dict[str, float] = {**CATION_EQ_WEIGHTS, **ANION_EQ_WEIGHTS}

UnitBasis = Literal["meq_l", "mg_l"]


def build_helmert_basis(dimension: int) -> np.ndarray:
    """
    Construct the orthonormal Helmert contrast matrix of shape (dimension - 1, dimension).

    Rows are unit-norm orthogonal vectors orthogonal to the all-ones vector, matching the
    canonical ILR basis so ||ILR(x)||_2 == ||CLR(x)||_2 (Aitchison isometry).
    """
    if dimension < 2:
        raise ValueError(f"Helmert basis requires dimension >= 2, got {dimension}.")

    basis_matrix = np.zeros((dimension - 1, dimension), dtype=float)
    for row_index in range(dimension - 1):
        part_count = row_index + 1
        scale_factor = np.sqrt(1.0 / (part_count * (part_count + 1)))
        basis_matrix[row_index, :part_count] = scale_factor
        basis_matrix[row_index, part_count] = -part_count * scale_factor
    return basis_matrix


def prepare_positive_ion_matrix(
    records_df: pd.DataFrame,
    ions: tuple[str, ...] = COMPOSITIONAL_IONS,
    unit_basis: UnitBasis = "meq_l",
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Extract major ion matrix, replace values <= 0 with 0.5 * Detection Limit,
    and optionally convert mg/L -> meq/L before simplex closure.
    """
    missing_ions = [ion_name for ion_name in ions if ion_name not in records_df.columns]
    if missing_ions:
        raise ValueError(f"Missing required compositional ion columns: {missing_ions}")
    if unit_basis not in {"meq_l", "mg_l"}:
        raise ValueError(f"Unsupported unit_basis '{unit_basis}'; expected 'meq_l' or 'mg_l'.")

    ion_matrix = np.empty((len(records_df), len(ions)), dtype=float)
    zero_replacement_counts: dict[str, int] = {}

    for col_index, ion_name in enumerate(ions):
        numeric_values = pd.to_numeric(records_df[ion_name], errors="coerce").to_numpy(dtype=float)
        if np.isnan(numeric_values).any():
            raise ValueError(
                f"Column '{ion_name}' contains NaN values; run BDL & MICE QA before ILR/CLR transforms."
            )

        non_positive_mask = numeric_values <= 0.0
        zero_replacement_counts[ion_name] = int(non_positive_mask.sum())
        if non_positive_mask.any():
            half_detection_limit = 0.5 * DEFAULT_DETECTION_LIMITS_MG_L.get(ion_name, 1.0)
            numeric_values = np.where(non_positive_mask, half_detection_limit, numeric_values)

        if unit_basis == "meq_l":
            equivalent_weight = ION_EQ_WEIGHTS[ion_name]
            numeric_values = numeric_values / equivalent_weight

        ion_matrix[:, col_index] = numeric_values

    return ion_matrix, zero_replacement_counts


def apply_closure(positive_matrix: np.ndarray) -> np.ndarray:
    """Close strictly positive rows onto the unit simplex (row sums == 1.0)."""
    matrix = np.asarray(positive_matrix, dtype=float)
    if np.any(matrix <= 0.0):
        raise ValueError("Simplex closure requires all entries to be strictly positive (> 0).")
    row_totals = matrix.sum(axis=1, keepdims=True)
    return matrix / row_totals


def compute_clr_array(positive_matrix: np.ndarray) -> np.ndarray:
    """Compute Centered Log-Ratio (CLR) coordinates of shape (n_samples, n_ions)."""
    closed_matrix = apply_closure(positive_matrix)
    log_matrix = np.log(closed_matrix)
    geometric_mean_log = log_matrix.mean(axis=1, keepdims=True)
    return log_matrix - geometric_mean_log


def compute_ilr_array(positive_matrix: np.ndarray) -> np.ndarray:
    """Compute Isometric Log-Ratio (ILR) coordinates of shape (n_samples, n_ions - 1)."""
    clr_matrix = compute_clr_array(positive_matrix)
    helmert_basis = build_helmert_basis(clr_matrix.shape[1])
    return clr_matrix @ helmert_basis.T


def invert_ilr_to_simplex(ilr_matrix: np.ndarray) -> np.ndarray:
    """Invert ILR coordinates back to closed simplex proportions of shape (n_samples, D)."""
    ilr_array = np.asarray(ilr_matrix, dtype=float)
    dimension = ilr_array.shape[1] + 1
    helmert_basis = build_helmert_basis(dimension)
    clr_reconstructed = ilr_array @ helmert_basis
    return apply_closure(np.exp(clr_reconstructed))


def compute_ilr_clr_columns(
    records_df: pd.DataFrame,
    ions: tuple[str, ...] = COMPOSITIONAL_IONS,
    unit_basis: UnitBasis = "meq_l",
    include_closure: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Append `clr_<ion>` and `ilr_1..ilr_{D-1}` columns to a copy of `records_df`.

    Strictly replaces <= 0 values with 0.5 * Detection Limit prior to log-ratio evaluation.
    """
    positive_matrix, zero_counts = prepare_positive_ion_matrix(
        records_df,
        ions=ions,
        unit_basis=unit_basis,
    )
    clr_matrix = compute_clr_array(positive_matrix)
    ilr_matrix = compute_ilr_array(positive_matrix)

    result_df = records_df.copy()
    if include_closure:
        closed_matrix = apply_closure(positive_matrix)
        for col_index, ion_name in enumerate(ions):
            result_df[f"comp_frac_{ion_name}"] = closed_matrix[:, col_index]

    for col_index, ion_name in enumerate(ions):
        result_df[f"clr_{ion_name}"] = clr_matrix[:, col_index]

    for coord_index in range(ilr_matrix.shape[1]):
        result_df[f"ilr_{coord_index + 1}"] = ilr_matrix[:, coord_index]

    return result_df, zero_counts


@dataclass
class CompositionalLogRatioTransformer:
    """
    Fold-safe ILR/CLR feature transformer for downstream clustering and ML pipelines.

    When `standardize=True`, z-score mean/std scaling is fitted strictly on `train_df`
    and reused on held-out `transform(test_df)` calls to avoid distribution leakage.
    """

    ions: tuple[str, ...] = COMPOSITIONAL_IONS
    unit_basis: UnitBasis = "meq_l"
    transform_type: Literal["ilr", "clr"] = "ilr"
    standardize: bool = False

    scaler_: StandardScaler | None = field(default=None, init=False, repr=False)
    feature_names_: list[str] = field(default_factory=list, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def _extract_raw_log_ratios(self, input_df: pd.DataFrame) -> np.ndarray:
        positive_matrix, _ = prepare_positive_ion_matrix(
            input_df,
            ions=self.ions,
            unit_basis=self.unit_basis,
        )
        if self.transform_type == "ilr":
            return compute_ilr_array(positive_matrix)
        if self.transform_type == "clr":
            return compute_clr_array(positive_matrix)
        raise ValueError(f"Unsupported transform_type '{self.transform_type}'; expected 'ilr' or 'clr'.")

    def fit(self, train_df: pd.DataFrame) -> CompositionalLogRatioTransformer:
        """Fit feature schema (and optional StandardScaler) strictly on `train_df`."""
        raw_ratios = self._extract_raw_log_ratios(train_df)
        if self.transform_type == "ilr":
            self.feature_names_ = [f"ilr_{idx + 1}" for idx in range(raw_ratios.shape[1])]
        else:
            self.feature_names_ = [f"clr_{ion_name}" for ion_name in self.ions]

        if self.standardize:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(raw_ratios)
        else:
            self.scaler_ = None

        self.is_fitted_ = True
        return self

    def transform(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """Transform `input_df` into compositional log-ratio features using fitted state."""
        if not self.is_fitted_:
            raise RuntimeError("CompositionalLogRatioTransformer must be fitted before calling transform().")

        raw_ratios = self._extract_raw_log_ratios(input_df)
        if self.scaler_ is not None:
            transformed_values = self.scaler_.transform(raw_ratios)
        else:
            transformed_values = raw_ratios

        return pd.DataFrame(transformed_values, columns=self.feature_names_, index=input_df.index)

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on `train_df` and return transformed log-ratio DataFrame."""
        return self.fit(train_df).transform(train_df)
