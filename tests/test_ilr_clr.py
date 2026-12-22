"""Unit and anti-leakage tests for Step 5 ILR/CLR compositional transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.chemistry.ilr_clr import (
    COMPOSITIONAL_IONS,
    CompositionalLogRatioTransformer,
    apply_closure,
    build_helmert_basis,
    compute_clr_array,
    compute_ilr_array,
    compute_ilr_clr_columns,
    invert_ilr_to_simplex,
)


def _make_sample_ions_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ca": 50.0, "mg": 28.0, "na": 60.0, "k": 4.0, "hco3": 280.0, "cl": 70.0, "so4": 32.0, "no3": 15.0},
            {"ca": 120.0, "mg": 60.0, "na": 350.0, "k": 12.0, "hco3": 420.0, "cl": 510.0, "so4": 180.0, "no3": 45.0},
            {"ca": 22.0, "mg": 8.0, "na": 18.0, "k": 0.0, "hco3": 120.0, "cl": 16.0, "so4": 0.0, "no3": 0.0},
            {"ca": 80.0, "mg": 40.0, "na": 110.0, "k": 6.0, "hco3": 310.0, "cl": 140.0, "so4": 75.0, "no3": 22.0},
        ]
    )


def test_helmert_basis_orthonormality_and_zero_row_sum():
    basis = build_helmert_basis(len(COMPOSITIONAL_IONS))
    assert basis.shape == (7, 8)
    np.testing.assert_allclose(basis @ basis.T, np.eye(7), atol=1e-12)
    np.testing.assert_allclose(basis.sum(axis=1), np.zeros(7), atol=1e-12)


def test_clr_zero_sum_and_scale_invariance():
    positive_matrix = np.array(
        [
            [50.0, 28.0, 60.0, 4.0, 280.0, 70.0, 32.0, 15.0],
            [120.0, 60.0, 350.0, 12.0, 420.0, 510.0, 180.0, 45.0],
        ]
    )
    clr_base = compute_clr_array(positive_matrix)
    clr_scaled = compute_clr_array(positive_matrix * 17.5)

    np.testing.assert_allclose(clr_base.sum(axis=1), np.zeros(2), atol=1e-12)
    np.testing.assert_allclose(clr_base, clr_scaled, atol=1e-12)


def test_ilr_isometry_and_round_trip_inversion():
    positive_matrix = np.array(
        [
            [50.0, 28.0, 60.0, 4.0, 280.0, 70.0, 32.0, 15.0],
            [120.0, 60.0, 350.0, 12.0, 420.0, 510.0, 180.0, 45.0],
            [15.0, 10.0, 25.0, 2.0, 110.0, 20.0, 12.0, 5.0],
        ]
    )
    clr_matrix = compute_clr_array(positive_matrix)
    ilr_matrix = compute_ilr_array(positive_matrix)

    # Norm and pairwise distance preservation (Aitchison isometry)
    np.testing.assert_allclose(
        np.linalg.norm(ilr_matrix, axis=1),
        np.linalg.norm(clr_matrix, axis=1),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.linalg.norm(ilr_matrix[0] - ilr_matrix[1]),
        np.linalg.norm(clr_matrix[0] - clr_matrix[1]),
        atol=1e-12,
    )

    # Exact inversion back to simplex proportions
    reconstructed_simplex = invert_ilr_to_simplex(ilr_matrix)
    expected_simplex = apply_closure(positive_matrix)
    np.testing.assert_allclose(reconstructed_simplex, expected_simplex, atol=1e-12)


def test_zero_replacement_prevents_log_zero_and_preserves_invariants():
    sample_df = _make_sample_ions_df()
    transformed_df, zero_counts = compute_ilr_clr_columns(sample_df, unit_basis="meq_l", include_closure=True)

    assert zero_counts["k"] == 1
    assert zero_counts["so4"] == 1
    assert zero_counts["no3"] == 1
    assert zero_counts["ca"] == 0

    clr_cols = [f"clr_{ion_name}" for ion_name in COMPOSITIONAL_IONS]
    ilr_cols = [f"ilr_{idx}" for idx in range(1, len(COMPOSITIONAL_IONS))]
    assert not transformed_df[clr_cols + ilr_cols].isna().any().any()
    assert np.isfinite(transformed_df[clr_cols + ilr_cols].to_numpy()).all()
    np.testing.assert_allclose(transformed_df[clr_cols].sum(axis=1), np.zeros(len(sample_df)), atol=1e-12)


def test_transformer_fold_isolation_and_nan_guard():
    sample_df = _make_sample_ions_df()
    train_df = sample_df.iloc[:3].copy()
    test_row_df = sample_df.iloc[[3]].copy()

    transformer = CompositionalLogRatioTransformer(transform_type="ilr", standardize=True)
    with pytest.raises(RuntimeError):
        transformer.transform(test_row_df)

    transformer.fit(train_df)
    test_single_out = transformer.transform(test_row_df)

    # Combining test_row with extreme dummy rows must NOT alter test_row's standardized output
    combined_test_df = pd.concat([test_row_df, train_df * 1000.0], ignore_index=True)
    test_combined_out = transformer.transform(combined_test_df).iloc[[0]]
    np.testing.assert_allclose(test_single_out.to_numpy(), test_combined_out.to_numpy(), atol=1e-12)

    bad_df = test_row_df.copy()
    bad_df.loc[3, "so4"] = np.nan
    with pytest.raises(ValueError):
        transformer.transform(bad_df)
