"""Unit and anti-leakage tests for Step 3 Random Forest silica (SiO2) estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.qa.rf_silica import (
    SilicaRandomForestImputer,
    evaluate_silica_rf_cv,
    identify_preservable_measured_silica,
    identify_valid_silica_training_mask,
)


def _make_synthetic_silica_df(sample_count: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    states = ["Madhya Pradesh", "Gujarat", "Uttar Pradesh", "Haryana", "West Bengal"]
    synthetic_rows = []
    for sample_idx in range(sample_count):
        state_name = states[sample_idx % len(states)]
        bicarbonate = float(150.0 + (sample_idx % 10) * 25.0 + rng.normal(0, 5))
        calcium = float(30.0 + (sample_idx % 8) * 8.0)
        chloride = float(40.0 + (sample_idx % 6) * 15.0)
        # Geochemical signal: silica rises with HCO3/silicate weathering
        true_silica = float(np.clip(8.0 + 0.08 * bicarbonate + 0.1 * calcium - 0.03 * chloride, 2.0, 90.0))
        synthetic_rows.append(
            {
                "year": 2021 if sample_idx % 2 == 0 else 2024,
                "state_norm": state_name,
                "season_norm": "Pre-Monsoon" if sample_idx % 2 == 0 else "Post-Monsoon",
                "latitude": 20.0 + (sample_idx % 5) * 2.0 + float(rng.normal(0, 0.05)),
                "longitude": 74.0 + (sample_idx % 5) * 2.0 + float(rng.normal(0, 0.05)),
                "ph": 7.4 + (sample_idx % 4) * 0.2,
                "ec": 650.0 + sample_idx * 10.0,
                "ca": calcium,
                "mg": 20.0 + (sample_idx % 5) * 4.0,
                "na": 40.0 + (sample_idx % 7) * 6.0,
                "k": 3.0,
                "hco3": bicarbonate,
                "cl": chloride,
                "so4": 25.0 + (sample_idx % 4) * 5.0,
                "no3": 12.0,
                "f": 0.5,
                "sio2": true_silica,
                "sio2_status": "valid",
                "is_outlier_iforest": False,
                "gsi_geology": "basalt" if sample_idx % 2 == 0 else "alluvium",
            }
        )
    return pd.DataFrame(synthetic_rows)


def test_corrupted_batch_and_outlier_masking():
    synthetic_df = _make_synthetic_silica_df(30)
    # Inject Karnataka 2019 near-zero artifact, >150 spike, iForest outlier, and valid WB zero
    synthetic_df.loc[0, ["state_norm", "year", "sio2"]] = ["Karnataka", 2019, 0.02]
    synthetic_df.loc[1, "sio2"] = 250.0
    synthetic_df.loc[2, "is_outlier_iforest"] = True
    synthetic_df.loc[3, ["state_norm", "year", "sio2"]] = ["West Bengal", 2024, 0.0]

    train_mask = identify_valid_silica_training_mask(synthetic_df)
    preserve_mask = identify_preservable_measured_silica(synthetic_df)

    assert bool(train_mask.iloc[0]) is False
    assert bool(train_mask.iloc[1]) is False
    assert bool(train_mask.iloc[2]) is False
    assert bool(train_mask.iloc[3]) is False  # excluded from RF training labels
    assert bool(preserve_mask.iloc[0]) is False  # corrupted Karnataka 2019 should be re-estimated
    assert bool(preserve_mask.iloc[1]) is False  # extreme spike should be re-estimated
    assert bool(preserve_mask.iloc[3]) is True   # valid WB 0.0 preserved verbatim


def test_predict_is_strictly_target_leakage_free():
    synthetic_df = _make_synthetic_silica_df(60)
    train_df = synthetic_df.iloc[:45].copy()
    test_clean_df = synthetic_df.iloc[45:].copy()

    imputer = SilicaRandomForestImputer(include_spatial=True, n_estimators=50, random_state=42, n_jobs=1)
    imputer.fit(train_df)

    preds_clean = imputer.predict(test_clean_df)

    # Corrupt or drop target column in test set; predictions must remain identical
    test_poisoned_df = test_clean_df.copy()
    test_poisoned_df["sio2"] = 99999.0
    preds_poisoned = imputer.predict(test_poisoned_df)

    test_null_df = test_clean_df.copy()
    test_null_df["sio2"] = np.nan
    preds_null = imputer.predict(test_null_df)

    preds_dropped = imputer.predict(test_clean_df.drop(columns=["sio2"]))

    np.testing.assert_allclose(preds_clean, preds_poisoned, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(preds_clean, preds_null, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(preds_clean, preds_dropped, rtol=1e-12, atol=1e-12)


def test_transform_flags_estimated_rows_and_supports_unseen_geology():
    synthetic_df = _make_synthetic_silica_df(60)
    synthetic_df.loc[50:, "sio2"] = np.nan
    synthetic_df.loc[55:, "gsi_geology"] = "granite_unseen_in_train"

    imputer = SilicaRandomForestImputer(
        include_spatial=True,
        geology_cols=("gsi_geology",),
        n_estimators=50,
        random_state=42,
    )
    imputed_df = imputer.fit_transform(synthetic_df)

    assert imputed_df["sio2"].isna().sum() == 0
    assert (imputed_df.loc[:49, "is_silica_estimated"] == False).all()  # noqa: E712
    assert (imputed_df.loc[50:, "is_silica_estimated"] == True).all()  # noqa: E712
    assert (imputed_df.loc[50:, "sio2_status"] == "rf_estimated").all()
    assert (imputed_df["sio2"] >= 0.5).all() and (imputed_df["sio2"] <= 150.0).all()


def test_evaluate_silica_rf_cv_runs_all_schemes():
    synthetic_df = _make_synthetic_silica_df(80)
    cv_results = evaluate_silica_rf_cv(
        synthetic_df,
        include_spatial=True,
        n_splits=5,
        n_spatial_blocks=10,
        n_estimators=30,
        min_samples_leaf=2,
        random_state=42,
    )
    assert cv_results["n_samples"] == 80
    assert set(cv_results["schemes"].keys()) == {"random_5fold", "spatial_block_5fold", "leave_state_group_5fold"}
    for scheme_metrics in cv_results["schemes"].values():
        assert scheme_metrics["oof_rmse"] >= 0.0
        assert scheme_metrics["oof_mae"] >= 0.0
        assert len(scheme_metrics["folds"]) == 5
