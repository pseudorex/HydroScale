"""Unit and anti-leakage tests for Step 3 Random Forest silica (SiO2) estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.qa.rf_silica import (
    SilicaRandomForestImputer,
    evaluate_silica_rf_cv,
    identify_preservable_measured_silica,
    identify_valid_silica_training_mask,
)


def _make_synthetic_silica_df(n: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    states = ["Madhya Pradesh", "Gujarat", "Uttar Pradesh", "Haryana", "West Bengal"]
    rows = []
    for i in range(n):
        st = states[i % len(states)]
        hco3 = float(150.0 + (i % 10) * 25.0 + rng.normal(0, 5))
        ca = float(30.0 + (i % 8) * 8.0)
        cl = float(40.0 + (i % 6) * 15.0)
        # Geochemical signal: silica rises with HCO3/silicate weathering
        true_sio2 = float(np.clip(8.0 + 0.08 * hco3 + 0.1 * ca - 0.03 * cl, 2.0, 90.0))
        rows.append(
            {
                "year": 2021 if i % 2 == 0 else 2024,
                "state_norm": st,
                "season_norm": "pre" if i % 2 == 0 else "post",
                "latitude": 20.0 + (i % 5) * 2.0 + float(rng.normal(0, 0.05)),
                "longitude": 74.0 + (i % 5) * 2.0 + float(rng.normal(0, 0.05)),
                "ph": 7.4 + (i % 4) * 0.2,
                "ec": 650.0 + i * 10.0,
                "ca": ca,
                "mg": 20.0 + (i % 5) * 4.0,
                "na": 40.0 + (i % 7) * 6.0,
                "k": 3.0,
                "hco3": hco3,
                "cl": cl,
                "so4": 25.0 + (i % 4) * 5.0,
                "no3": 12.0,
                "f": 0.5,
                "sio2": true_sio2,
                "sio2_status": "valid",
                "is_outlier_iforest": False,
                "gsi_geology": "basalt" if i % 2 == 0 else "alluvium",
            }
        )
    return pd.DataFrame(rows)


def test_corrupted_batch_and_outlier_masking():
    df = _make_synthetic_silica_df(30)
    # Inject Karnataka 2019 near-zero artifact, >150 spike, iForest outlier, and valid WB zero
    df.loc[0, ["state_norm", "year", "sio2"]] = ["Karnataka", 2019, 0.02]
    df.loc[1, "sio2"] = 250.0
    df.loc[2, "is_outlier_iforest"] = True
    df.loc[3, ["state_norm", "year", "sio2"]] = ["West Bengal", 2024, 0.0]

    train_mask = identify_valid_silica_training_mask(df)
    preserve_mask = identify_preservable_measured_silica(df)

    assert bool(train_mask.iloc[0]) is False
    assert bool(train_mask.iloc[1]) is False
    assert bool(train_mask.iloc[2]) is False
    assert bool(train_mask.iloc[3]) is False  # excluded from RF training labels
    assert bool(preserve_mask.iloc[0]) is False  # corrupted Karnataka 2019 should be re-estimated
    assert bool(preserve_mask.iloc[1]) is False  # extreme spike should be re-estimated
    assert bool(preserve_mask.iloc[3]) is True   # valid WB 0.0 preserved verbatim


def test_predict_is_strictly_target_leakage_free():
    df = _make_synthetic_silica_df(60)
    df_train = df.iloc[:45].copy()
    df_test_clean = df.iloc[45:].copy()

    imputer = SilicaRandomForestImputer(include_spatial=True, n_estimators=50, random_state=42, n_jobs=1)
    imputer.fit(df_train)

    preds_clean = imputer.predict(df_test_clean)

    # Corrupt or drop target column in test set; predictions must remain identical
    df_test_poisoned = df_test_clean.copy()
    df_test_poisoned["sio2"] = 99999.0
    preds_poisoned = imputer.predict(df_test_poisoned)

    df_test_null = df_test_clean.copy()
    df_test_null["sio2"] = np.nan
    preds_null = imputer.predict(df_test_null)

    preds_dropped = imputer.predict(df_test_clean.drop(columns=["sio2"]))

    np.testing.assert_allclose(preds_clean, preds_poisoned, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(preds_clean, preds_null, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(preds_clean, preds_dropped, rtol=1e-12, atol=1e-12)


def test_transform_flags_estimated_rows_and_supports_unseen_geology():
    df = _make_synthetic_silica_df(60)
    df.loc[50:, "sio2"] = np.nan
    df.loc[55:, "gsi_geology"] = "granite_unseen_in_train"

    imputer = SilicaRandomForestImputer(
        include_spatial=True,
        geology_cols=("gsi_geology",),
        n_estimators=50,
        random_state=42,
    )
    out = imputer.fit_transform(df)

    assert out["sio2"].isna().sum() == 0
    assert (out.loc[:49, "is_silica_estimated"] == False).all()  # noqa: E712
    assert (out.loc[50:, "is_silica_estimated"] == True).all()  # noqa: E712
    assert (out.loc[50:, "sio2_status"] == "rf_estimated").all()
    assert (out["sio2"] >= 0.5).all() and (out["sio2"] <= 150.0).all()


def test_evaluate_silica_rf_cv_runs_all_schemes():
    df = _make_synthetic_silica_df(80)
    res = evaluate_silica_rf_cv(
        df,
        include_spatial=True,
        n_splits=5,
        n_spatial_blocks=10,
        n_estimators=30,
        min_samples_leaf=2,
        random_state=42,
    )
    assert res["n_samples"] == 80
    assert set(res["schemes"].keys()) == {"random_5fold", "spatial_block_5fold", "leave_state_group_5fold"}
    for scheme_metrics in res["schemes"].values():
        assert scheme_metrics["oof_rmse"] >= 0.0
        assert scheme_metrics["oof_mae"] >= 0.0
        assert len(scheme_metrics["folds"]) == 5
