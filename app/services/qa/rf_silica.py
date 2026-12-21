"""
Random Forest Silica (SiO2) Estimation Service (Step 3).

Implements:
1. Leakage-free, fold-safe `SilicaRandomForestImputer` trained on measured SiO2
   using hydrochemical ratios, optional spatial coordinates, and optional geology/aquifer columns.
2. Detection and exclusion of corrupted/out-of-range training labels (e.g., Karnataka 2019
   near-zero column artifacts, extreme spikes > 150 mg/L, and Isolation Forest outliers).
3. Cross-validation benchmark helper evaluating Random 5-Fold, Spatial Block 5-Fold,
   and Leave-State-Group 5-Fold generalization (RMSE, MAE, R^2).
4. `is_silica_estimated` flagging so measured values remain distinguishable from RF estimates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

REQUIRED_CHEM_INPUTS: tuple[str, ...] = (
    "ph",
    "ec",
    "ca",
    "mg",
    "na",
    "k",
    "hco3",
    "cl",
    "so4",
    "no3",
    "f",
)

SILICA_CHEM_FEATURES: tuple[str, ...] = (
    "ph",
    "log_ec",
    "log_ca",
    "log_mg",
    "log_na",
    "log_k",
    "log_hco3",
    "log_cl",
    "log_so4",
    "log_no3",
    "log_f",
    "ratio_hco3_cl_so4",
    "ratio_na_ca_mg",
    "ratio_ca_mg",
    "alk_to_ec",
    "is_post_monsoon",
)

SILICA_SPATIAL_FEATURES: tuple[str, ...] = ("latitude", "longitude")

SILICA_MAX_PLAUSIBLE_MG_L = 150.0


def identify_corrupted_silica_batch(records_df: pd.DataFrame) -> pd.Series:
    """
    Identify known corrupted CGWB silica reporting batches.

    In CGWB 2019 Karnataka tables (n=654), the extracted `sio2` column contains
    0.00 / sub-1 mg/L placeholder/column-shift artifacts (median 0.00 mg/L),
    whereas 2024 Karnataka groundwater shows median 38.0 mg/L.
    """
    if {"state_norm", "year"}.issubset(records_df.columns):
        return (records_df["state_norm"] == "Karnataka") & (records_df["year"] == 2019)
    return pd.Series(False, index=records_df.index, dtype=bool)


def identify_preservable_measured_silica(
    records_df: pd.DataFrame,
    max_plausible_mg_l: float = SILICA_MAX_PLAUSIBLE_MG_L,
) -> pd.Series:
    """Return boolean mask of measured SiO2 rows that should be preserved verbatim."""
    silica_series = pd.to_numeric(records_df["sio2"], errors="coerce")
    corrupted_mask = identify_corrupted_silica_batch(records_df)
    return silica_series.notna() & (silica_series >= 0.0) & (silica_series <= max_plausible_mg_l) & (~corrupted_mask)


def identify_valid_silica_training_mask(
    records_df: pd.DataFrame,
    max_plausible_mg_l: float = SILICA_MAX_PLAUSIBLE_MG_L,
) -> pd.Series:
    """
    Return boolean mask of clean, positive measured SiO2 rows eligible for RF training.

    Excludes missing values, Isolation Forest outliers (when available), known
    corrupted batches, zero placeholders, and extreme spikes > 150 mg/L.
    """
    silica_series = pd.to_numeric(records_df["sio2"], errors="coerce")
    corrupted_mask = identify_corrupted_silica_batch(records_df)
    training_mask = silica_series.notna() & (silica_series > 0.0) & (silica_series <= max_plausible_mg_l) & (~corrupted_mask)
    if "is_outlier_iforest" in records_df.columns:
        training_mask = training_mask & (~records_df["is_outlier_iforest"].fillna(False).astype(bool))
    return training_mask


def engineer_silica_features(
    records_df: pd.DataFrame,
    include_spatial: bool = True,
    geology_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build deterministic hydrochemical (+ optional spatial/geology) feature matrix."""
    missing_cols = [col_name for col_name in REQUIRED_CHEM_INPUTS if col_name not in records_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required chemistry columns for RF-SiO2: {missing_cols}")

    features_df = pd.DataFrame(index=records_df.index)
    ph_values = pd.to_numeric(records_df["ph"], errors="coerce").fillna(7.5)
    ec_values = pd.to_numeric(records_df["ec"], errors="coerce").clip(lower=0.0).fillna(0.0)
    calcium_values = pd.to_numeric(records_df["ca"], errors="coerce").clip(lower=0.0).fillna(0.0)
    magnesium_values = pd.to_numeric(records_df["mg"], errors="coerce").clip(lower=0.0).fillna(0.0)
    sodium_values = pd.to_numeric(records_df["na"], errors="coerce").clip(lower=0.0).fillna(0.0)
    potassium_values = pd.to_numeric(records_df["k"], errors="coerce").clip(lower=0.0).fillna(0.0)
    bicarbonate_values = pd.to_numeric(records_df["hco3"], errors="coerce").clip(lower=0.0).fillna(0.0)
    chloride_values = pd.to_numeric(records_df["cl"], errors="coerce").clip(lower=0.0).fillna(0.0)
    sulfate_values = pd.to_numeric(records_df["so4"], errors="coerce").clip(lower=0.0).fillna(0.0)
    nitrate_values = pd.to_numeric(records_df["no3"], errors="coerce").clip(lower=0.0).fillna(0.0)
    fluoride_values = pd.to_numeric(records_df["f"], errors="coerce").clip(lower=0.0).fillna(0.0)

    features_df["ph"] = ph_values
    features_df["log_ec"] = np.log1p(ec_values)
    features_df["log_ca"] = np.log1p(calcium_values)
    features_df["log_mg"] = np.log1p(magnesium_values)
    features_df["log_na"] = np.log1p(sodium_values)
    features_df["log_k"] = np.log1p(potassium_values)
    features_df["log_hco3"] = np.log1p(bicarbonate_values)
    features_df["log_cl"] = np.log1p(chloride_values)
    features_df["log_so4"] = np.log1p(sulfate_values)
    features_df["log_no3"] = np.log1p(nitrate_values)
    features_df["log_f"] = np.log1p(fluoride_values)

    # Silicate weathering vs evaporite/anthropogenic salinity ratios
    features_df["ratio_hco3_cl_so4"] = np.log1p(bicarbonate_values / (chloride_values + sulfate_values + 1.0))
    features_df["ratio_na_ca_mg"] = np.log1p(sodium_values / (calcium_values + magnesium_values + 1.0))
    features_df["ratio_ca_mg"] = np.log1p(calcium_values / (magnesium_values + 1.0))
    features_df["alk_to_ec"] = bicarbonate_values / (ec_values + 1.0)

    if "season_norm" in records_df.columns:
        features_df["is_post_monsoon"] = (
            records_df["season_norm"].astype(str).str.lower().str.contains("post")
        ).astype(float)
    else:
        features_df["is_post_monsoon"] = 0.0

    if include_spatial:
        for spatial_col in SILICA_SPATIAL_FEATURES:
            if spatial_col not in records_df.columns:
                raise ValueError(f"Missing spatial column '{spatial_col}' required when include_spatial=True")
            features_df[spatial_col] = pd.to_numeric(records_df[spatial_col], errors="coerce")

    if geology_cols:
        for geology_col in geology_cols:
            if geology_col not in records_df.columns:
                raise ValueError(f"Missing geology column '{geology_col}' requested for RF-SiO2")
            features_df[geology_col] = records_df[geology_col]

    return features_df


@dataclass
class SilicaRandomForestImputer:
    """
    Leak-free Random Forest regressor for imputing missing groundwater SiO2 (mg/L).

    Designed to be fit strictly inside training folds during cross-validation,
    supporting optional spatial coordinates and optional GSI geology/aquifer covariates.
    """

    include_spatial: bool = True
    geology_cols: tuple[str, ...] = ()
    n_estimators: int = 200
    min_samples_leaf: int = 5
    max_depth: int | None = None
    random_state: int = 42
    clip_bounds: tuple[float, float] = (0.5, SILICA_MAX_PLAUSIBLE_MG_L)
    n_jobs: int = -1

    pipeline_: Pipeline | None = field(default=None, init=False, repr=False)
    feature_names_in_: list[str] = field(default_factory=list, init=False, repr=False)
    train_count_: int = field(default=0, init=False)

    def fit(self, train_df: pd.DataFrame) -> SilicaRandomForestImputer:
        """Fit Random Forest strictly on eligible measured SiO2 records in `train_df`."""
        train_mask = identify_valid_silica_training_mask(
            train_df,
            max_plausible_mg_l=self.clip_bounds[1],
        )
        training_subset_df = train_df.loc[train_mask]
        if training_subset_df.empty:
            raise ValueError("Cannot fit SilicaRandomForestImputer: zero valid measured SiO2 training rows.")

        feature_matrix = engineer_silica_features(
            training_subset_df,
            include_spatial=self.include_spatial,
            geology_cols=self.geology_cols,
        )
        target_silica = pd.to_numeric(training_subset_df["sio2"], errors="raise").to_numpy(dtype=float)

        categorical_cols = [
            col_name
            for col_name in self.geology_cols
            if pd.api.types.is_object_dtype(feature_matrix[col_name])
            or isinstance(feature_matrix[col_name].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(feature_matrix[col_name])
        ]
        numeric_cols = [col_name for col_name in feature_matrix.columns if col_name not in categorical_cols]

        transformers: list[tuple[str, Any, list[str]]] = [("num", "passthrough", numeric_cols)]
        if categorical_cols:
            feature_matrix = feature_matrix.copy()
            for col_name in categorical_cols:
                feature_matrix[col_name] = feature_matrix[col_name].astype(str).fillna("missing")
            transformers.append(
                (
                    "cat",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    categorical_cols,
                )
            )

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        rf_regressor = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.pipeline_ = Pipeline([("prep", preprocessor), ("rf", rf_regressor)])
        self.pipeline_.fit(feature_matrix, target_silica)
        self.feature_names_in_ = numeric_cols + categorical_cols
        self.train_count_ = len(training_subset_df)
        return self

    def predict(self, input_df: pd.DataFrame) -> np.ndarray:
        """Predict SiO2 (mg/L) for every row in `input_df` without inspecting `input_df['sio2']`."""
        if self.pipeline_ is None:
            raise RuntimeError("SilicaRandomForestImputer must be fitted before calling predict().")

        feature_matrix = engineer_silica_features(
            input_df,
            include_spatial=self.include_spatial,
            geology_cols=self.geology_cols,
        )
        for col_name in self.geology_cols:
            if (
                pd.api.types.is_object_dtype(feature_matrix[col_name])
                or isinstance(feature_matrix[col_name].dtype, pd.CategoricalDtype)
                or pd.api.types.is_string_dtype(feature_matrix[col_name])
            ):
                feature_matrix = feature_matrix.copy()
                feature_matrix[col_name] = feature_matrix[col_name].astype(str).fillna("missing")

        predictions = self.pipeline_.predict(feature_matrix)
        return np.clip(predictions, self.clip_bounds[0], self.clip_bounds[1])

    def feature_importances(self) -> pd.Series:
        """Return feature importances indexed by engineered feature names."""
        if self.pipeline_ is None:
            raise RuntimeError("SilicaRandomForestImputer must be fitted before reading feature_importances().")
        rf_regressor: RandomForestRegressor = self.pipeline_.named_steps["rf"]
        return pd.Series(rf_regressor.feature_importances_, index=self.feature_names_in_).sort_values(ascending=False)

    def transform(self, input_df: pd.DataFrame, overwrite_corrupted: bool = True) -> pd.DataFrame:
        """
        Impute missing (and optionally corrupted) SiO2 values and flag `is_silica_estimated`.

        Preserves valid measured SiO2 rows (`is_silica_estimated = False`).
        """
        result_df = input_df.copy()
        result_df["sio2_measured_raw"] = pd.to_numeric(result_df["sio2"], errors="coerce")

        if overwrite_corrupted:
            preserve_mask = identify_preservable_measured_silica(
                result_df,
                max_plausible_mg_l=self.clip_bounds[1],
            )
        else:
            preserve_mask = result_df["sio2_measured_raw"].notna()

        impute_mask = ~preserve_mask
        result_df["is_silica_estimated"] = impute_mask

        if impute_mask.any():
            predictions = self.predict(result_df.loc[impute_mask])
            result_df.loc[impute_mask, "sio2"] = np.round(predictions, 3)

        if "sio2_status" in result_df.columns:
            result_df.loc[impute_mask, "sio2_status"] = "rf_estimated"

        return result_df

    def fit_transform(self, input_df: pd.DataFrame, overwrite_corrupted: bool = True) -> pd.DataFrame:
        """Fit on eligible measured rows in `input_df` and impute missing rows."""
        return self.fit(input_df).transform(input_df, overwrite_corrupted=overwrite_corrupted)


def evaluate_silica_rf_cv(
    records_df: pd.DataFrame,
    include_spatial: bool = True,
    geology_cols: Sequence[str] = (),
    n_splits: int = 5,
    n_spatial_blocks: int = 25,
    n_estimators: int = 200,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Evaluate `SilicaRandomForestImputer` across Random, Spatial Block, and State-Grouped CV.

    Each fold fits strictly on its training indices and predicts on held-out test indices.
    """
    train_mask = identify_valid_silica_training_mask(records_df)
    eval_subset_df = records_df.loc[train_mask].reset_index(drop=True)
    if len(eval_subset_df) < n_splits * 2:
        raise ValueError(f"Insufficient valid measured SiO2 rows ({len(eval_subset_df)}) for {n_splits}-fold CV.")

    target_silica = eval_subset_df["sio2"].to_numpy(dtype=float)

    cv_schemes: list[tuple[str, Any]] = [
        ("random_5fold", list(KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(eval_subset_df))),
    ]

    if {"latitude", "longitude"}.issubset(eval_subset_df.columns):
        block_count = min(n_spatial_blocks, len(eval_subset_df))
        if block_count >= n_splits:
            spatial_blocks = KMeans(n_clusters=block_count, random_state=random_state, n_init=10).fit_predict(
                eval_subset_df[["latitude", "longitude"]]
            )
            cv_schemes.append(
                (
                    "spatial_block_5fold",
                    list(GroupKFold(n_splits=n_splits).split(eval_subset_df, target_silica, spatial_blocks)),
                )
            )

    if "state_norm" in eval_subset_df.columns and eval_subset_df["state_norm"].nunique() >= n_splits:
        cv_schemes.append(
            (
                "leave_state_group_5fold",
                list(GroupKFold(n_splits=n_splits).split(eval_subset_df, target_silica, eval_subset_df["state_norm"])),
            )
        )

    cv_results: dict[str, Any] = {"n_samples": len(eval_subset_df), "schemes": {}}
    for scheme_name, fold_splits in cv_schemes:
        oof_predictions = np.zeros(len(eval_subset_df), dtype=float)
        fold_metrics: list[dict[str, float]] = []

        for fold_idx, (train_indices, test_indices) in enumerate(fold_splits):
            imputer_model = SilicaRandomForestImputer(
                include_spatial=include_spatial,
                geology_cols=tuple(geology_cols),
                n_estimators=n_estimators,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
            )
            imputer_model.fit(eval_subset_df.iloc[train_indices])
            fold_predictions = imputer_model.predict(eval_subset_df.iloc[test_indices])
            oof_predictions[test_indices] = fold_predictions
            fold_metrics.append(
                {
                    "fold": fold_idx,
                    "n_test": int(len(test_indices)),
                    "rmse": float(root_mean_squared_error(target_silica[test_indices], fold_predictions)),
                    "mae": float(mean_absolute_error(target_silica[test_indices], fold_predictions)),
                    "r2": float(r2_score(target_silica[test_indices], fold_predictions)),
                }
            )

        cv_results["schemes"][scheme_name] = {
            "oof_rmse": float(root_mean_squared_error(target_silica, oof_predictions)),
            "oof_mae": float(mean_absolute_error(target_silica, oof_predictions)),
            "oof_r2": float(r2_score(target_silica, oof_predictions)),
            "folds": fold_metrics,
        }

    return cv_results
