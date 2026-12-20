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


def identify_corrupted_silica_batch(df: pd.DataFrame) -> pd.Series:
    """
    Identify known corrupted CGWB silica reporting batches.

    In CGWB 2019 Karnataka tables (n=654), the extracted `sio2` column contains
    0.00 / sub-1 mg/L placeholder/column-shift artifacts (median 0.00 mg/L),
    whereas 2024 Karnataka groundwater shows median 38.0 mg/L.
    """
    if {"state_norm", "year"}.issubset(df.columns):
        return (df["state_norm"] == "Karnataka") & (df["year"] == 2019)
    return pd.Series(False, index=df.index, dtype=bool)


def identify_preservable_measured_silica(
    df: pd.DataFrame,
    max_plausible_mg_l: float = SILICA_MAX_PLAUSIBLE_MG_L,
) -> pd.Series:
    """Return boolean mask of measured SiO2 rows that should be preserved verbatim."""
    sio2 = pd.to_numeric(df["sio2"], errors="coerce")
    corrupted = identify_corrupted_silica_batch(df)
    return sio2.notna() & (sio2 >= 0.0) & (sio2 <= max_plausible_mg_l) & (~corrupted)


def identify_valid_silica_training_mask(
    df: pd.DataFrame,
    max_plausible_mg_l: float = SILICA_MAX_PLAUSIBLE_MG_L,
) -> pd.Series:
    """
    Return boolean mask of clean, positive measured SiO2 rows eligible for RF training.

    Excludes missing values, Isolation Forest outliers (when available), known
    corrupted batches, zero placeholders, and extreme spikes > 150 mg/L.
    """
    sio2 = pd.to_numeric(df["sio2"], errors="coerce")
    corrupted = identify_corrupted_silica_batch(df)
    mask = sio2.notna() & (sio2 > 0.0) & (sio2 <= max_plausible_mg_l) & (~corrupted)
    if "is_outlier_iforest" in df.columns:
        mask = mask & (~df["is_outlier_iforest"].fillna(False).astype(bool))
    return mask


def engineer_silica_features(
    df: pd.DataFrame,
    include_spatial: bool = True,
    geology_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build deterministic hydrochemical (+ optional spatial/geology) feature matrix."""
    missing_cols = [c for c in REQUIRED_CHEM_INPUTS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required chemistry columns for RF-SiO2: {missing_cols}")

    feats = pd.DataFrame(index=df.index)
    ph = pd.to_numeric(df["ph"], errors="coerce").fillna(7.5)
    ec = pd.to_numeric(df["ec"], errors="coerce").clip(lower=0.0).fillna(0.0)
    ca = pd.to_numeric(df["ca"], errors="coerce").clip(lower=0.0).fillna(0.0)
    mg = pd.to_numeric(df["mg"], errors="coerce").clip(lower=0.0).fillna(0.0)
    na = pd.to_numeric(df["na"], errors="coerce").clip(lower=0.0).fillna(0.0)
    k = pd.to_numeric(df["k"], errors="coerce").clip(lower=0.0).fillna(0.0)
    hco3 = pd.to_numeric(df["hco3"], errors="coerce").clip(lower=0.0).fillna(0.0)
    cl = pd.to_numeric(df["cl"], errors="coerce").clip(lower=0.0).fillna(0.0)
    so4 = pd.to_numeric(df["so4"], errors="coerce").clip(lower=0.0).fillna(0.0)
    no3 = pd.to_numeric(df["no3"], errors="coerce").clip(lower=0.0).fillna(0.0)
    f_val = pd.to_numeric(df["f"], errors="coerce").clip(lower=0.0).fillna(0.0)

    feats["ph"] = ph
    feats["log_ec"] = np.log1p(ec)
    feats["log_ca"] = np.log1p(ca)
    feats["log_mg"] = np.log1p(mg)
    feats["log_na"] = np.log1p(na)
    feats["log_k"] = np.log1p(k)
    feats["log_hco3"] = np.log1p(hco3)
    feats["log_cl"] = np.log1p(cl)
    feats["log_so4"] = np.log1p(so4)
    feats["log_no3"] = np.log1p(no3)
    feats["log_f"] = np.log1p(f_val)

    # Silicate weathering vs evaporite/anthropogenic salinity ratios
    feats["ratio_hco3_cl_so4"] = np.log1p(hco3 / (cl + so4 + 1.0))
    feats["ratio_na_ca_mg"] = np.log1p(na / (ca + mg + 1.0))
    feats["ratio_ca_mg"] = np.log1p(ca / (mg + 1.0))
    feats["alk_to_ec"] = hco3 / (ec + 1.0)

    if "season_norm" in df.columns:
        feats["is_post_monsoon"] = (df["season_norm"].astype(str).str.lower() == "post").astype(float)
    else:
        feats["is_post_monsoon"] = 0.0

    if include_spatial:
        for col in SILICA_SPATIAL_FEATURES:
            if col not in df.columns:
                raise ValueError(f"Missing spatial column '{col}' required when include_spatial=True")
            feats[col] = pd.to_numeric(df[col], errors="coerce")

    if geology_cols:
        for col in geology_cols:
            if col not in df.columns:
                raise ValueError(f"Missing geology column '{col}' requested for RF-SiO2")
            feats[col] = df[col]

    return feats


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

    def fit(self, df_train: pd.DataFrame) -> SilicaRandomForestImputer:
        """Fit Random Forest strictly on eligible measured SiO2 records in `df_train`."""
        train_mask = identify_valid_silica_training_mask(
            df_train,
            max_plausible_mg_l=self.clip_bounds[1],
        )
        sub = df_train.loc[train_mask]
        if sub.empty:
            raise ValueError("Cannot fit SilicaRandomForestImputer: zero valid measured SiO2 training rows.")

        X = engineer_silica_features(
            sub,
            include_spatial=self.include_spatial,
            geology_cols=self.geology_cols,
        )
        y = pd.to_numeric(sub["sio2"], errors="raise").to_numpy(dtype=float)

        cat_cols = [
            c
            for c in self.geology_cols
            if pd.api.types.is_object_dtype(X[c])
            or isinstance(X[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(X[c])
        ]
        num_cols = [c for c in X.columns if c not in cat_cols]

        transformers: list[tuple[str, Any, list[str]]] = [("num", "passthrough", num_cols)]
        if cat_cols:
            X = X.copy()
            for c in cat_cols:
                X[c] = X[c].astype(str).fillna("missing")
            transformers.append(
                (
                    "cat",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    cat_cols,
                )
            )

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.pipeline_ = Pipeline([("prep", preprocessor), ("rf", rf)])
        self.pipeline_.fit(X, y)
        self.feature_names_in_ = num_cols + cat_cols
        self.train_count_ = len(sub)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict SiO2 (mg/L) for every row in `df` without inspecting `df['sio2']`."""
        if self.pipeline_ is None:
            raise RuntimeError("SilicaRandomForestImputer must be fitted before calling predict().")

        X = engineer_silica_features(
            df,
            include_spatial=self.include_spatial,
            geology_cols=self.geology_cols,
        )
        for c in self.geology_cols:
            if (
                pd.api.types.is_object_dtype(X[c])
                or isinstance(X[c].dtype, pd.CategoricalDtype)
                or pd.api.types.is_string_dtype(X[c])
            ):
                X = X.copy()
                X[c] = X[c].astype(str).fillna("missing")

        preds = self.pipeline_.predict(X)
        return np.clip(preds, self.clip_bounds[0], self.clip_bounds[1])

    def feature_importances(self) -> pd.Series:
        """Return feature importances indexed by engineered feature names."""
        if self.pipeline_ is None:
            raise RuntimeError("SilicaRandomForestImputer must be fitted before reading feature_importances().")
        rf: RandomForestRegressor = self.pipeline_.named_steps["rf"]
        return pd.Series(rf.feature_importances_, index=self.feature_names_in_).sort_values(ascending=False)

    def transform(self, df: pd.DataFrame, overwrite_corrupted: bool = True) -> pd.DataFrame:
        """
        Impute missing (and optionally corrupted) SiO2 values and flag `is_silica_estimated`.

        Preserves valid measured SiO2 rows (`is_silica_estimated = False`).
        """
        out = df.copy()
        out["sio2_measured_raw"] = pd.to_numeric(out["sio2"], errors="coerce")

        if overwrite_corrupted:
            preserve_mask = identify_preservable_measured_silica(
                out,
                max_plausible_mg_l=self.clip_bounds[1],
            )
        else:
            preserve_mask = out["sio2_measured_raw"].notna()

        impute_mask = ~preserve_mask
        out["is_silica_estimated"] = impute_mask

        if impute_mask.any():
            preds = self.predict(out.loc[impute_mask])
            out.loc[impute_mask, "sio2"] = np.round(preds, 3)

        if "sio2_status" in out.columns:
            out.loc[impute_mask, "sio2_status"] = "rf_estimated"

        return out

    def fit_transform(self, df: pd.DataFrame, overwrite_corrupted: bool = True) -> pd.DataFrame:
        """Fit on eligible measured rows in `df` and impute missing rows."""
        return self.fit(df).transform(df, overwrite_corrupted=overwrite_corrupted)


def evaluate_silica_rf_cv(
    df: pd.DataFrame,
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
    train_mask = identify_valid_silica_training_mask(df)
    sub = df.loc[train_mask].reset_index(drop=True)
    if len(sub) < n_splits * 2:
        raise ValueError(f"Insufficient valid measured SiO2 rows ({len(sub)}) for {n_splits}-fold CV.")

    y_true = sub["sio2"].to_numpy(dtype=float)

    cv_schemes: list[tuple[str, Any]] = [
        ("random_5fold", list(KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(sub))),
    ]

    if {"latitude", "longitude"}.issubset(sub.columns):
        n_blocks = min(n_spatial_blocks, len(sub))
        if n_blocks >= n_splits:
            blocks = KMeans(n_clusters=n_blocks, random_state=random_state, n_init=10).fit_predict(
                sub[["latitude", "longitude"]]
            )
            cv_schemes.append(("spatial_block_5fold", list(GroupKFold(n_splits=n_splits).split(sub, y_true, blocks))))

    if "state_norm" in sub.columns and sub["state_norm"].nunique() >= n_splits:
        cv_schemes.append(
            ("leave_state_group_5fold", list(GroupKFold(n_splits=n_splits).split(sub, y_true, sub["state_norm"])))
        )

    results: dict[str, Any] = {"n_samples": len(sub), "schemes": {}}
    for scheme_name, splits in cv_schemes:
        oof_preds = np.zeros(len(sub), dtype=float)
        fold_metrics: list[dict[str, float]] = []

        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            model = SilicaRandomForestImputer(
                include_spatial=include_spatial,
                geology_cols=tuple(geology_cols),
                n_estimators=n_estimators,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
            )
            model.fit(sub.iloc[tr_idx])
            preds = model.predict(sub.iloc[te_idx])
            oof_preds[te_idx] = preds
            fold_metrics.append(
                {
                    "fold": fold_idx,
                    "n_test": int(len(te_idx)),
                    "rmse": float(root_mean_squared_error(y_true[te_idx], preds)),
                    "mae": float(mean_absolute_error(y_true[te_idx], preds)),
                    "r2": float(r2_score(y_true[te_idx], preds)),
                }
            )

        results["schemes"][scheme_name] = {
            "oof_rmse": float(root_mean_squared_error(y_true, oof_preds)),
            "oof_mae": float(mean_absolute_error(y_true, oof_preds)),
            "oof_r2": float(r2_score(y_true, oof_preds)),
            "folds": fold_metrics,
        }

    return results
