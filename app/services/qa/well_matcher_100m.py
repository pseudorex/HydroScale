"""
100 m Repeat-Well Matching & Temporal Variance Service (Step 4).

Implements:
1. Haversine BallTree clustering (<= 100 m) + spatially validated `well_id` linking
   across 2019–2024 CGWB pre/post-monsoon records, avoiding false merges when
   CGWB `well_id` strings are reused across distant states/locations.
2. Per-well multi-year temporal variability metrics (median, std, IQR, CV%, P90/median ratio)
   for cooling-relevant ions and derived hardness/alkalinity.
3. Paired Pre-Monsoon vs. Post-Monsoon seasonal delta statistics on matched wells.
4. District-, state-, and Data Center hub-level temporal variability summaries for
   Step 13 Monte Carlo bad-year safe CoC simulations.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import BallTree

EARTH_RADIUS_M = 6_371_000.0

DEFAULT_VARIANCE_PARAMS: tuple[str, ...] = (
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
    "sio2",
)

# Canonical Indian Data Center hub coordinates (lat, lon, search radius km)
INDIAN_DC_HUBS: dict[str, tuple[float, float, float]] = {
    "Mumbai": (19.0760, 72.8777, 50.0),
    "Chennai": (13.0827, 80.2707, 50.0),
    "Hyderabad": (17.3850, 78.4867, 50.0),
    "Bengaluru": (12.9716, 77.5946, 50.0),
    "Pune": (18.5204, 73.8567, 50.0),
    "Delhi-NCR": (28.6139, 77.2090, 60.0),
}


def normalize_well_id(raw_value: object) -> str | None:
    """Normalize CGWB `well_id` strings (strip parentheses/whitespace; return None if missing)."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return None
    well_id_text = str(raw_value).strip()
    if not well_id_text or well_id_text.lower() in {"nan", "none", "null", "na", "-"}:
        return None
    cleaned_id = re.sub(r"^[(\s]+|[)\s]+$", "", well_id_text).upper()
    return cleaned_id or None


def haversine_distance_m(
    latitude_1: np.ndarray | float,
    longitude_1: np.ndarray | float,
    latitude_2: np.ndarray | float,
    longitude_2: np.ndarray | float,
) -> np.ndarray:
    """Compute great-circle haversine distance in meters between WGS84 coordinates."""
    lat1_rad = np.radians(latitude_1)
    lat2_rad = np.radians(latitude_2)
    delta_lat_rad = lat2_rad - lat1_rad
    delta_lon_rad = np.radians(longitude_2) - np.radians(longitude_1)
    haversine_term = (
        np.sin(delta_lat_rad / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon_rad / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(haversine_term)))


def match_repeat_wells(
    records_df: pd.DataFrame,
    max_distance_m: float = 100.0,
    max_well_id_distance_m: float = 500.0,
) -> pd.DataFrame:
    """
    Assign deterministic `matched_well_id` across years/seasons via <=100 m spatial proximity
    and spatially consistent `well_id` matching.

    Two records are linked if:
      - Their haversine distance <= `max_distance_m` (default 100 m), OR
      - They share the same normalized `well_id` (and `state_norm` if available) AND
        their haversine distance <= `max_well_id_distance_m` (default 500 m).
    """
    if not {"latitude", "longitude"}.issubset(records_df.columns):
        raise ValueError("DataFrame must contain 'latitude' and 'longitude' columns.")
    if records_df.empty:
        empty_df = records_df.copy()
        empty_df["matched_well_id"] = pd.Series(dtype=object)
        empty_df["well_obs_count"] = pd.Series(dtype=int)
        empty_df["well_year_count"] = pd.Series(dtype=int)
        empty_df["well_is_repeat"] = pd.Series(dtype=bool)
        empty_df["well_is_multi_year"] = pd.Series(dtype=bool)
        empty_df["well_match_method"] = pd.Series(dtype=object)
        empty_df["well_cluster_span_m"] = pd.Series(dtype=float)
        return empty_df

    matched_df = records_df.copy()
    row_count = len(matched_df)
    latitudes = pd.to_numeric(matched_df["latitude"], errors="coerce").to_numpy(dtype=float)
    longitudes = pd.to_numeric(matched_df["longitude"], errors="coerce").to_numpy(dtype=float)
    if np.isnan(latitudes).any() or np.isnan(longitudes).any():
        raise ValueError("Coordinates contain NaNs; filter valid coordinates before well matching.")

    coords_radians = np.radians(np.column_stack([latitudes, longitudes]))
    spatial_tree = BallTree(coords_radians, metric="haversine")
    radius_radians = max_distance_m / EARTH_RADIUS_M
    neighbor_lists = spatial_tree.query_radius(coords_radians, r=radius_radians)

    edge_sources: list[int] = []
    edge_targets: list[int] = []
    spatial_edges: set[tuple[int, int]] = set()
    well_id_edges: set[tuple[int, int]] = set()

    for source_idx, neighbor_indices in enumerate(neighbor_lists):
        for neighbor_idx in neighbor_indices:
            target_idx = int(neighbor_idx)
            if source_idx < target_idx:
                edge_sources.append(source_idx)
                edge_targets.append(target_idx)
                spatial_edges.add((source_idx, target_idx))

    # Link matching normalized well_ids only when spatially consistent
    if "well_id" in matched_df.columns and max_well_id_distance_m > 0:
        normalized_ids = [normalize_well_id(raw_id) for raw_id in matched_df["well_id"]]
        state_names = matched_df["state_norm"].astype(str).tolist() if "state_norm" in matched_df.columns else [""] * row_count
        indices_by_key: dict[tuple[str, str], list[int]] = {}
        for row_idx, (normalized_well_id, state_name) in enumerate(zip(normalized_ids, state_names)):
            if normalized_well_id is not None:
                indices_by_key.setdefault((normalized_well_id, state_name), []).append(row_idx)

        for group_indices in indices_by_key.values():
            if len(group_indices) < 2:
                continue
            anchor_idx = group_indices[0]
            for candidate_idx in group_indices[1:]:
                pair_distance_m = float(
                    haversine_distance_m(
                        latitudes[anchor_idx],
                        longitudes[anchor_idx],
                        latitudes[candidate_idx],
                        longitudes[candidate_idx],
                    )
                )
                if pair_distance_m <= max_well_id_distance_m:
                    first_idx, second_idx = (
                        (anchor_idx, candidate_idx) if anchor_idx < candidate_idx else (candidate_idx, anchor_idx)
                    )
                    if (first_idx, second_idx) not in spatial_edges:
                        edge_sources.append(first_idx)
                        edge_targets.append(second_idx)
                    well_id_edges.add((first_idx, second_idx))

    adjacency_graph = csr_matrix(
        (np.ones(len(edge_sources), dtype=np.int8), (edge_sources, edge_targets)),
        shape=(row_count, row_count),
    )
    component_count, component_labels = connected_components(adjacency_graph, directed=False)

    # Order component IDs deterministically by first row appearance
    first_appearance = np.full(component_count, row_count, dtype=int)
    for row_position, component_id in enumerate(component_labels):
        if row_position < first_appearance[component_id]:
            first_appearance[component_id] = row_position
    sort_order = np.argsort(first_appearance)
    component_remap = np.empty(component_count, dtype=int)
    component_remap[sort_order] = np.arange(component_count)
    ordered_labels = component_remap[component_labels]

    # Classify cluster match method
    component_has_spatial = np.zeros(component_count, dtype=bool)
    component_has_well_id = np.zeros(component_count, dtype=bool)
    for first_idx, _ in spatial_edges:
        component_has_spatial[ordered_labels[first_idx]] = True
    for first_idx, _ in well_id_edges:
        component_has_well_id[ordered_labels[first_idx]] = True

    method_lookup = []
    for component_id in range(component_count):
        has_spatial_match = component_has_spatial[component_id]
        has_id_match = component_has_well_id[component_id]
        if has_spatial_match and has_id_match:
            method_lookup.append("well_id_and_spatial")
        elif has_spatial_match:
            method_lookup.append("spatial_100m")
        elif has_id_match:
            method_lookup.append("well_id")
        else:
            method_lookup.append("singleton")
    method_array = np.asarray(method_lookup, dtype=object)

    matched_df["matched_well_id"] = [f"HW_{component_id + 1:06d}" for component_id in ordered_labels]
    matched_df["well_match_method"] = method_array[ordered_labels]

    # Observation counts, distinct years, and cluster span (max distance from centroid in meters)
    matched_df["_comp_id"] = ordered_labels
    matched_df["_lat_tmp"] = latitudes
    matched_df["_lon_tmp"] = longitudes

    obs_counts = matched_df.groupby("_comp_id")["matched_well_id"].transform("size").astype(int)
    matched_df["well_obs_count"] = obs_counts
    if "year" in matched_df.columns:
        matched_df["well_year_count"] = matched_df.groupby("_comp_id")["year"].transform("nunique").astype(int)
    else:
        matched_df["well_year_count"] = 1

    matched_df["well_is_repeat"] = matched_df["well_obs_count"] >= 2
    matched_df["well_is_multi_year"] = matched_df["well_year_count"] >= 2

    centroid_latitudes = matched_df.groupby("_comp_id")["_lat_tmp"].transform("mean").to_numpy()
    centroid_longitudes = matched_df.groupby("_comp_id")["_lon_tmp"].transform("mean").to_numpy()
    dist_from_centroid = haversine_distance_m(latitudes, longitudes, centroid_latitudes, centroid_longitudes)
    matched_df["_dist_cent"] = dist_from_centroid
    matched_df["well_cluster_span_m"] = np.round(
        2.0 * matched_df.groupby("_comp_id")["_dist_cent"].transform("max"), 2
    )

    return matched_df.drop(columns=["_comp_id", "_lat_tmp", "_lon_tmp", "_dist_cent"])


def compute_well_temporal_variance(
    matched_df: pd.DataFrame,
    params: Sequence[str] = DEFAULT_VARIANCE_PARAMS,
    min_obs: int = 2,
    require_multi_year: bool = False,
) -> pd.DataFrame:
    """
    Compute per-well temporal summary statistics across repeated observations.

    For each matched well and parameter, records:
      - `<param>_median`, `<param>_mean`, `<param>_std`, `<param>_iqr`, `<param>_p90`
      - `<param>_cv_pct` (100 * std / mean)
      - `<param>_p90_to_median` (P90 / median multiplier for Step 13 Monte Carlo bad-year draws)
    """
    if "matched_well_id" not in matched_df.columns:
        raise ValueError("Run match_repeat_wells() before compute_well_temporal_variance().")

    eligibility_mask = matched_df["well_obs_count"] >= min_obs
    if require_multi_year:
        eligibility_mask = eligibility_mask & (matched_df["well_year_count"] >= 2)
    repeat_subset_df = matched_df.loc[eligibility_mask].copy()
    if repeat_subset_df.empty:
        return pd.DataFrame()

    # Derived hardness & alkalinity (mg/L as CaCO3)
    available_params = [param for param in params if param in repeat_subset_df.columns]
    if {"ca", "mg"}.issubset(repeat_subset_df.columns):
        repeat_subset_df["total_hardness_caco3"] = (
            2.497 * repeat_subset_df["ca"].clip(lower=0.0) + 4.118 * repeat_subset_df["mg"].clip(lower=0.0)
        )
        available_params.append("total_hardness_caco3")
    if "hco3" in repeat_subset_df.columns:
        carbonate_term = 1.6664 * repeat_subset_df["co3"].clip(lower=0.0) if "co3" in repeat_subset_df.columns else 0.0
        repeat_subset_df["total_alkalinity_caco3"] = 0.8202 * repeat_subset_df["hco3"].clip(lower=0.0) + carbonate_term
        available_params.append("total_alkalinity_caco3")

    grouped_wells = repeat_subset_df.groupby("matched_well_id", sort=False)
    metadata_columns: dict[str, pd.Series] = {
        "n_obs": grouped_wells["matched_well_id"].size(),
        "n_years": (
            grouped_wells["year"].nunique()
            if "year" in repeat_subset_df.columns
            else pd.Series(1, index=grouped_wells.size().index)
        ),
        "min_year": (
            grouped_wells["year"].min()
            if "year" in repeat_subset_df.columns
            else pd.Series(np.nan, index=grouped_wells.size().index)
        ),
        "max_year": (
            grouped_wells["year"].max()
            if "year" in repeat_subset_df.columns
            else pd.Series(np.nan, index=grouped_wells.size().index)
        ),
        "centroid_lat": grouped_wells["latitude"].mean(),
        "centroid_lon": grouped_wells["longitude"].mean(),
        "well_cluster_span_m": grouped_wells["well_cluster_span_m"].first(),
    }
    if "state_norm" in repeat_subset_df.columns:
        metadata_columns["state_norm"] = grouped_wells["state_norm"].first()
    if "district" in repeat_subset_df.columns:
        metadata_columns["district"] = grouped_wells["district"].first()

    stats_df = pd.DataFrame(metadata_columns).reset_index()

    for parameter in available_params:
        grouped_param = grouped_wells[parameter]
        median_values = grouped_param.median().to_numpy(dtype=float)
        mean_values = grouped_param.mean().to_numpy(dtype=float)
        std_values = grouped_param.std(ddof=1).fillna(0.0).to_numpy(dtype=float)
        q25_values = grouped_param.quantile(0.25).to_numpy(dtype=float)
        q75_values = grouped_param.quantile(0.75).to_numpy(dtype=float)
        p90_values = grouped_param.quantile(0.90).to_numpy(dtype=float)

        cv_pct = np.divide(100.0 * std_values, mean_values, out=np.full_like(mean_values, np.nan), where=mean_values > 1e-9)
        p90_ratio = np.divide(p90_values, median_values, out=np.full_like(median_values, np.nan), where=median_values > 1e-9)

        stats_df[f"{parameter}_median"] = median_values
        stats_df[f"{parameter}_mean"] = mean_values
        stats_df[f"{parameter}_std"] = std_values
        stats_df[f"{parameter}_iqr"] = q75_values - q25_values
        stats_df[f"{parameter}_p90"] = p90_values
        stats_df[f"{parameter}_cv_pct"] = cv_pct
        stats_df[f"{parameter}_p90_to_median"] = p90_ratio

    return stats_df


def compute_seasonal_paired_deltas(
    matched_df: pd.DataFrame,
    params: Sequence[str] = ("ph", "ec", "ca", "mg", "na", "hco3", "cl", "so4", "sio2"),
) -> pd.DataFrame:
    """
    Compute paired Pre-Monsoon vs. Post-Monsoon chemical shifts on matched wells
    that were sampled in both seasons within the same year (or across years).
    """
    if "season_norm" not in matched_df.columns or "matched_well_id" not in matched_df.columns:
        return pd.DataFrame()

    season_lower = matched_df["season_norm"].astype(str).str.lower()
    pre_monsoon_df = matched_df[season_lower.str.contains("pre")].copy()
    post_monsoon_df = matched_df[season_lower.str.contains("post")].copy()
    if pre_monsoon_df.empty or post_monsoon_df.empty:
        return pd.DataFrame()

    available_params = [param for param in params if param in matched_df.columns]
    merge_keys = ["matched_well_id", "year"] if "year" in matched_df.columns else ["matched_well_id"]

    pre_aggregated = pre_monsoon_df.groupby(merge_keys, as_index=False)[available_params].median()
    post_aggregated = post_monsoon_df.groupby(merge_keys, as_index=False)[available_params].median()
    paired_df = pre_aggregated.merge(post_aggregated, on=merge_keys, suffixes=("_pre", "_post"))
    if paired_df.empty:
        return pd.DataFrame()

    if "state_norm" in matched_df.columns:
        well_state_map = matched_df.groupby("matched_well_id")["state_norm"].first()
        paired_df["state_norm"] = paired_df["matched_well_id"].map(well_state_map)

    for parameter in available_params:
        pre_values = paired_df[f"{parameter}_pre"].to_numpy(dtype=float)
        post_values = paired_df[f"{parameter}_post"].to_numpy(dtype=float)
        paired_df[f"{parameter}_post_minus_pre"] = post_values - pre_values
        paired_df[f"{parameter}_post_to_pre_ratio"] = np.divide(
            post_values, pre_values, out=np.full_like(pre_values, np.nan), where=pre_values > 1e-9
        )

    return paired_df


def summarize_regional_variance(
    well_stats_df: pd.DataFrame,
    group_cols: Sequence[str] = ("state_norm",),
    params: Sequence[str] = ("ec", "ca", "mg", "hco3", "cl", "so4", "sio2", "total_hardness_caco3"),
) -> pd.DataFrame:
    """Aggregate repeat-well temporal CV% and P90/median multipliers by region."""
    if well_stats_df.empty:
        return pd.DataFrame()
    valid_group_cols = [col_name for col_name in group_cols if col_name in well_stats_df.columns]
    if not valid_group_cols:
        raise ValueError(f"None of group_cols {group_cols} present in well_stats_df.")

    summary_rows = []
    for group_key, group_df in well_stats_df.groupby(valid_group_cols):
        summary_record: dict[str, object] = {}
        if len(valid_group_cols) == 1:
            summary_record[valid_group_cols[0]] = group_key[0] if isinstance(group_key, tuple) else group_key
        else:
            for col_name, key_value in zip(valid_group_cols, group_key):
                summary_record[col_name] = key_value
        summary_record["n_repeat_wells"] = int(len(group_df))
        summary_record["median_obs_per_well"] = float(group_df["n_obs"].median())
        for parameter in params:
            cv_column = f"{parameter}_cv_pct"
            ratio_column = f"{parameter}_p90_to_median"
            if cv_column in group_df.columns:
                summary_record[f"{parameter}_median_cv_pct"] = float(group_df[cv_column].median())
            if ratio_column in group_df.columns:
                summary_record[f"{parameter}_median_p90_ratio"] = float(group_df[ratio_column].median())
                summary_record[f"{parameter}_p90_p90_ratio"] = float(group_df[ratio_column].quantile(0.90))
        summary_rows.append(summary_record)

    return pd.DataFrame(summary_rows).sort_values("n_repeat_wells", ascending=False).reset_index(drop=True)


def summarize_dc_hub_variance(
    well_stats_df: pd.DataFrame,
    hubs: dict[str, tuple[float, float, float]] = INDIAN_DC_HUBS,
    params: Sequence[str] = ("ec", "ca", "hco3", "cl", "so4", "sio2", "total_hardness_caco3"),
) -> pd.DataFrame:
    """Summarize repeat-well temporal variance within each Indian Data Center hub radius."""
    if well_stats_df.empty:
        return pd.DataFrame()

    centroid_latitudes = well_stats_df["centroid_lat"].to_numpy(dtype=float)
    centroid_longitudes = well_stats_df["centroid_lon"].to_numpy(dtype=float)
    summary_rows = []
    for hub_name, (hub_latitude, hub_longitude, radius_km) in hubs.items():
        distances_km = haversine_distance_m(centroid_latitudes, centroid_longitudes, hub_latitude, hub_longitude) / 1000.0
        hub_subset_df = well_stats_df.loc[distances_km <= radius_km]
        summary_record: dict[str, object] = {
            "hub": hub_name,
            "radius_km": radius_km,
            "n_repeat_wells": int(len(hub_subset_df)),
        }
        for parameter in params:
            cv_column = f"{parameter}_cv_pct"
            ratio_column = f"{parameter}_p90_to_median"
            if not hub_subset_df.empty and cv_column in hub_subset_df.columns:
                summary_record[f"{parameter}_median_cv_pct"] = float(hub_subset_df[cv_column].median())
                summary_record[f"{parameter}_median_p90_ratio"] = float(hub_subset_df[ratio_column].median())
                summary_record[f"{parameter}_p90_p90_ratio"] = float(hub_subset_df[ratio_column].quantile(0.90))
            else:
                summary_record[f"{parameter}_median_cv_pct"] = np.nan
                summary_record[f"{parameter}_median_p90_ratio"] = np.nan
                summary_record[f"{parameter}_p90_p90_ratio"] = np.nan
        summary_rows.append(summary_record)
    return pd.DataFrame(summary_rows)
