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


def normalize_well_id(value: object) -> str | None:
    """Normalize CGWB `well_id` strings (strip parentheses/whitespace; return None if missing)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "-"}:
        return None
    cleaned = re.sub(r"^[(\s]+|[)\s]+$", "", text).upper()
    return cleaned or None


def haversine_distance_m(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Compute great-circle haversine distance in meters between WGS84 coordinates."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = phi2 - phi1
    dlambda = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def match_repeat_wells(
    df: pd.DataFrame,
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
    if not {"latitude", "longitude"}.issubset(df.columns):
        raise ValueError("DataFrame must contain 'latitude' and 'longitude' columns.")
    if df.empty:
        out = df.copy()
        out["matched_well_id"] = pd.Series(dtype=object)
        out["well_obs_count"] = pd.Series(dtype=int)
        out["well_year_count"] = pd.Series(dtype=int)
        out["well_is_repeat"] = pd.Series(dtype=bool)
        out["well_is_multi_year"] = pd.Series(dtype=bool)
        out["well_match_method"] = pd.Series(dtype=object)
        out["well_cluster_span_m"] = pd.Series(dtype=float)
        return out

    out = df.copy()
    n = len(out)
    lats = pd.to_numeric(out["latitude"], errors="coerce").to_numpy(dtype=float)
    lons = pd.to_numeric(out["longitude"], errors="coerce").to_numpy(dtype=float)
    if np.isnan(lats).any() or np.isnan(lons).any():
        raise ValueError("Coordinates contain NaNs; filter valid coordinates before well matching.")

    coords_rad = np.radians(np.column_stack([lats, lons]))
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = max_distance_m / EARTH_RADIUS_M
    neighbors = tree.query_radius(coords_rad, r=radius_rad)

    edge_i: list[int] = []
    edge_j: list[int] = []
    spatial_edges: set[tuple[int, int]] = set()
    id_edges: set[tuple[int, int]] = set()

    for i, nbrs in enumerate(neighbors):
        for j in nbrs:
            if i < j:
                edge_i.append(i)
                edge_j.append(int(j))
                spatial_edges.add((i, int(j)))

    # Link matching normalized well_ids only when spatially consistent
    if "well_id" in out.columns and max_well_id_distance_m > 0:
        norm_ids = [normalize_well_id(v) for v in out["well_id"]]
        states = out["state_norm"].astype(str).tolist() if "state_norm" in out.columns else [""] * n
        by_key: dict[tuple[str, str], list[int]] = {}
        for idx, (wid, st) in enumerate(zip(norm_ids, states)):
            if wid is not None:
                by_key.setdefault((wid, st), []).append(idx)

        for idxs in by_key.values():
            if len(idxs) < 2:
                continue
            anchor = idxs[0]
            for other in idxs[1:]:
                dist = float(haversine_distance_m(lats[anchor], lons[anchor], lats[other], lons[other]))
                if dist <= max_well_id_distance_m:
                    a, b = (anchor, other) if anchor < other else (other, anchor)
                    if (a, b) not in spatial_edges:
                        edge_i.append(a)
                        edge_j.append(b)
                    id_edges.add((a, b))

    graph = csr_matrix(
        (np.ones(len(edge_i), dtype=np.int8), (edge_i, edge_j)),
        shape=(n, n),
    )
    n_comp, comp_labels = connected_components(graph, directed=False)

    # Order component IDs deterministically by first row appearance
    first_pos = np.full(n_comp, n, dtype=int)
    for pos, cid in enumerate(comp_labels):
        if pos < first_pos[cid]:
            first_pos[cid] = pos
    order = np.argsort(first_pos)
    remap = np.empty(n_comp, dtype=int)
    remap[order] = np.arange(n_comp)
    ordered_labels = remap[comp_labels]

    # Classify cluster match method
    comp_has_spatial = np.zeros(n_comp, dtype=bool)
    comp_has_id = np.zeros(n_comp, dtype=bool)
    for a, _ in spatial_edges:
        comp_has_spatial[ordered_labels[a]] = True
    for a, _ in id_edges:
        comp_has_id[ordered_labels[a]] = True

    method_lookup = []
    for cid in range(n_comp):
        s_flag = comp_has_spatial[cid]
        i_flag = comp_has_id[cid]
        if s_flag and i_flag:
            method_lookup.append("well_id_and_spatial")
        elif s_flag:
            method_lookup.append("spatial_100m")
        elif i_flag:
            method_lookup.append("well_id")
        else:
            method_lookup.append("singleton")
    method_arr = np.asarray(method_lookup, dtype=object)

    out["matched_well_id"] = [f"HW_{cid + 1:06d}" for cid in ordered_labels]
    out["well_match_method"] = method_arr[ordered_labels]

    # Observation counts, distinct years, and cluster span (max distance from centroid in meters)
    out["_comp_id"] = ordered_labels
    out["_lat_tmp"] = lats
    out["_lon_tmp"] = lons

    counts = out.groupby("_comp_id")["matched_well_id"].transform("size").astype(int)
    out["well_obs_count"] = counts
    if "year" in out.columns:
        out["well_year_count"] = out.groupby("_comp_id")["year"].transform("nunique").astype(int)
    else:
        out["well_year_count"] = 1

    out["well_is_repeat"] = out["well_obs_count"] >= 2
    out["well_is_multi_year"] = out["well_year_count"] >= 2

    cent_lat = out.groupby("_comp_id")["_lat_tmp"].transform("mean").to_numpy()
    cent_lon = out.groupby("_comp_id")["_lon_tmp"].transform("mean").to_numpy()
    dist_from_centroid = haversine_distance_m(lats, lons, cent_lat, cent_lon)
    out["_dist_cent"] = dist_from_centroid
    out["well_cluster_span_m"] = np.round(
        2.0 * out.groupby("_comp_id")["_dist_cent"].transform("max"), 2
    )

    return out.drop(columns=["_comp_id", "_lat_tmp", "_lon_tmp", "_dist_cent"])


def compute_well_temporal_variance(
    df_matched: pd.DataFrame,
    params: Sequence[str] = DEFAULT_VARIANCE_PARAMS,
    min_obs: int = 2,
    require_multi_year: bool = False,
) -> pd.DataFrame:
    """
    Compute per-well temporal summary statistics across repeated observations.

    For each matched well and parameter `p`, records:
      - `<p>_median`, `<p>_mean`, `<p>_std`, `<p>_iqr`, `<p>_p90`
      - `<p>_cv_pct` (100 * std / mean)
      - `<p>_p90_to_median` (P90 / median multiplier for Step 13 Monte Carlo bad-year draws)
    """
    if "matched_well_id" not in df_matched.columns:
        raise ValueError("Run match_repeat_wells() before compute_well_temporal_variance().")

    mask = df_matched["well_obs_count"] >= min_obs
    if require_multi_year:
        mask = mask & (df_matched["well_year_count"] >= 2)
    sub = df_matched.loc[mask].copy()
    if sub.empty:
        return pd.DataFrame()

    # Derived hardness & alkalinity (mg/L as CaCO3)
    available_params = [p for p in params if p in sub.columns]
    if {"ca", "mg"}.issubset(sub.columns):
        sub["total_hardness_caco3"] = 2.497 * sub["ca"].clip(lower=0.0) + 4.118 * sub["mg"].clip(lower=0.0)
        available_params.append("total_hardness_caco3")
    if "hco3" in sub.columns:
        co3_term = 1.6664 * sub["co3"].clip(lower=0.0) if "co3" in sub.columns else 0.0
        sub["total_alkalinity_caco3"] = 0.8202 * sub["hco3"].clip(lower=0.0) + co3_term
        available_params.append("total_alkalinity_caco3")

    grouped = sub.groupby("matched_well_id", sort=False)
    meta_dict: dict[str, pd.Series] = {
        "n_obs": grouped["matched_well_id"].size(),
        "n_years": grouped["year"].nunique() if "year" in sub.columns else pd.Series(1, index=grouped.size().index),
        "min_year": grouped["year"].min() if "year" in sub.columns else pd.Series(np.nan, index=grouped.size().index),
        "max_year": grouped["year"].max() if "year" in sub.columns else pd.Series(np.nan, index=grouped.size().index),
        "centroid_lat": grouped["latitude"].mean(),
        "centroid_lon": grouped["longitude"].mean(),
        "well_cluster_span_m": grouped["well_cluster_span_m"].first(),
    }
    if "state_norm" in sub.columns:
        meta_dict["state_norm"] = grouped["state_norm"].first()
    if "district" in sub.columns:
        meta_dict["district"] = grouped["district"].first()

    out = pd.DataFrame(meta_dict).reset_index()

    for p in available_params:
        g_p = grouped[p]
        med = g_p.median().to_numpy(dtype=float)
        mean = g_p.mean().to_numpy(dtype=float)
        std = g_p.std(ddof=1).fillna(0.0).to_numpy(dtype=float)
        q25 = g_p.quantile(0.25).to_numpy(dtype=float)
        q75 = g_p.quantile(0.75).to_numpy(dtype=float)
        p90 = g_p.quantile(0.90).to_numpy(dtype=float)

        cv_pct = np.divide(100.0 * std, mean, out=np.full_like(mean, np.nan), where=mean > 1e-9)
        p90_ratio = np.divide(p90, med, out=np.full_like(med, np.nan), where=med > 1e-9)

        out[f"{p}_median"] = med
        out[f"{p}_mean"] = mean
        out[f"{p}_std"] = std
        out[f"{p}_iqr"] = q75 - q25
        out[f"{p}_p90"] = p90
        out[f"{p}_cv_pct"] = cv_pct
        out[f"{p}_p90_to_median"] = p90_ratio

    return out


def compute_seasonal_paired_deltas(
    df_matched: pd.DataFrame,
    params: Sequence[str] = ("ph", "ec", "ca", "mg", "na", "hco3", "cl", "so4", "sio2"),
) -> pd.DataFrame:
    """
    Compute paired Pre-Monsoon vs. Post-Monsoon chemical shifts on matched wells
    that were sampled in both seasons within the same year (or across years).
    """
    if "season_norm" not in df_matched.columns or "matched_well_id" not in df_matched.columns:
        return pd.DataFrame()

    s_norm = df_matched["season_norm"].astype(str).str.lower()
    pre = df_matched[s_norm.str.contains("pre")].copy()
    post = df_matched[s_norm.str.contains("post")].copy()
    if pre.empty or post.empty:
        return pd.DataFrame()

    avail = [p for p in params if p in df_matched.columns]
    key_cols = ["matched_well_id", "year"] if "year" in df_matched.columns else ["matched_well_id"]

    pre_agg = pre.groupby(key_cols, as_index=False)[avail].median()
    post_agg = post.groupby(key_cols, as_index=False)[avail].median()
    paired = pre_agg.merge(post_agg, on=key_cols, suffixes=("_pre", "_post"))
    if paired.empty:
        return pd.DataFrame()

    if "state_norm" in df_matched.columns:
        st_map = df_matched.groupby("matched_well_id")["state_norm"].first()
        paired["state_norm"] = paired["matched_well_id"].map(st_map)

    for p in avail:
        pre_v = paired[f"{p}_pre"].to_numpy(dtype=float)
        post_v = paired[f"{p}_post"].to_numpy(dtype=float)
        paired[f"{p}_post_minus_pre"] = post_v - pre_v
        paired[f"{p}_post_to_pre_ratio"] = np.divide(
            post_v, pre_v, out=np.full_like(pre_v, np.nan), where=pre_v > 1e-9
        )

    return paired


def summarize_regional_variance(
    well_stats: pd.DataFrame,
    group_cols: Sequence[str] = ("state_norm",),
    params: Sequence[str] = ("ec", "ca", "mg", "hco3", "cl", "so4", "sio2", "total_hardness_caco3"),
) -> pd.DataFrame:
    """Aggregate repeat-well temporal CV% and P90/median multipliers by region."""
    if well_stats.empty:
        return pd.DataFrame()
    cols = [c for c in group_cols if c in well_stats.columns]
    if not cols:
        raise ValueError(f"None of group_cols {group_cols} present in well_stats.")

    rows = []
    for key, grp in well_stats.groupby(cols):
        rec: dict[str, object] = {}
        if len(cols) == 1:
            rec[cols[0]] = key[0] if isinstance(key, tuple) else key
        else:
            for c, val in zip(cols, key):
                rec[c] = val
        rec["n_repeat_wells"] = int(len(grp))
        rec["median_obs_per_well"] = float(grp["n_obs"].median())
        for p in params:
            cv_col = f"{p}_cv_pct"
            rat_col = f"{p}_p90_to_median"
            if cv_col in grp.columns:
                rec[f"{p}_median_cv_pct"] = float(grp[cv_col].median())
            if rat_col in grp.columns:
                rec[f"{p}_median_p90_ratio"] = float(grp[rat_col].median())
                rec[f"{p}_p90_p90_ratio"] = float(grp[rat_col].quantile(0.90))
        rows.append(rec)

    return pd.DataFrame(rows).sort_values("n_repeat_wells", ascending=False).reset_index(drop=True)


def summarize_dc_hub_variance(
    well_stats: pd.DataFrame,
    hubs: dict[str, tuple[float, float, float]] = INDIAN_DC_HUBS,
    params: Sequence[str] = ("ec", "ca", "hco3", "cl", "so4", "sio2", "total_hardness_caco3"),
) -> pd.DataFrame:
    """Summarize repeat-well temporal variance within each Indian Data Center hub radius."""
    if well_stats.empty:
        return pd.DataFrame()

    lats = well_stats["centroid_lat"].to_numpy(dtype=float)
    lons = well_stats["centroid_lon"].to_numpy(dtype=float)
    rows = []
    for hub_name, (h_lat, h_lon, radius_km) in hubs.items():
        dists_km = haversine_distance_m(lats, lons, h_lat, h_lon) / 1000.0
        sub = well_stats.loc[dists_km <= radius_km]
        rec: dict[str, object] = {
            "hub": hub_name,
            "radius_km": radius_km,
            "n_repeat_wells": int(len(sub)),
        }
        for p in params:
            cv_col = f"{p}_cv_pct"
            rat_col = f"{p}_p90_to_median"
            if not sub.empty and cv_col in sub.columns:
                rec[f"{p}_median_cv_pct"] = float(sub[cv_col].median())
                rec[f"{p}_median_p90_ratio"] = float(sub[rat_col].median())
                rec[f"{p}_p90_p90_ratio"] = float(sub[rat_col].quantile(0.90))
            else:
                rec[f"{p}_median_cv_pct"] = np.nan
                rec[f"{p}_median_p90_ratio"] = np.nan
                rec[f"{p}_p90_p90_ratio"] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)
