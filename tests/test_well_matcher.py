"""Unit tests for Step 4: 100 m repeat-well matching and temporal variance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.qa.well_matcher_100m import (
    compute_seasonal_paired_deltas,
    compute_well_temporal_variance,
    haversine_distance_m,
    match_repeat_wells,
    normalize_well_id,
    summarize_dc_hub_variance,
)


def test_normalize_well_id():
    assert normalize_well_id(" (W244503085400701) ") == "W244503085400701"
    assert normalize_well_id("none") is None
    assert normalize_well_id(np.nan) is None


def test_spatial_100m_and_well_id_distance_guard():
    # ~0.00045 deg lat ≈ 50 m; ~0.0022 deg lat ≈ 245 m; 1.0 deg ≈ 111 km
    sample_wells_df = pd.DataFrame(
        [
            {"well_id": None, "state_norm": "Tamil Nadu", "year": 2023, "latitude": 13.0000, "longitude": 80.2000},
            {"well_id": None, "state_norm": "Tamil Nadu", "year": 2024, "latitude": 13.00045, "longitude": 80.2000},  # ~50m
            {"well_id": None, "state_norm": "Tamil Nadu", "year": 2024, "latitude": 13.0025, "longitude": 80.2000},   # ~278m
            {"well_id": "(W100)", "state_norm": "Karnataka", "year": 2019, "latitude": 12.9700, "longitude": 77.5900},
            {"well_id": "w100", "state_norm": "Karnataka", "year": 2021, "latitude": 12.9725, "longitude": 77.5900},   # ~278m, same ID
            {"well_id": "W100", "state_norm": "Maharashtra", "year": 2020, "latitude": 19.0700, "longitude": 72.8700}, # >600km collision
        ]
    )
    assert haversine_distance_m(13.0000, 80.2000, 13.00045, 80.2000) < 100.0
    assert haversine_distance_m(13.0000, 80.2000, 13.0025, 80.2000) > 100.0

    matched_df = match_repeat_wells(sample_wells_df, max_distance_m=100.0, max_well_id_distance_m=500.0)
    # Rows 0 and 1 share matched_well_id via spatial_100m
    assert matched_df.loc[0, "matched_well_id"] == matched_df.loc[1, "matched_well_id"]
    assert matched_df.loc[0, "well_match_method"] == "spatial_100m"
    assert matched_df.loc[2, "matched_well_id"] != matched_df.loc[0, "matched_well_id"]
    assert matched_df.loc[2, "well_match_method"] == "singleton"

    # Rows 3 and 4 share normalized well_id within 500 m; row 5 (>600 km) must NOT merge
    assert matched_df.loc[3, "matched_well_id"] == matched_df.loc[4, "matched_well_id"]
    assert matched_df.loc[3, "well_match_method"] == "well_id"
    assert matched_df.loc[5, "matched_well_id"] != matched_df.loc[3, "matched_well_id"]


def test_temporal_variance_and_seasonal_deltas():
    observations_df = pd.DataFrame(
        [
            {
                "well_id": None,
                "state_norm": "Tamil Nadu",
                "district": "Chennai",
                "year": 2023,
                "season_norm": "Pre-Monsoon",
                "latitude": 13.0800,
                "longitude": 80.2700,
                "ph": 7.5,
                "ec": 1000.0,
                "ca": 50.0,
                "mg": 20.0,
                "na": 100.0,
                "k": 5.0,
                "hco3": 250.0,
                "co3": 0.0,
                "cl": 150.0,
                "so4": 40.0,
                "no3": 10.0,
                "sio2": 30.0,
            },
            {
                "well_id": None,
                "state_norm": "Tamil Nadu",
                "district": "Chennai",
                "year": 2024,
                "season_norm": "Pre-Monsoon",
                "latitude": 13.0802,
                "longitude": 80.2701,
                "ph": 7.7,
                "ec": 1400.0,
                "ca": 70.0,
                "mg": 30.0,
                "na": 140.0,
                "k": 6.0,
                "hco3": 300.0,
                "co3": 0.0,
                "cl": 210.0,
                "so4": 60.0,
                "no3": 15.0,
                "sio2": 36.0,
            },
            {
                "well_id": None,
                "state_norm": "Tamil Nadu",
                "district": "Chennai",
                "year": 2024,
                "season_norm": "Post-Monsoon",
                "latitude": 13.0801,
                "longitude": 80.2700,
                "ph": 7.3,
                "ec": 800.0,
                "ca": 40.0,
                "mg": 16.0,
                "na": 80.0,
                "k": 4.0,
                "hco3": 200.0,
                "co3": 0.0,
                "cl": 110.0,
                "so4": 30.0,
                "no3": 8.0,
                "sio2": 28.0,
            },
        ]
    )
    matched_df = match_repeat_wells(observations_df, max_distance_m=100.0)
    assert matched_df["matched_well_id"].nunique() == 1
    assert matched_df["well_obs_count"].iloc[0] == 3
    assert matched_df["well_year_count"].iloc[0] == 2

    well_stats_df = compute_well_temporal_variance(matched_df, min_obs=2, require_multi_year=True)
    assert len(well_stats_df) == 1
    assert well_stats_df["ec_median"].iloc[0] == pytest.approx(1000.0)
    assert well_stats_df["ec_p90"].iloc[0] == pytest.approx(1320.0)
    assert well_stats_df["ec_p90_to_median"].iloc[0] == pytest.approx(1.32)

    seasonal_deltas_df = compute_seasonal_paired_deltas(matched_df)
    assert len(seasonal_deltas_df) == 1
    assert seasonal_deltas_df["ec_post_minus_pre"].iloc[0] == pytest.approx(-600.0)
    assert seasonal_deltas_df["ec_post_to_pre_ratio"].iloc[0] == pytest.approx(800.0 / 1400.0)

    hub_summary_df = summarize_dc_hub_variance(well_stats_df)
    chennai_row = hub_summary_df[hub_summary_df["hub"] == "Chennai"].iloc[0]
    assert chennai_row["n_repeat_wells"] == 1
    assert chennai_row["ec_median_p90_ratio"] == pytest.approx(1.32)
