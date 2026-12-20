# CGWB 2019–2024 100 m Repeat-Well Matching & Temporal Variance Report

- **Matched clean dataset (`|CBE| <= 10%`, inliers):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_clean_10pct_matched.parquet` (`69,334` rows)
- **Per-well temporal stats:** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_repeat_well_stats.parquet` (`17,814` repeat wells)
- **Paired seasonal deltas:** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_seasonal_paired_deltas.parquet` (`4,947` pre/post pairs)
- **DC Hub temporal variance CSV (for Step 13 Monte Carlo):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_dc_hub_temporal_variance.csv`

## 1. Matching Coverage Summary

| Metric | Value |
|---|---:|
| Clean inlier samples matched | 69,334 |
| Distinct `matched_well_id` clusters | 30,564 |
| Repeat wells (`>= 2` observations) | 17,814 (56,584 rows, 81.6%) |
| Multi-year repeat wells (`>= 2` distinct years) | 16,478 (53,853 rows, 77.7%) |
| Paired same-year Pre vs. Post-Monsoon well observations | 4,947 |
| Median cluster span across repeat wells (m) | 3.6 |
| 95th-pct cluster span across repeat wells (m) | 250.8 |

### Well Cluster Breakdown by Match Method

| Match Method | Unique Wells |
|---|---:|
| `singleton` | 12,750 |
| `spatial_100m` | 11,364 |
| `well_id_and_spatial` | 6,287 |
| `well_id` | 163 |

## 2. Multi-Year Temporal Variability by Cooling Parameter (`n = 16,478` wells)

| Parameter | Median Within-Well CV (%) | Median P90/Median Ratio | 90th-Pct P90/Median Ratio |
|---|---:|---:|---:|
| `ph` | 3.33% | 1.022x | 1.061x |
| `ec` | 22.91% | 1.157x | 1.659x |
| `ca` | 36.83% | 1.267x | 1.924x |
| `mg` | 40.55% | 1.291x | 2.064x |
| `na` | 37.19% | 1.264x | 2.150x |
| `hco3` | 26.92% | 1.180x | 1.631x |
| `cl` | 41.15% | 1.291x | 2.385x |
| `so4` | 58.13% | 1.427x | 3.144x |
| `sio2` | 10.27% | 1.070x | 1.292x |
| `total_hardness_caco3` | 27.10% | 1.188x | 1.679x |
| `total_alkalinity_caco3` | 25.63% | 1.171x | 1.611x |

## 3. Indian Data Center Hub Temporal Variability (50–60 km Radius, Multi-Year Wells)

| Hub | Radius (km) | Repeat Wells | EC Median CV (%) | EC P90/Med (Med / P90) | Hardness Median CV (%) | Hardness P90/Med (Med / P90) | HCO3 Median CV (%) |
|---|---:|---:|---:|---|---:|---|---:|
| Mumbai | 50 | 47 | 18.0% | 1.15x / 1.39x | 19.6% | 1.13x / 1.45x | 18.2% |
| Chennai | 50 | 149 | 19.1% | 1.13x / 1.47x | 28.3% | 1.20x / 1.50x | 26.8% |
| Hyderabad | 50 | 128 | 18.0% | 1.12x / 1.38x | 18.6% | 1.12x / 1.39x | 14.3% |
| Bengaluru | 50 | 28 | 16.1% | 1.12x / 1.42x | 22.1% | 1.14x / 1.37x | 41.5% |
| Pune | 50 | 27 | 22.3% | 1.10x / 1.89x | 24.7% | 1.17x / 2.22x | 28.2% |
| Delhi-NCR | 60 | 253 | 24.2% | 1.14x / 1.90x | 31.9% | 1.23x / 1.82x | 37.5% |

## 4. Paired Pre- vs. Post-Monsoon Seasonal Shift (Median Post/Pre Ratio)

| Parameter | Paired Wells | Median Pre | Median Post | Median Post/Pre Ratio |
|---|---:|---:|---:|---:|
| `ph` | 4,947 | 7.64 | 7.59 | 0.999x |
| `ec` | 4,947 | 940.00 | 928.00 | 1.000x |
| `ca` | 4,947 | 60.00 | 64.00 | 1.000x |
| `mg` | 4,947 | 29.00 | 28.00 | 1.000x |
| `hco3` | 4,947 | 333.00 | 338.00 | 1.000x |
| `cl` | 4,947 | 75.00 | 71.00 | 1.000x |
| `so4` | 4,947 | 37.00 | 38.00 | 1.000x |
| `sio2` | 4,947 | 25.43 | 26.00 | 1.000x |

## 5. Top 10 States by Multi-Year Repeat Well Count

| State | Multi-Year Wells | Median Obs/Well | EC Median CV (%) | Hardness Median CV (%) | HCO3 Median CV (%) | SiO2 Median CV (%) |
|---|---:|---:|---:|---:|---:|---:|
| Uttar Pradesh | 1,540 | 3.0 | 15.7% | 18.4% | 17.2% | 11.2% |
| Maharashtra | 1,492 | 3.0 | 18.7% | 24.0% | 25.9% | 9.3% |
| Odisha | 1,350 | 4.0 | 31.3% | 33.3% | 35.9% | 6.1% |
| Madhya Pradesh | 1,300 | 4.0 | 20.9% | 26.8% | 23.7% | 22.6% |
| Tamil Nadu | 1,141 | 3.0 | 26.9% | 28.1% | 28.5% | 7.0% |
| West Bengal | 976 | 3.0 | 22.1% | 27.3% | 28.6% | 10.7% |
| Rajasthan | 907 | 3.0 | 32.6% | 36.6% | 30.4% | 8.7% |
| Chhattisgarh | 866 | 3.0 | 40.3% | 39.8% | 37.0% | 26.4% |
| Telangana | 814 | 3.0 | 19.3% | 24.2% | 17.9% | 6.9% |
| Karnataka | 741 | 2.0 | 25.2% | 32.0% | 36.7% | 19.6% |

_Total districts with multi-year repeat wells: `909`. Completed in 74.5s._