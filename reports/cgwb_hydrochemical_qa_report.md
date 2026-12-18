# CGWB 2019–2024 Hydrochemical Quality Assurance Report

- **Primary QA dataset (`|CBE| <= 10%`, includes `passes_cbe_5pct` & `is_outlier_iforest` flags):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_qa_10pct.parquet` (`70,035` rows)
- **Strict clean dataset (`|CBE| <= 5%`, Isolation Forest inliers only):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_qa_5pct.parquet` (`65,273` rows)

## 1. Sample Filtering & Attrition Summary

| Pipeline Gate | Surviving Samples | Removed at Gate | % of Raw (`75,156`) |
|---|---:|---:|---:|
| Raw extracted CGWB rows | 75,156 | 0 | 100.00% |
| Valid India coordinates (`lat ∈ [6,38], lon ∈ [68,98]`) | 74,684 | 472 | 99.37% |
| Core ions present (`pH, EC, Ca, Mg, Na, K, HCO3, Cl`) | 72,076 | 2,608 | 95.90% |
| Physically plausible (`pH ∈ [3,12], EC > 0, ions >= 0`) | 72,064 | 12 | 95.89% |
| Ionic Charge Balance `|CBE| <= 10%` | 70,035 | 2,029 | 93.19% |
| `+` Isolation Forest inliers (`|CBE| <= 10%`, clean) | 69,334 | 701 | 92.25% |
| Ionic Charge Balance `|CBE| <= 5%` (strict) | 65,920 | 4,115 | 87.71% |
| `+` Isolation Forest inliers (`|CBE| <= 5%`, clean) | 65,273 | 647 | 86.85% |

## 2. Comparison: `±5%` vs. `±10%` Charge-Balance Cut-offs (Inliers Only)

| Metric / Parameter (Median) | `|CBE| <= 10%` Clean (`n=69,334`) | `|CBE| <= 5%` Clean (`n=65,273`) | Diff (%) |
|---|---:|---:|---:|
| `ph` | 7.76 | 7.76 | +0.00% |
| `ec` | 818.15 | 842.00 | +2.92% |
| `ca` | 50.00 | 51.00 | +2.00% |
| `mg` | 28.00 | 29.00 | +3.57% |
| `na` | 56.59 | 59.00 | +4.26% |
| `k` | 4.00 | 4.00 | +0.00% |
| `hco3` | 284.00 | 293.00 | +3.17% |
| `co3` | 0.00 | 0.00 | +0.00% |
| `cl` | 67.00 | 70.90 | +5.82% |
| `so4` | 31.00 | 32.30 | +4.19% |
| `no3` | 15.00 | 15.90 | +6.00% |
| `sio2` | 23.00 | 23.00 | +0.00% |

### Year-wise Survival Across `±5%` and `±10%` Cut-offs

| Year | Physically Valid | `|CBE| <= 10%` Clean | `|CBE| <= 5%` Clean | `|CBE| <= 5%` Retention vs `10%` |
|---|---:|---:|---:|---:|
| 2019 | 13,482 | 12,696 | 11,407 | 89.8% |
| 2020 | 6,784 | 6,624 | 6,288 | 94.9% |
| 2021 | 8,926 | 8,508 | 8,145 | 95.7% |
| 2022 | 13,526 | 12,885 | 12,482 | 96.9% |
| 2023 | 15,241 | 14,883 | 14,395 | 96.7% |
| 2024 | 14,105 | 13,738 | 12,556 | 91.4% |

## 3. BDL Replacements (`0.5 × DL`) and MICE Imputation Counts

| Parameter | BDL Replaced (`0.5 × DL`, Raw Pool) | MICE Imputed (`|CBE| <= 10%` Pool) |
|---|---:|---:|
| `co3` | 1,504 | 1,341 |
| `so4` | 502 | 183 |
| `no3` | 427 | 1,398 |
| `mg` | 24 | 0 |
| `k` | 51 | 0 |
| `f` | 241 | 232 |
| `sio2` | 1 | 0 |

> **Note:** `sio2` is intentionally excluded from MICE imputation here and reserved for geology-informed Random Forest estimation.

## 4. Isolation Forest Anomaly Summary

- **Flagged anomalies (`contamination=0.01`):** `701` out of `70,035` samples passing `|CBE| <= 10%`.

| Year | State | District | pH | EC (`µS/cm`) | Ca | Mg | Cl | SO4 | CBE (%) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2023 | Haryana | Sonipat | 8.48 | 9860 | 28.0 | 272.0 | 1936.0 | 445.0 | +1.74% |
| 2019 | Rajasthan | NAGAUR | 8.89 | 9000 | 16.0 | 243.2 | 1588.0 | 1595.0 | +0.11% |
| 2020 | Uttar Pradesh | Mathura | 7.40 | 27200 | 1180.0 | 276.0 | 7871.0 | 1520.0 | +2.48% |
| 2024 | Gujarat | Patan | 9.39 | 11087 | 81.0 | 590.0 | 2843.0 | 675.0 | +2.13% |
| 2022 | Rajasthan | BARMER | 8.41 | 22750 | 120.0 | 194.6 | 3793.0 | 4284.0 | +0.07% |
| 2020 | Rajasthan | BARMER | 8.70 | 12760 | 80.0 | 146.0 | 3510.0 | 930.0 | +0.02% |
| 2019 | Gujarat | Ahmedabad | 8.50 | 20980 | 200.0 | 1277.0 | 6000.0 | 557.0 | -0.34% |
| 2023 | Rajasthan | Jodhpur | 8.56 | 18000 | 200.0 | 195.0 | 5530.0 | 502.0 | +0.14% |
