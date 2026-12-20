# CGWB 2019–2024 Random Forest Silica ($\text{SiO}_2$) Imputation Report

- **Output (`|CBE| <= 10%`):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_qa_10pct_sio2.parquet` (`70,035` rows, zero missing `sio2`)
- **Output (`|CBE| <= 5%` clean):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_qa_5pct_sio2.parquet` (`65,273` rows, zero missing `sio2`)
- **Notes:** Pre-step-9 baseline uses hydrochemistry + coordinates (`latitude`, `longitude`); `SilicaRandomForestImputer` accepts `geology_cols` for Step 9 GSI lithology integration.

## 1. Measured $\text{SiO}_2$ Audit (`|CBE| <= 10%` Pool)

| Category | Count | % of Pool (`70,035`) |
|---|---:|---:|
| Raw non-null `sio2` rows | 16,161 | 23.08% |
| Missing `sio2` rows | 53,874 | 76.92% |
| Corrupted batch excluded & re-estimated (`Karnataka 2019`) | 654 | 0.93% |
| Extreme spikes excluded & re-estimated (`sio2 > 150 mg/L`) | 6 | 0.01% |
| Preserved valid zero/BDL `sio2` (e.g. West Bengal 2024) | 125 | 0.18% |
| Preserved measured `sio2` (`is_silica_estimated = False`) | 15,501 | 22.13% |
| RF-estimated `sio2` (`is_silica_estimated = True`) | 54,534 | 77.87% |
| Clean positive inlier training pool (`RF-SiO2`) | 15,199 | 21.70% |

## 2. Out-of-Fold Cross-Validation Benchmarks

| Model Variant | Dataset | CV Scheme | OOF RMSE (mg/L) | OOF MAE (mg/L) | OOF $R^2$ |
|---|---|---|---:|---:|---:|
| Chem-Only RF | `|CBE| <= 10%` | Random 5-Fold | 13.264 | 9.473 | 0.247 |
| Chem-Only RF | `|CBE| <= 10%` | Spatial Block 5-Fold (25 clusters) | 14.943 | 10.859 | 0.044 |
| Chem-Only RF | `|CBE| <= 10%` | Leave-State-Group 5-Fold | 16.403 | 12.272 | -0.152 |
| Chem + Lat/Lon RF | `|CBE| <= 10%` | Random 5-Fold | 10.361 | 7.014 | 0.540 |
| Chem + Lat/Lon RF | `|CBE| <= 10%` | Spatial Block 5-Fold (25 clusters) | 12.343 | 8.574 | 0.348 |
| Chem + Lat/Lon RF | `|CBE| <= 10%` | Leave-State-Group 5-Fold | 16.883 | 12.684 | -0.221 |
| Chem + Lat/Lon RF | `|CBE| <= 5%` | Random 5-Fold | 10.447 | 7.093 | 0.535 |
| Chem + Lat/Lon RF | `|CBE| <= 5%` | Spatial Block 5-Fold (25 clusters) | 12.740 | 9.019 | 0.308 |
| Chem + Lat/Lon RF | `|CBE| <= 5%` | Leave-State-Group 5-Fold | 16.868 | 12.630 | -0.213 |

## 3. Top 10 Feature Importances (`Chem + Lat/Lon RF`, `|CBE| <= 10%`)

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `latitude` | 0.3279 |
| 2 | `longitude` | 0.2735 |
| 3 | `log_k` | 0.0437 |
| 4 | `ph` | 0.0316 |
| 5 | `log_f` | 0.0311 |
| 6 | `log_mg` | 0.0303 |
| 7 | `log_ca` | 0.0302 |
| 8 | `log_no3` | 0.0283 |
| 9 | `ratio_na_ca_mg` | 0.0282 |
| 10 | `log_ec` | 0.0271 |

## 4. Post-Imputation $\text{SiO}_2$ Summary Across Key Data Center Hub States

| State | Total Rows | Measured Rows | Estimated Rows | Median Measured (mg/L) | Median Estimated (mg/L) | Overall Median (mg/L) |
|---|---:|---:|---:|---:|---:|---:|
| Maharashtra | 5,342 | 0 | 5,342 | — | 36.31 | 36.31 |
| Tamil Nadu | 4,548 | 0 | 4,548 | — | 36.98 | 36.98 |
| Karnataka | 2,761 | 637 | 2,124 | 38.00 | 34.62 | 35.26 |
| Telangana | 3,281 | 0 | 3,281 | — | 33.99 | 33.99 |
| Uttar Pradesh | 5,313 | 2,290 | 3,023 | 29.00 | 28.80 | 28.86 |
| Haryana | 3,186 | 1,671 | 1,515 | 18.00 | 18.35 | 18.29 |
| Delhi | 399 | 147 | 252 | 21.00 | 21.55 | 21.48 |
| Gujarat | 2,683 | 599 | 2,084 | 42.00 | 42.81 | 42.77 |
| West Bengal | 3,925 | 575 | 3,350 | 6.00 | 7.55 | 7.39 |
| Madhya Pradesh | 6,285 | 4,488 | 1,797 | 33.00 | 33.50 | 33.00 |

_Completed in 281.1s._