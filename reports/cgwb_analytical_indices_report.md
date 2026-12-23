# CGWB 2019–2024 Analytical Scaling & Corrosivity Indices Report (30–50 °C)

- **Output (`|CBE| <= 10%` clean):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_clean_10pct_indices.parquet` (`69,334` rows)
- **Output (`|CBE| <= 5%` clean):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_clean_5pct_indices.parquet` (`65,273` rows)
- **Formulation:** Plummer–Busenberg (1982) / Harned–Owen constants, exact ion-based ionic strength, Davies activity corrections, and closed-system equilibrium CCPP.

## 1. Condenser Temperature Sweep (`|CBE| <= 10%`, `n = 69,334`)

| Temp (°C) | Median `pHs` | Median `LSI` | Median `RSI` | Median `PSI` | Median `CCPP` (mg/L) | High Risk (`LSI>=0.5`) | Medium Risk (`0..0.5`) | Low Risk (`LSI<0`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 7.261 | +0.526 | 6.704 | 6.484 | +20.15 | 52.3% | 28.1% | 19.6% |
| 35 | 7.195 | +0.593 | 6.573 | 6.352 | +23.00 | 57.6% | 24.8% | 17.6% |
| 40 | 7.131 | +0.657 | 6.445 | 6.224 | +25.93 | 62.4% | 21.7% | 16.0% |
| 45 | 7.068 | +0.719 | 6.320 | 6.099 | +28.91 | 66.5% | 18.8% | 14.7% |
| 50 | 7.007 | +0.780 | 6.197 | 5.976 | +32.03 | 70.0% | 16.5% | 13.5% |

## 2. Larson–Skold Corrosivity & `±5%` vs. `±10%` CBE Comparison (40 °C Baseline)

- **Larson–Skold (`|CBE| <= 10%`):** median = `0.660` | Low (`<0.8`): `58.1%`, Medium (`0.8–1.2`): `14.8%`, High (`>1.2`): `27.1%`.
- **Dual high-risk waters (High Scaling at 40 °C AND High Corrosion):** `11,366` samples (16.4%).

| Metric (40 °C Median) | `|CBE| <= 10%` (`n=69,334`) | `|CBE| <= 5%` (`n=65,273`) | Diff |
|---|---:|---:|---:|
| `lsi_40c` | +0.657 | +0.670 | +0.014 |
| `rsi_40c` | +6.445 | +6.418 | -0.027 |
| `psi_40c` | +6.224 | +6.175 | -0.050 |
| `ccpp_40c` | +25.928 | +27.226 | +1.297 |
| `larson_skold` | +0.660 | +0.656 | -0.004 |
| `lsi_safe_coc_40c` | +1.000 | +1.000 | +0.000 |

## 3. Indian Data Center Hub Analytical Summary (40 °C Condenser Scenario)

| Hub | Radius (km) | Samples | Median Hardness | Median Alk | Median `LSI` (40 °C) | Median `CCPP` (mg/L) | Median `Larson–Skold` | High Scaling (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mumbai | 50 | 170 | 237.5 | 239.5 | +0.641 | +27.12 | 0.399 | 62.4% |
| Chennai | 50 | 552 | 328.6 | 230.5 | +0.364 | +19.76 | 1.579 | 36.2% |
| Hyderabad | 50 | 487 | 369.1 | 320.7 | +0.452 | +43.93 | 0.707 | 44.1% |
| Bengaluru | 50 | 138 | 283.3 | 205.1 | +0.742 | +23.64 | 1.411 | 75.4% |
| Pune | 50 | 122 | 310.6 | 272.3 | +0.749 | +39.02 | 0.502 | 77.9% |
| Delhi-NCR | 60 | 1,110 | 324.0 | 315.0 | +0.987 | +40.05 | 1.180 | 91.5% |

_Completed in 36.3s._