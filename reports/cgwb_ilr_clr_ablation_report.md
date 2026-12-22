# CGWB 2019–2024 Compositional Log-Ratio (`ILR` / `CLR`) & Ablation Report

- **Output (`|CBE| <= 10%` clean):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_clean_10pct_ilr_clr.parquet` (`69,334` rows)
- **Output (`|CBE| <= 5%` clean):** `D:\Mini Project\hydroscale-dc\data\processed\cgwb_2019_2024_clean_5pct_ilr_clr.parquet` (`65,273` rows)
- **Compositional Ions ($D=8$):** `ca, mg, na, k, hco3, cl, so4, no3` (`meq/L` basis)
- **Max `|sum(CLR)|` numerical error:** `8.88e-15`
- **Max `| ||ILR||_2 - ||CLR||_2 |` isometry error:** `1.78e-15`

## 1. Zero / Non-Positive Replacement (`0.5 × DL`) Before Log-Ratio Transform

| Ion | Zero / Non-Positive Rows Guarded | % of Clean Pool (`69,334`) |
|---|---:|---:|
| `ca` | 5 | 0.01% |
| `mg` | 136 | 0.20% |
| `na` | 66 | 0.10% |
| `k` | 1,405 | 2.03% |
| `hco3` | 45 | 0.06% |
| `cl` | 33 | 0.05% |
| `so4` | 3,705 | 5.34% |
| `no3` | 6,435 | 9.28% |

## 2. Ablation: With vs. Without Compositional Log-Ratio Transforms (`K-Means k=5` & `5-Fold Ridge pH`)

| Feature Representation | Dims | Eff. Rank | Cond. Number | Silhouette (`k=5`) ↑ | Davies–Bouldin ↓ | Bootstrap ARI ↑ | Ridge pH RMSE ↓ | Ridge pH $R^2$ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Ions (mg/L, Z-scored) | 8 | 8 | 979.46 | 0.2918 | 1.4095 | 0.9689 | 0.4473 | 0.1354 |
| Closed Proportions (meq/L) | 8 | 7 | ∞ (singular) | 0.2152 | 1.3020 | 0.9722 | 0.4230 | 0.2268 |
| Log1p Ions (mg/L, Z-scored) | 8 | 8 | 56.46 | 0.1803 | 1.5720 | 0.9632 | 0.4451 | 0.1442 |
| CLR (meq/L, D=8) | 8 | 7 | ∞ (singular) | 0.1983 | 1.4512 | 0.9792 | 0.4453 | 0.1432 |
| ILR (meq/L, D-1=7) | 7 | 7 | 27.29 | 0.1982 | 1.4513 | 0.9781 | 0.4453 | 0.1432 |
| ILR Standardized (meq/L, D-1=7) | 7 | 7 | 10.60 | 0.1666 | 1.6410 | 0.9496 | 0.4453 | 0.1432 |
| ILR (mg/L, D-1=7) | 7 | 7 | 27.29 | 0.1982 | 1.4513 | 0.9781 | 0.4453 | 0.1432 |

## 3. Summary Statistics of `ILR` Coordinates (`meq/L`, `n = 69,334`)

| Coordinate | Mean | Std | Median | P05 | P95 |
|---|---:|---:|---:|---:|---:|
| `ilr_1` | +0.087 | 0.634 | +0.091 | -0.948 | +1.117 |
| `ilr_2` | -0.087 | 0.811 | -0.058 | -1.501 | +1.165 |
| `ilr_3` | +2.601 | 1.144 | +2.628 | +0.612 | +4.410 |
| `ilr_4` | -1.177 | 0.563 | -1.253 | -1.921 | -0.186 |
| `ilr_5` | -0.300 | 0.747 | -0.334 | -1.488 | +0.985 |
| `ilr_6` | +0.937 | 1.192 | +0.718 | -0.583 | +3.727 |
| `ilr_7` | +1.915 | 1.532 | +1.579 | -0.073 | +4.950 |

_Completed in 24.3s._