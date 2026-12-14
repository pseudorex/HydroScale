# PRD: HydroScale-DC — Groundwater Cooling-Tower Scaling Risk & Spatial ML Platform for Water-Efficient Data Centers

| Field | Value |
|---|---|
| Project Title | **HydroScale-DC** |
| Document Status | Implementation-Ready Draft v2.0 (Aligned with 18-Step Research Blueprint) |
| Date | 2026-12-14 |
| Backend | Python 3.12 + **FastAPI** |
| Primary Dataset | CGWB Ground Water Quality Reports (`2019–2024`, pre- & post-monsoon; ~26,000 samples) |
| Key Scientific Stack | `pdfplumber`, `phreeqpython` (PHREEQC), GeoPandas, Rasterio, XGBoost, LightGBM, PyKrige, MAPIE, SHAP, SALib |
| Type | Academic research project with a production-ready FastAPI architecture |

---

## 1. Overview

**HydroScale-DC** is a geospatial machine learning, geochemical equilibrium, and cooling-engineering decision-support platform that evaluates mineral-scaling and corrosion risks of Indian groundwater for evaporative cooling towers across prospective and existing data center corridors.

Aligned with an end-to-end 18-step scientific methodology, the platform integrates three connected layers behind a **FastAPI** backend:

1. **Layer 1 — Hydrochemical Ingestion, QA, Equilibrium Modeling & Regime Clustering (Steps 1–8):**
   - Collects CGWB groundwater quality records (`2019–2024`, pre- and post-monsoon, ~26,000 samples) from PDF tables (`pdfplumber`) and CSV/Excel sheets.
   - Audits internal chemistry via ionic charge-balance error ($\text{CBE}$ at both $\pm 5\%$ and $\pm 10\%$ cut-offs), **Isolation Forest** anomaly detection, half-detection-limit (`0.5 × DL`) BDL handling, and **MICE** imputation.
   - Estimates missing silica ($\text{SiO}_2$) using a **Random Forest** regressor trained on measured-silica + geology records, matches repeat wells within **100 m** across years to quantify temporal variability, and applies **`ILR` / `CLR`** compositional log-ratio transformations.
   - Computes analytical indices (`LSI`, `RSI`, `PSI`, `Larson–Skold`, and **`CCPP`**) at $30\text{--}50^\circ\text{C}$, runs full **`PHREEQC` (`phreeqpython`)** evaporation simulations with $\text{CO}_2$ degassing (tracking calcite, gypsum, and silica saturation), and clusters chemical families (`K-Means`, `HDBSCAN`, `GMM`) validated with **Piper & Gibbs** diagrams without geographic coordinates.
2. **Layer 2 — Leak-Free Spatial Prediction, Uncertainty & Explainability (Steps 9–12):**
   - Predicts groundwater chemistry and scaling risk at **unsampled locations** using strictly external environmental covariates (`GSI` geology, `CGWB` aquifers, `SRTM` elevation, `IMD` rainfall/temperature, soil, `ESA WorldCover` land use, coastal distance, and distance to rivers).
   - Benchmarks `Random Forest`, `XGBoost`, `LightGBM`, **`Gaussian Process`**, and **`RF + Residual Kriging`** against `IDW` and `Ordinary Kriging` under **Spatial Block Cross-Validation** and leave-one-region-out splits.
   - Delivers calibrated 90% prediction intervals (**Quantile Regression Forest** + **`MAPIE`** conformal prediction) and global/local explanations (**`SHAP`** + **`ALE`** plots).
3. **Layer 3 — Worst-Case Monte Carlo Simulation, Water/Energy Trade-Offs & FastAPI App (Steps 13–18):**
   - Propagates Step-4 year-to-year water variation into a **Monte Carlo** simulation to report **90th-percentile worst-case safe Cycles of Concentration ($\text{CoC}$)** alongside median values.
   - Models annual make-up water and blowdown from **hourly wet-bulb temperatures (`IMD` / `NASA POWER`)** and data center IT heat loads.
   - Compares `untreated`, `acid` (`PHREEQC` acid feed), `softening`, `NF/RO`, `hybrid`, and `air cooling` via a **multi-objective Pareto front** (water, blowdown, chemicals, energy, cost), runs **Sobol sensitivity analysis (`SALib`)**, validates on a real site case study, and publishes reproducible code/data (`GitHub` + `Zenodo`) alongside an interactive FastAPI dashboard.

> **Priority Fast-Track (If Time Is Short):** Following the research blueprint guidance, if timeline constraints require scoping down to an accelerated core, prioritize **Step 7** (`PHREEQC` evaporation vs. simple indices), **Step 10** (leak-free Spatial ML vs. Kriging/IDW under Spatial Block CV), **Step 11** (`MAPIE` / Quantile uncertainty maps), and **Step 13** (Monte Carlo 90th-percentile bad-year $\text{CoC}$).

> **Core Scientific Boundary:** HydroScale-DC maps source-water chemistry and models *potential* mineral scaling and safe $\text{CoC}$ under explicit scenario assumptions. It is a pre-siting and engineering decision-support tool and does not claim to predict real-world in-plant fouling or guaranteed water savings without site laboratory assays and operational cooling telemetry.

---

## 2. Problem Statement

- **Rapid Data Center Growth in Water-Stressed Cities:** Cloud and AI expansion across Mumbai, Chennai, Hyderabad, Bengaluru, Pune, and Delhi-NCR is increasing evaporative cooling demand in groundwater-stressed basins.
- **Mineral Scaling & Worst-Year Variability:** High $\text{TDS}$, hardness, alkalinity, and silica cause $\text{CaCO}_3$, gypsum, and silica scaling inside condensers—forcing heavy blowdown (hurting $\text{WUE}$) and risking outages. Designing for *average* groundwater quality fails during dry/post-monsoon mineral spikes.
- **Limitations of Simple Indices & Existing Tools:**
  - Static `LSI`/`RSI` formulas ignore $\text{CO}_2$ degassing, gypsum/silica limits, and chemical interactions that `PHREEQC` captures during evaporation.
  - CGWB annual reports (`2019–2024`) are scattered across PDFs/CSVs without charge-balance QA, silica imputation, or repeat-well temporal linking.
  - Conventional groundwater ML studies often suffer spatial target leakage (random splits or chemical predictors), ignore compositional `ILR/CLR` geometry, and lack calibrated uncertainty bounds or cooling-tower Pareto trade-offs.

---

## 3. Goals and Non-Goals

### 3.1 Goals
- **G1.** Ingest, parse (`pdfplumber` + CSV/Excel), and audit CGWB 2019–2024 pre/post-monsoon records (`±5%` & `±10%` CBE, Isolation Forest, BDL `0.5 × DL`, MICE, RF $\text{SiO}_2$ estimation, 100 m repeat-well matching).
- **G2.** Transform ion compositions (`ILR`/`CLR`), compute `LSI`, `RSI`, `PSI`, `Larson–Skold`, and `CCPP` ($30\text{--}50^\circ\text{C}$), and run full **`PHREEQC`** evaporation simulations with $\text{CO}_2$ degassing across all cleaned samples to quantify where simple indices misclassify safe $\text{CoC}$.
- **G3.** Discover chemistry-only groundwater families (`K-Means`, `HDBSCAN`, `GMM`) validated with `Silhouette`, `Davies–Bouldin`, `DBCV`, `BIC`, `ARI`, and **Piper/Gibbs** diagrams.
- **G4.** Train leak-free Spatial ML models (`RF`, `XGBoost`, `LightGBM`, `Gaussian Process`, `RF + Residual Kriging`) vs. `IDW`/`Ordinary Kriging` using Spatial Block CV & LORO, reporting both regression and risk-class metrics (`Accuracy`, `F1`, `Cohen's κ`).
- **G5.** Quantify prediction uncertainty (**Quantile Regression Forest**, **`MAPIE`** targeting 90% coverage) and interpret physical drivers (**`SHAP`**, **`ALE`**).
- **G6.** Run **Monte Carlo** worst-year (`90th-percentile`) safe $\text{CoC}$, **hourly wet-bulb** water balance (`IMD`/`NASA POWER`), **Pareto treatment trade-offs** (`untreated`, `acid`, `softening`, `NF/RO`, `hybrid`, `air cooling`), and **Sobol sensitivity (`SALib`)**.
- **G7.** Serve all capabilities via **FastAPI**, validate on a real data-center case study, and release reproducible artifacts on **GitHub + Zenodo**.

### 3.2 Non-Goals (v1)
- Predicting live biological fouling or real-time condenser scaling thickness without plant telemetry.
- Actuating live cooling-tower valves or dosing pumps (scoped as post-v1 hardware/patent extension).
- Guaranteeing exact CAPEX/OPEX vendor quotes without site-specific water sampling.

---

## 4. Target Users and Use Cases

| Persona | Need | Example Use Case |
|---|---|---|
| **Data Center Siting / MEP Engineer** | Screen candidate corridors for bad-year scaling risk and cooling architecture fit | Query coordinates; inspect predicted `LSI`/`CCPP`, 90% `MAPIE` interval, 90th-percentile safe $\text{CoC}$, and Pareto trade-offs |
| **Sustainability / WUE Lead** | Quantify annual make-up/blowdown across Indian hubs using realistic hourly wet-bulb weather | Compare Chennai vs. Bengaluru annual water consumption and hybrid/air-cooling trade-offs |
| **Water-Treatment Specialist** | Compare `PHREEQC` evaporation chemistry across untreated, acid-dosed, softened, and `NF/RO` water | Inspect calcite/gypsum/silica saturation trajectories with $\text{CO}_2$ degassing |
| **Geospatial / AI Researcher** | Reproduce full pipeline from audited CGWB dataset with zero leakage | Download cleaned dataset, `PHREEQC` scripts, Spatial Block CV folds, and benchmark metrics |

---

## 5. Landscape Review and Novelty Positioning

### 5.1 Existing Tools & Gaps
- **CGWB / INDIA-WRIS (`cgwb.gov.in`):** Publishes multi-year groundwater quality PDFs/tables (2019–2024) without automated QA, silica imputation, repeat-well matching, `PHREEQC` cooling simulations, or spatial ML.
- **Conventional Groundwater ML Studies:** Typically predict drinking (`WQI`) or irrigation (`SAR`) metrics without `ILR/CLR` compositional transforms, Spatial Block CV, conformal uncertainty (`MAPIE`), or cooling-tower physics.
- **Enterprise Water-Stress Tools (WRI Aqueduct) & Vendor Spreadsheets:** Measure macro water scarcity or single-sample plant dosing manually—missing nationwide spatial chemistry screening, Monte Carlo bad-year $\text{CoC}$, and hourly wet-bulb Pareto optimization.

### 5.2 Core Novelty Pillars
1. **Simple-Index vs. `PHREEQC` $\text{CO}_2$-Degassing Audit at National Scale:** Quantifies exact misclassification rates when relying on static `LSI`/`RSI`/`PSI` vs. full geochemical evaporation modeling across calcite, gypsum, and silica saturation.
2. **Compositional, Leak-Free Spatial ML with Hybrid Kriging & Conformal Intervals:** Combines `ILR/CLR` ion preparation, strict external environmental covariates, `RF + Residual Kriging` / `Gaussian Process` / boosting benchmarks under Spatial Block CV, `MAPIE` conformal uncertainty, and `SHAP`/`ALE` explainability.
3. **Worst-Year (`90th-Percentile`) Monte Carlo + Hourly Wet-Bulb Cooling Pareto Optimization:** Bridges temporal repeat-well variance and hourly wet-bulb weather (`IMD`/`NASA POWER`) into multi-objective `water–chemicals–energy–cost` Pareto fronts and `SALib` Sobol sensitivity rankings.

---

## 6. Glossary

| Term | Meaning |
|---|---|
| **CGWB** | Central Ground Water Board (`https://cgwb.gov.in/en/ground-water-quality`) |
| **CBE (%)** | Ionic Charge-Balance Error in $\text{meq/L}$ ($\pm 5\%$ strict & $\pm 10\%$ standard cut-offs) |
| **BDL / MICE** | Below Detection Limit (`0.5 × DL`) / Multiple Imputation by Chained Equations |
| **ILR / CLR** | Isometric / Centered Log-Ratio transformations for compositional ion data |
| **LSI / RSI / PSI / CCPP** | Langelier, Ryznar, Puckorius, and Calcium Carbonate Precipitation Potential indices |
| **PHREEQC** | USGS aqueous geochemical simulator (`phreeqpython`) modeling evaporation & $\text{CO}_2$ degassing |
| **Piper / Gibbs Diagrams** | Standard hydrochemical plots classifying water facies and rock/evaporation/precipitation dominance |
| **DBCV / ARI** | Density-Based Clustering Validation (`HDBSCAN`) / Adjusted Rand Index (stability) |
| **MAPIE / ALE** | Model Agnostic Prediction Interval Estimator (conformal) / Accumulated Local Effects |
| **SALib (Sobol)** | Variance-based global sensitivity analysis ranking input factor dominance |

---

## 7. Functional Requirements (Mapped to Steps 1–18)

Priority: **P0** = Core / Fast-Track MVP, **P1** = Full 18-Step Research Target, **P2** = Extension.

### 7.1 Data Collection, Cleaning, Silica & Repeat-Well Linking (Steps 1–5)
| ID | Step | Requirement | Priority |
|---|---|---|---|
| FR-1.1 | Step 1 | Ingest CGWB `2019–2024` pre- & post-monsoon reports from `cgwb.gov.in` via `pdfplumber` (PDF tables) and CSV/Excel loaders; log counts per state, year, and season | P0 |
| FR-1.2 | Step 2 | Compute $\text{CBE}(\%)$ and support configurable cut-offs (`±5%` and `±10%`), logging exact sample attrition; compare downstream results across both cut-offs | P0 |
| FR-1.3 | Step 2 | Run **Isolation Forest** anomaly detection on ion vectors; set `BDL` values to `0.5 × DL`; apply **MICE** imputation for missing secondary ions | P0 |
| FR-1.4 | Step 3 | Train **Random Forest** regressor on measured $\text{SiO}_2$ + geology to impute missing silica; fit strictly inside training folds (or evaluate separately) to prevent spatial CV leakage, validate on held-out $\text{SiO}_2$ (`RMSE`, $R^2$), and flag `is_silica_estimated = true` | P0 |
| FR-1.5 | Step 4 | Match repeat wells across years/seasons by `station_id` or nearest-neighbour distance ($\le 100\text{ m}$); compute year-to-year and seasonal city/district variance | P1 |
| FR-1.6 | Step 5 | Apply **`ILR` / `CLR`** log-ratio transforms strictly **after** `BDL = 0.5 × DL` replacement (preventing $\ln(0)$) on `Ca, Mg, Na, K, HCO3, Cl, SO4, NO3`, with ablation comparison with vs. without transforms | P0 |

### 7.2 Scaling Scores, `PHREEQC` Tower Simulation & Regime Clustering (Steps 6–8)
| ID | Step | Requirement | Priority |
|---|---|---|---|
| FR-2.1 | Step 6 | Compute `LSI`, `RSI`, `PSI`, `Larson–Skold`, and **`CCPP`** at scenario condenser temperatures $T \in \{30, 35, 40, 45, 50\}^\circ\text{C}$; classify low/medium/high risk | P0 |
| FR-2.2 | Step 7 | Run step-by-step **`PHREEQC` (`phreeqpython`)** evaporation with $\text{CO}_2$ degassing across all cleaned samples, checking **calcite, gypsum, and silica** saturation to find safe $\text{CoC}$ | P0 |
| FR-2.3 | Step 7 | Compute correlation and **wrong-class rate** comparing simple indices (`LSI/RSI/PSI`) against `PHREEQC`-derived safe $\text{CoC}$ | P0 |
| FR-2.4 | Step 8 | Run chemistry-only clustering (explicitly excluding coordinates) using **`K-Means`**, **`HDBSCAN`**, and **`GMM`** on transformed ions | P0 |
| FR-2.5 | Step 8 | Evaluate clusters with `Silhouette`, `Davies–Bouldin`, `DBCV`, `BIC`, and `ARI` stability; generate **Piper & Gibbs diagrams** to name each water family | P0 |

### 7.3 Spatial Covariates, Spatial ML, Uncertainty & XAI (Steps 9–12)
| ID | Step | Requirement | Priority |
|---|---|---|---|
| FR-3.1 | Step 9 | Join external covariates via `GeoPandas`/`Rasterio`: `GSI` geology, `CGWB` aquifer, `SRTM` elevation, `IMD` rainfall & temperature, soil, `ESA WorldCover` land use, distance to coast, and **distance to rivers**; run completeness & collinearity checks | P0 |
| FR-3.2 | Step 10 | Enforce strict anti-leakage gate blocking in-situ chemical columns and target-derived spatial lags from primary spatial model inputs | P0 |
| FR-3.3 | Step 10 | Train `Random Forest`, `XGBoost`, `LightGBM`, **`Gaussian Process`**, and **`RF + Residual Kriging`**, benchmarked against `IDW` and `Ordinary Kriging` | P0 |
| FR-3.4 | Step 10 | Evaluate via **Spatial Block CV** & LORO using `RMSE`, `MAE`, $R^2$ (continuous) and **Accuracy, F1, Cohen's $\kappa$** (risk classes) | P0 |
| FR-3.5 | Step 11 | Generate 90% prediction intervals using **Quantile Regression Forest** and **conformal prediction (`MAPIE`)**; verify spatial coverage (`PICP` $\approx 90\%$) and interval width | P0 |
| FR-3.6 | Step 12 | Compute **`SHAP`** values and **`ALE` plots** to rank feature importance and verify geochemical plausibility (e.g., geology, coastal distance) | P1 |

### 7.4 Bad-Year Monte Carlo, Hourly Weather, Pareto Optimization & FastAPI App (Steps 13–18)
| ID | Step | Requirement | Priority |
|---|---|---|---|
| FR-4.1 | Step 13 | Run **Monte Carlo** simulation sampling Step-4 year-to-year water variation to output **median and 90th-percentile worst-case safe $\text{CoC}$** per city | P0 |
| FR-4.2 | Step 14 | Compute hourly tower evaporation from **hourly wet-bulb temperature (`IMD` / `NASA POWER`)** and configurable data center IT heat load; output annual make-up & blowdown per city | P1 |
| FR-4.3 | Step 15 | Model treatment & cooling options—`untreated`, `acid` (`PHREEQC` acid feed), `softening`, `NF/RO`, `hybrid`, and `air cooling`—and compute a **Pareto front** over water, blowdown, chemicals, energy, and cost | P1 |
| FR-4.4 | Step 16 | Perform **Sobol sensitivity analysis (`SALib`)** ranking impact of condenser temperature, $\text{CoC}$, inhibitor assumptions, and water variation | P1 |
| FR-4.5 | Step 17 | Support a **real data-center case study** mode importing/comparing predicted vs. actual plant $\text{CoC}$ or vendor water-treatment reports | P1 |
| FR-4.6 | Step 18 | Provide FastAPI endpoints + interactive map dashboard + one-click **reproducible export bundle** (cleaned CSV, `PHREEQC` `.pqi` files, fixed-seed configs for GitHub/Zenodo) | P0 |

---

## 8. Non-Functional Requirements

| Category | Requirement |
|---|---|
| **Reproducibility** | Fixed random seeds (`numpy`, `sklearn`, `xgboost`, `MAPIE`), pinned `PHREEQC` thermodynamic database (`phreeqc.dat`/`pitzer.dat`), dataset version hashes, and reproducible GitHub/Zenodo archive |
| **Leakage Prevention** | Automated `pytest` guard verifying zero chemical or target-lag columns enter Spatial ML matrices; enforce `BDL` before `ILR/CLR`, and fit `MICE`, `RF-SiO2`, `ILR/CLR`, and `MAPIE` calibration strictly inside Spatial Block CV training folds |
| **Performance** | Online single-point prediction + $\text{CoC}$ query `< 500 ms`; batch `PHREEQC` & spatial training executed asynchronously via Redis/ARQ worker pools |
| **Storage & Hardware** | Entire dataset, covariates, `PHREEQC` outputs, and model artifacts `< 5 GB`; runs on multi-core CPU (`16 GB RAM`) without requiring GPU |
| **Observability** | Structured logs (`structlog`), SSE job progress, Prometheus metrics, `/healthz` & `/readyz` probes |
| **Accessibility** | Interactive web dashboard adheres to WCAG 2.2 AA with tabular alternatives for all maps/Piper/Pareto charts |

---

## 9. System Architecture (FastAPI)

```
                         ┌──────────────────────────────────────────────────────┐
  Web Dashboard / CLI ──▶│                 FastAPI Application                  │
  (Map, Pareto, Export)  │  ingest · qa · phreeqc · cluster · predict · sim     │
                         └───────┬────────────────────┬──────────────────┬──────┘
                                 │ enqueue            │                  │
                                 ▼             PostgreSQL 16         Object Store
                         ┌──────────────┐       (+ PostGIS)          (MinIO / S3)
                         │ Redis Queue  │    stations, repeat_wells, PDFs, rasters,
                         └───────┬──────┘    phreeqc_runs, models    .pqi, GeoTIFFs
       ┌─────────────────────────┼───────────────────────┬──────────────────────┐
       ▼                         ▼                       ▼                      ▼
┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐   ┌──────────────────┐
│ Ingest & QA     │    │ Geochemistry &   │    │ Spatial ML &     │   │ Cooling, Monte   │
│ Worker          │    │ Cluster Worker   │    │ Uncertainty      │   │ Carlo & Pareto   │
│ - pdfplumber    │    │ - ILR/CLR        │    │ - GIS covariates │   │ - Hourly wet-bulb│
│ - CBE (±5/±10%) │    │ - LSI/RSI/CCPP   │    │ - Block CV/LORO  │   │ - Monte Carlo P90│
│ - IsoForest/MICE│    │ - PHREEQC (CO2)  │    │ - GP / RF+Krig   │   │ - PHREEQC acid   │
│ - RF-SiO2 &100m │    │ - KMeans/HDBSCAN │    │ - MAPIE & SHAP/  │   │ - Pareto & SALib │
│   well match    │    │   GMM/Piper/Gibbs│    │   ALE            │   │   Sobol analysis │
└─────────────────┘    └──────────────────┘    └──────────────────┘   └──────────────────┘
```

---

## 10. Core Scientific Formulations & Schemas

### 10.1 Hydrochemical QA, Compositional Transform & Indices
1. **Ionic Charge Balance ($\text{CBE}$):**
   $$\text{CBE}(\%) = 100 \times \frac{\sum \text{Cations}_{\text{meq/L}} - \sum \text{Anions}_{\text{meq/L}}}{\sum \text{Cations}_{\text{meq/L}} + \sum \text{Anions}_{\text{meq/L}}}$$
   Evaluated at both $|\text{CBE}| \le 5\%$ and $|\text{CBE}| \le 10\%$; `BDL` values set to $0.5 \times \text{DL}$.
2. **Compositional Transform:** $\text{CLR}(x)_i = \ln\!\left(\frac{x_i}{g(x)}\right)$ and orthonormal $\text{ILR}$ basis over `{Ca, Mg, Na, K, HCO3, Cl, SO4, NO3}`.
3. **Analytical Indices ($T \in \{30, 35, 40, 45, 50\}^\circ\text{C}$):** `LSI`, `RSI`, `PSI`, `Larson–Skold`, and `CCPP`.

### 10.2 `PHREEQC` Database Policy, Stopping Thresholds, Mass Balance & Engineering Assumptions
- **Thermodynamic Database Policy:** Use `wateq4f.dat` (or `phreeqc.dat`) for standard ionic-strength samples ($I \le 0.5\text{ mol/kg}$), and evaluate `pitzer.dat` for high-salinity/coastal brines ($I > 0.5\text{ mol/kg}$) where Debye–Hückel activity models diverge.
- **Evaporation & Safe $\text{CoC}$ Stopping Rules:** `phreeqpython` steps water removal with open-system $\text{CO}_2$ degassing (`EQUILIBRIUM_PHASES` for $\text{CO}_2\text{(g)}$ partial pressure), tracking $\text{SI}_{\text{calcite}}$, $\text{SI}_{\text{gypsum}}$, and $\text{SI}_{\text{amorphous silica}}$:
  - *Untreated baseline:* safe $\text{CoC}$ capped before $\text{SI}_{\text{calcite}} > 0.0$, $\text{SI}_{\text{gypsum}} > 0.0$, or $\text{SiO}_2 > 150\text{ mg/L}$ ($\text{SI}_{\text{silica}} > 0.0$).
  - *Inhibitor / Acid-Feed scenario:* configurable elevated threshold (e.g., $\text{SI}_{\text{calcite}} \le +1.5\text{ to }+2.0$ with phosphonate inhibitor, while retaining hard gypsum and silica ceilings).
- **Cooling Mass Balance & Versioned Defaults (`config/cooling_assumptions.yaml`):**
  - $M = E + B + D$, $\text{CoC} = M/B$ (neglecting drift $D \implies B = E/(\text{CoC}-1)$), where hourly evaporation $E(t)$ is driven by **hourly wet-bulb temperature (`IMD`/`NASA POWER`)** and IT heat load $Q_{\text{IT}}$.
  - Reproducible default parameters stored in `cooling_assumptions.yaml`: reference IT load (`10 MW` / `20 MW`), cooling-tower range ($\Delta T = 5.0^\circ\text{C}$), approach to wet-bulb ($4.0^\circ\text{C}$), drift loss ($0.002\%$ of circulation flow), RO recovery ($75\%$), acid/anti-scalant dosing rates, and unit water, chemical, and electricity cost tables (`INR`).
- **Bad-Year Monte Carlo:** Samples seasonal/annual ion deltas from Step-4 repeat wells ($N \ge 1{,}000$ draws) to compute $\text{CoC}_{50}$ (median) and $\text{CoC}_{90}$ (90th-percentile worst-year design point).

### 10.3 Prediction & Simulation API Response (Example)
```json
{
  "query": {"lat": 12.8452, "lon": 80.2265, "condenser_temp_c": 40.0, "it_load_mw": 20.0},
  "model_version": "rf-residual-kriging-v2.0",
  "predictions": {
    "lsi": {"point": 1.14, "mapie_pi_90": [0.89, 1.39], "risk_class": "high"},
    "ccpp_mg_l": {"point": 48.2, "mapie_pi_90": [36.0, 61.5]},
    "safe_coc_phreeqc": {"median": 2.3, "p90_bad_year": 1.8}
  },
  "water_family": {"cluster_id": 3, "piper_facies": "Ca-Mg-HCO3-Cl Mixed Hard"},
  "xai": {
    "shap_top": [{"feature": "gsi_lithology_coastal_alluvium", "val": 0.36}, {"feature": "dist_to_coast_km", "val": 0.22}],
    "ale_note": "Predicted LSI rises sharply within 15 km of coast and in low-rainfall alluvial zones."
  },
  "pareto_options": [
    {"option": "untreated", "coc": 1.8, "makeup_m3_yr": 412000, "blowdown_m3_yr": 183000, "capex_opex_tier": "low"},
    {"option": "acid_feed", "coc": 4.2, "makeup_m3_yr": 298000, "blowdown_m3_yr": 69000, "capex_opex_tier": "medium"},
    {"option": "nf_ro_blend", "coc": 6.5, "makeup_m3_yr": 269000, "blowdown_m3_yr": 40000, "capex_opex_tier": "high"},
    {"option": "air_cooling", "coc": null, "makeup_m3_yr": 0, "energy_penalty_pct": 11.5, "capex_opex_tier": "high"}
  ]
}
```

---

## 11. API Design (FastAPI `/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| POST | `/ingest/cgwb` | Upload/parse CGWB 2019–2024 PDFs (`pdfplumber`) and CSV/Excel sheets (`202`) |
| POST | `/qa/run` | Run CBE (`±5%`/`±10%`), Isolation Forest, BDL, MICE, `RF-SiO2`, and 100 m repeat-well matching (`202`) |
| GET | `/qa/{version}/report` | Attrition report, silica RF `RMSE`/`R²`, repeat-well variance per city/district |
| POST | `/chemistry/run` | Compute `ILR/CLR`, analytical scores ($30\text{--}50^\circ\text{C}$), and `PHREEQC` evaporation (`202`) |
| GET | `/chemistry/index-vs-phreeqc` | Correlation & wrong-class rate comparing simple `LSI/RSI` against `PHREEQC` |
| POST | `/clusters/run` | Run `K-Means`, `HDBSCAN`, `GMM` + `DBCV/BIC/ARI` + Piper/Gibbs generation (`202`) |
| POST | `/models/train` | Train `RF`, `XGBoost`, `LightGBM`, `GP`, `RF+Residual Kriging` vs. `IDW`/`Kriging` (`202`) |
| GET | `/models/{version}/benchmarks` | Spatial Block CV & LORO `RMSE/MAE/R²`, `Accuracy/F1/κ`, `MAPIE` coverage, `SHAP`/`ALE` |
| GET | `/stations` | Query QA-verified CGWB wells by bounding box, state, cluster, or $|\text{CBE}|$ tier (`5%`/`10%`) |
| POST | `/predict` | Point prediction (`LSI/CCPP/safe CoC`), `MAPIE` 90% PI, water family, `SHAP`/`ALE` summary |
| GET | `/hubs` | Pre-computed risk, cluster share, and `CoC` summaries across Indian DC hubs (Mumbai, Chennai, Hyderabad, Bengaluru, Pune, NCR) |
| POST | `/simulate/monte-carlo` | Compute median & 90th-percentile bad-year safe $\text{CoC}$ for a location |
| POST | `/simulate/pareto` | Hourly wet-bulb water balance + `PHREEQC` acid feed + 6-option Pareto trade-offs |
| POST | `/sensitivity/sobol` | Run `SALib` Sobol sensitivity ranking on tower & water parameters (`202`) |
| POST | `/case-study/validate` | Compare predictions against real plant $\text{CoC}$ or vendor treatment report |
| GET | `/export/reproducibility-bundle` | Download cleaned dataset, `PHREEQC` files, seeds, and benchmark tables |
| GET | `/jobs/{id}` & `/jobs/{id}/events` | Async job status and SSE stream |
| GET | `/healthz` & `/readyz` | Service and PostGIS readiness probes |

### 11.1 Inference Validation & Out-of-Bounds / Missing-Covariate Policy
- **India Spatial Bounds Gate:** `POST /predict` validates coordinates against India's land polygon (`lat ∈ [6.0, 38.0]`, `lon ∈ [68.0, 98.0]`); ocean or out-of-country points return `422 Unprocessable Entity`.
- **Missing Raster / Polygon Fallback:** If a local covariate (`DEM`, `WorldCover`, or `GSI` polygon) is missing/nodata at the queried point, apply documented spatial nearest-neighbor fill, mark `missing_covariates[]`, and downgrade `spatial_confidence.confidence_tier`.
- **Extrapolation Guard:** Queries outside the Spatial Block CV training convex hull or $> 50\text{ km}$ from the nearest QA-verified CGWB well are flagged `low_confidence_extrapolation` with mandatory lab-testing warning.

---

## 12. Data Model (PostgreSQL 16 + PostGIS)

| Table | Key Fields |
|---|---|
| `cgwb_raw_records` | `id`, `source_file`, `source_type (pdf/csv/xlsx)`, `year`, `season (pre/post)`, `raw_payload (JSONB)` |
| `groundwater_wells` | `id`, `well_id`, `matched_cluster_well_id (100m)`, `state`, `district`, `geom (Point, 4326)` |
| `cleaned_samples` | `id`, `well_id`, `sample_date`, `season`, `ions_raw (JSONB)`, `ions_imputed (JSONB)`, `is_silica_estimated`, `ilr_coords (JSONB)`, `cbe_pct`, `cbe_tier (5pct/10pct)`, `is_outlier_iforest` |
| `scaling_and_phreeqc` | `id`, `sample_id`, `temp_c`, `lsi`, `rsi`, `psi`, `larson_skold`, `ccpp`, `phreeqc_safe_coc`, `limiting_mineral (calcite/gypsum/silica)` |
| `water_clusters` | `id`, `run_id`, `algorithm (kmeans/hdbscan/gmm)`, `cluster_id`, `piper_name`, `silhouette`, `dbcv`, `bic`, `ari` |
| `location_covariates` | `well_id`, `gsi_geology`, `cgwb_aquifer`, `srtm_elev_m`, `imd_rain_mm`, `imd_temp_c`, `soil_type`, `worldcover_id`, `dist_coast_km`, `dist_river_km`, `spatial_block_id` |
| `spatial_model_runs` | `id`, `model_name`, `used_ilr`, `cv_metrics (JSONB)`, `mapie_coverage`, `artifact_uri`, `seed` |
| `weather_wetbulb_hourly` | `id`, `city`, `ts`, `wet_bulb_c`, `dry_bulb_c`, `source (imd/nasa_power)` |
| `pareto_simulations` | `id`, `query_geom`, `assumptions_version`, `it_load_mw`, `mc_coc_p50`, `mc_coc_p90`, `options_pareto (JSONB)`, `sobol_indices (JSONB)` |
| `dc_hub_assessments` | `id`, `hub_name`, `geom (Polygon, 4326)`, `model_run_id`, `assumptions_version`, `summary_stats (JSONB)` |
| `case_studies` | `id`, `site_name`, `predicted_coc`, `actual_plant_coc`, `vendor_report_notes`, `comparison_metrics (JSONB)` |

---

## 13. Security, Auth & Input Validation

| Risk / Surface | Mitigation |
|---|---|
| **Mutating / heavy compute endpoints** (`/ingest/*`, `/qa/run`, `/models/train`, `/sensitivity/sobol`) | Require admin API key or OAuth2/JWT auth; enforce `Idempotency-Key` header on job-creating POSTs |
| **Untrusted CGWB PDF / CSV uploads** | Cap upload size (e.g., `100 MB` per file) and page limit; parse inside isolated `pdfplumber` worker with memory/timeout limits |
| **Public endpoint abuse** (`/predict`, `/simulate/*`) | Per-IP rate limiting (`slowapi`), batch point cap per request, strict Pydantic v2 bounds (`lat ∈ [6, 38]`, `lon ∈ [68, 98]`, `temp_c ∈ [20, 60]`) |
| **Spatial SQL injection** | Parameterized PostGIS queries only via SQLAlchemy 2.x + GeoAlchemy2 |
| **Overconfident plant claims** | Attach `MAPIE` 90% PI, nearest QA well distance, missing-ion flags, and mandatory pre-siting disclaimer to all predictions |

---

## 14. Tech Stack

| Layer | Choice |
|---|---|
| **Backend & API** | Python 3.12, **FastAPI**, Uvicorn, Pydantic v2 |
| **Database & Queue** | PostgreSQL 16 + **PostGIS**, SQLAlchemy 2.x + GeoAlchemy2 + Alembic, Redis + ARQ, MinIO |
| **PDF & Tabular Cleaning** | `pdfplumber`, Pandas, NumPy, `scikit-learn` (`IsolationForest`, `IterativeImputer`/MICE), `scikit-bio` (ILR/CLR) |
| **Geochemistry** | **`phreeqpython`** / USGS **`PHREEQC`** |
| **Clustering & Diagrams** | `scikit-learn` (K-Means, GMM), `hdbscan`, `matplotlib` / `wqchartpy` (Piper & Gibbs diagrams) |
| **Geospatial & Climate** | GeoPandas, Rasterio, Shapely, `pykrige`, NASA POWER / IMD wet-bulb time series |
| **ML, Uncertainty & XAI** | `xgboost`, `lightgbm`, `scikit-learn` (RF, GP), `quantile-forest`, **`MAPIE`**, **`shap`**, **`PyALE`**, **`SALib`** |
| **Frontend Dashboard** | FastAPI + Jinja2/HTMX + Leaflet/Plotly (or React/Flutter client) |
| **Reproducibility & CI** | Docker Compose, `pytest`, Ruff, mypy, GitHub + Zenodo release bundle |

---

## 15. Suggested Project Structure

```
hydroscale-dc/
├── app/
│   ├── main.py                       # FastAPI factory
│   ├── api/v1/                       # ingest, qa, stations, chemistry, clusters, models, predict, hubs, simulate, sensitivity, health
│   ├── core/                         # config, fixed seeds, auth, logging, anti-leakage schemas
│   ├── db/                           # PostGIS models & migrations
│   ├── services/
│   │   ├── ingest/                   # pdfplumber_cgwb, excel_csv_loader
│   │   ├── qa/                       # cbe_5_10, isolation_forest, bdl_handler, mice, rf_silica, well_matcher_100m
│   │   ├── chemistry/                # ilr_clr, analytical_indices_ccpp, phreeqc_evap_co2
│   │   ├── clustering/               # kmeans, hdbscan, gmm, stability_ari, piper_gibbs
│   │   ├── spatial/                  # gsi_srtm_imd_join, collinearity, block_cv, idw, kriging, gp, rf_res_kriging
│   │   ├── uncertainty_xai/          # qrf, mapie_conformal, shap_explain, ale_plots
│   │   └── cooling/                  # monte_carlo_p90, wetbulb_mass_balance, phreeqc_acid, pareto, salib_sobol
│   ├── workers/                      # ARQ async tasks
│   └── web/                          # Dashboard UI
├── config/
│   └── cooling_assumptions.yaml      # Versioned IT load, delta-T, drift, RO recovery & INR cost constants
├── eval/                             # All 18-step experiment runners & ablation scripts
├── phreeqc_files/                    # Versioned .pqi templates & .dat databases (wateq4f/phreeqc/pitzer)
├── tests/                            # CBE, PHREEQC, fold-leakage, out-of-bounds, API tests
├── docker-compose.yml
└── pyproject.toml
```

---

## 16. Evaluation & Ablation Matrix (Steps 1–18)

1. **QA & Silica Ablation (Steps 2–3):** Compare sample counts and downstream model errors at `±5%` vs. `±10%` CBE; measure held-out `RMSE` & $R^2$ for `RF` silica imputation.
2. **Compositional Transform Ablation (Step 5):** Compare clustering and ML accuracy with vs. without `ILR/CLR`.
3. **Simple Indices vs. `PHREEQC` (Step 7):** Quantify correlation and **wrong-class rate** when predicting safe $\text{CoC}$ using `LSI/RSI/PSI/CCPP` vs. `PHREEQC` with $\text{CO}_2$ degassing.
4. **Clustering Validation (Step 8):** Report `Silhouette`, `Davies–Bouldin`, `DBCV`, `BIC`, and `ARI` across `K-Means`, `HDBSCAN`, and `GMM`, plus Piper/Gibbs names.
5. **Spatial Block CV & LORO (Steps 10–11):** Compare `IDW`, `Ordinary Kriging`, `RF`, `XGBoost`, `LightGBM`, `Gaussian Process`, and `RF + Residual Kriging` (`RMSE`, `MAE`, $R^2$, `Accuracy`, `F1`, `Cohen's κ`), plus `MAPIE` 90% coverage & width.
6. **Temporal Bad-Year, Pareto & Sobol (Steps 13–16):** Compare median vs. 90th-percentile safe $\text{CoC}$, city-wise annual make-up/blowdown from hourly wet-bulb weather, 6-option Pareto trade-offs, and `SALib` Sobol sensitivity rankings.
7. **Real-Site Case Study & Reproducibility (Steps 17–18):** Validate on one real proposed/existing Indian data center site and package code/data/seeds for Zenodo.

---

## 17. 12-Week Implementation Plan (With Fast-Track Option)

| Weeks | Steps Covered | Deliverables |
|---|---|---|
| **1–2** | Steps 1–4 | CGWB 2019–2024 `pdfplumber`/CSV ingest, `±5%/±10%` CBE, IsoForest, BDL/MICE, `RF-SiO2`, 100 m repeat-well matching |
| **3–4** | Steps 5–7 *(Core)* | `ILR/CLR`, `LSI/RSI/PSI/Larson–Skold/CCPP` ($30\text{--}50^\circ\text{C}$), **`PHREEQC`** $\text{CO}_2$-degassing evaporation + wrong-class rate |
| **5** | Step 8 | `K-Means`, `HDBSCAN`, `GMM` stability (`ARI`), Piper & Gibbs regime naming |
| **6–7** | Steps 9–10 *(Core)* | External GIS covariates (`GSI`, `CGWB`, `SRTM`, `IMD`, soil, rivers, coast) + Spatial Block CV across 7 models/baselines |
| **8** | Steps 11–12 *(Core)* | `MAPIE` conformal intervals, `QRF` uncertainty maps, `SHAP` + `ALE` plots |
| **9–10** | Steps 13–16 *(Core 13)* | **Monte Carlo 90th-percentile $\text{CoC}$**, hourly wet-bulb mass balance, `PHREEQC` acid feed, 6-option Pareto front, `SALib` Sobol |
| **11** | FastAPI + Step 17 | Production FastAPI endpoints, interactive dashboard, real data-center site case study |
| **12** | Step 18 + Report | Tests (including anti-leakage checks), GitHub + Zenodo reproducibility release, paper & demo |

> **Fast-Track Execution Rule:** If time becomes tight during execution, lock **Steps 1–2 (basic QA), Step 7 (`PHREEQC` CoC), Step 10 (Spatial ML + Block CV), Step 11 (`MAPIE` 90% intervals), and Step 13 (Monte Carlo 90th-percentile $\text{CoC}$)** first before adding hourly wet-bulb Pareto curves and `SALib` sensitivity.

---

## 18. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| CGWB PDF table layouts vary across 2019–2024 | Parsing errors | Use per-year `pdfplumber` templates + automated schema/unit assertions + sample count check per state |
| High missingness in $\text{SiO}_2$ or repeat wells | Biased $\text{CoC}$ / temporal variance | Validate `RF` silica on held-out measured subset (`RMSE`, $R^2$); tag imputed values; restrict Step 13 Monte Carlo to cities with sufficient repeat wells |
| `PHREEQC` runtime across 26,000 × multiple temps | Slow batch jobs | Parallelize across ARQ workers; cache unique chemical states; run Steps 15 acid-feed on cluster medoids & case-study sites first |
| Transform/imputation leakage across CV folds | Inflated spatial metrics | Fit `MICE`, `RF-SiO2`, `ILR/CLR`, and `MAPIE` calibration strictly inside Spatial Block CV training folds |
| No public plant $\text{CoC}$ report for Step 17 | Harder external validation | Use published environmental clearance / municipal groundwater specs for a known Indian DC corridor + clearly document sensitivity bounds |

---

## 19. Success Criteria

- Complete audited CGWB 2019–2024 dataset with documented $\pm 5\%$ vs. $\pm 10\%$ $\text{CBE}$ comparison, validated `RF` silica imputation, and 100 m repeat-well temporal statistics.
- Quantified disagreement rate between analytical `LSI/RSI/PSI` and `PHREEQC` $\text{CO}_2$-degassing safe $\text{CoC}$ across all cleaned samples.
- Leak-free Spatial ML (`RF`, `XGBoost`, `LightGBM`, `GP`, `RF + Residual Kriging`) outperforming `IDW` and `Ordinary Kriging` on Spatial Block CV with calibrated ~90% `MAPIE` interval coverage.
- Working FastAPI web dashboard demonstrating location lookup, regime cluster, `SHAP`/`ALE` explanation, Monte Carlo bad-year $\text{CoC}$, and 6-option treatment/cooling Pareto trade-offs, packaged reproducibly for GitHub/Zenodo.
