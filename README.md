# HydroScale-DC

Geospatial ML, geochemical equilibrium (`PHREEQC`), and cooling-tower decision-support platform for water-efficient Indian data centers.

## Repository Layout

- `app/core/`: Shared configuration, geographic bounds, and canonical paths (`config.py`).
- `app/services/ingest/`: CGWB multi-year PDF extraction and schema normalization (`cgwb_extractor.py`).
- `app/services/qa/`:
  - `hydrochemical_qa.py`: BDL `0.5 × DL` replacement, physical validity filters, `±5%` / `±10%` ionic charge-balance error (`CBE%`), MICE imputation, and Isolation Forest outlier flagging.
  - `rf_silica.py`: Fold-safe Random Forest $\text{SiO}_2$ estimation (`SilicaRandomForestImputer`) with corrupted-batch masking and spatial/state CV evaluation.
  - `well_matcher_100m.py`: $\le 100\text{ m}$ Haversine `BallTree` + guarded `well_id` repeat-well matching, multi-year temporal variance, paired seasonal shifts, and Data Center hub summaries.
- `app/services/chemistry/`:
  - `ilr_clr.py`: Post-BDL zero-guarded simplex closure (`meq/L` / `mg/L`), Centered Log-Ratio (`CLR`), orthonormal Helmert Isometric Log-Ratio (`ILR`), and fold-safe `CompositionalLogRatioTransformer`.
- `config/`: Versioned thermodynamic and cooling-tower cost/operational assumptions.
- `data/raw_pdfs/`: Raw CGWB annual groundwater quality PDFs (`2019.pdf`–`2024.pdf`).
- `data/raw_extracted/`: Unified extracted CGWB CSV and Parquet datasets (`75,156` raw rows).
- `data/interim/` & `data/processed/`: QA (`±10%` & `±5%` CBE), $\text{SiO}_2$-imputed, 100 m repeat-well matched, and `ILR`/`CLR`-transformed datasets.
- `docs/`: Project proposal (`.docx`), PRD (`PRD_HydroScale_DC.md`), and research blueprint (`DETAILS.pdf`).
- `eval/`: Reproducible pipeline runners, audits, and ablation scripts.
- `reports/`: Generated Markdown audit and benchmark reports.
- `tests/`: Automated unit and anti-leakage tests (`pytest`).

## Running the Pipelines

Run the implemented data and geochemistry pipeline stages in order:

```powershell
# 1. Ingestion & schema audit (from extracted CSV for speed, or omit --from-csv to re-parse PDFs)
python eval/dataset_ingestion_audit.py --from-csv

# 2. Hydrochemical QA (BDL, physical bounds, +/-5% & +/-10% CBE, MICE, Isolation Forest)
python eval/run_hydrochemical_qa.py

# 3. Random Forest SiO2 imputation & cross-validation benchmarks
python eval/run_silica_imputation.py

# 4. 100 m repeat-well matching, seasonal deltas & DC hub temporal variance
python eval/run_repeat_well_matching.py

# 5. ILR / CLR compositional log-ratio transforms & ablation benchmark
python eval/run_ilr_clr_transforms.py
```

## Generated Reports

- [CGWB Ingestion & Schema Audit](reports/cgwb_ingestion_audit.md)
- [Hydrochemical QA Report](reports/cgwb_hydrochemical_qa_report.md)
- [Random Forest Silica Imputation Report](reports/cgwb_silica_imputation_report.md)
- [100 m Repeat-Well Matching & Temporal Variance Report](reports/cgwb_repeat_well_report.md)
- [ILR / CLR Compositional Ablation Report](reports/cgwb_ilr_clr_ablation_report.md)

## Running Tests

```powershell
python -m pytest -v
```

Covers ingestion normalization (`test_ingest_normalization.py`), hydrochemical QA (`test_hydrochemical_qa.py`), `RF-SiO2` anti-leakage & CV (`test_rf_silica.py`), 100 m well matching (`test_well_matcher.py`), and `ILR`/`CLR` mathematical invariants (`test_ilr_clr.py`).
