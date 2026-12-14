# HydroScale-DC

Geospatial ML, geochemical equilibrium (`PHREEQC`), and cooling-tower decision-support platform for water-efficient Indian data centers.

## Repository Layout

- `app/core/`: Shared configuration, geographic bounds, and settings.
- `app/services/ingest/`: CGWB multi-year PDF extraction and schema normalization (`cgwb_extractor.py`).
- `config/`: Versioned thermodynamic and cooling-tower cost/operational assumptions.
- `data/raw_pdfs/`: Raw CGWB annual groundwater quality PDFs (`2019.pdf`–`2024.pdf`).
- `data/raw_extracted/`: Unified extracted CGWB CSV and Parquet datasets.
- `data/interim/` & `data/processed/`: Hydrochemical QA and feature-engineered outputs.
- `docs/`: Project proposal (`.docx`), PRD (`PRD_HydroScale_DC.md`), and research blueprint (`DETAILS.pdf`).
- `eval/`: Reproducible dataset audits, benchmarks, and ablation scripts.
- `reports/`: Generated Markdown audit and benchmark reports.
- `tests/`: Automated unit and anti-leakage tests.

## Running the Ingestion Audit & Tests

```powershell
# Re-audit from extracted CSV (fast) or parse raw 2019-2024 PDFs
python eval/dataset_ingestion_audit.py --from-csv

# Run unit tests
python -m pytest -v
```
