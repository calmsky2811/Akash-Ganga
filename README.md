# आकाश गंगा

by Akash. Detects unusual intervals in hourly solar-wind data (NASA OMNI2, 2010–2022) using a statistical detector and four unsupervised ML detectors, builds a classified catalogue of anomalies, and scores each interval for geoeffectiveness against the Dst index. The code package and CLI are named `heliowatch`.

Live demo: https://calmsky2811.github.io/Akash-Ganga/site/ · Report: [report.pdf](report/report.pdf) · Submission: [submission.pdf](report/submission.pdf)

## Results at a glance

- 346 anomalous intervals catalogued from 113,000 hours of OMNI2 data (2010–2022), classified as ICME, shock-driven ICME, high-speed stream, SIR/CIR, shock, or unclassified.
- Five detectors compared at matched alarm budgets (12/20/45 alarms per year): no single detector wins everywhere; the 2-of-5 ensemble is the most consistent.
- 45% of catalogued intervals produce a geomagnetic storm (Dst ≤ −50 nT); 8.4% are intense (Dst ≤ −100 nT).
- Null-baseline tests (1,000 resampled interval sets, year-matched and uniform) confirm the catalogue beats chance on geoeffectiveness, storm rate, and ICME overlap (p < 0.001).
- Southward IMF (min Bz, ρ = +0.71) and flow–field coupling (V·Bs, ρ = −0.74) are the dominant geoeffectiveness drivers.

## Install and test

```bash
pip install -e . pytest
pytest -q                  # 11 tests
```

## Run

```bash
heliowatch demo            # synthetic data, full pipeline, ~1 min -> outputs_demo/
heliowatch download        # real OMNI2 2010-2022 + ICME list (needs internet)
heliowatch run             # real pipeline -> outputs/ (~1 min)
```

`heliowatch download` fetches `omni2_YYYY.dat` from NASA SPDF and the Richardson & Cane ICME table. If the ICME fetch fails the run still completes with NaN ICME metrics.

## Apps and reports

```bash
make app                   # Streamlit explorer on outputs/
make app-demo              # Streamlit explorer on demo outputs
make report                # report/report.md -> report/report.pdf (top-50 appendix)
make site                  # outputs/ -> site/index.html (self-contained)
```

## Configuration

All thresholds live in `config.yaml` (single source of truth). `config.demo.yaml` layers smaller/faster overrides for `heliowatch demo`. `heliowatch run --config extra.yaml` accepts additional layers. `outputs/run_meta.json` records the config hash, git commit, runtime and package versions.

## Layout

| Path | Contents |
|---|---|
| `src/heliowatch/` | package: `data/` (OMNI, events, synthetic), `detectors/` (stats, ml, ensemble), pipeline stages |
| `scripts/` | `tune.py`, `eda.py`, `validate.py`, `budget_compare.py`, `null_baselines.py`, `build_report.py`, `build_site.py` |
| `app/streamlit_app.py` | explorer UI |
| `tests/` | pytest suite + OMNI fixture |
| `docs/` | data sources, decisions, results, EDA notes, open questions |
| `report/` | `report.md` source, `report.pdf` |
| `site/` | generated static results site |

## Outputs (`outputs/`)

`flags.parquet` (all scores and flags) · `catalogue.csv` (the deliverable) · `metrics_{train,test,all}.csv` · `jaccard.csv` · `geoeff_*.csv` · `figures/` · `budget/` · `null/` · `qc_report.csv` · `run_meta.json`. Processed data: `data/processed/omni_clean.parquet` and `.csv.gz`.
