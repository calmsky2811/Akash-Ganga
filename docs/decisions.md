# Decisions (ADR log) — every one is a justification the brief asks for

| # | Decision | Why | Alternative rejected |
|---|---|---|---|
| D1 | OMNI2 **hourly**, 2010-2022 | ~113k rows, laptop-friendly, spans solar cycle 24 + rising 25, Dst included (from WDC Kyoto) | 5-min data: 12x bigger, marginal gain for a 100 h project |
| D2 | Drop only **impossible** values; keep extremes | The extremes ARE the events | IQR/z trimming (would delete storms) |
| D3 | Interpolate gaps ≤ 3 h only | Short gaps are instrument noise; long gaps would invent structure | Interpolating everything |
| D4 | log10 for Np, Tp | Lognormal-like, heavy right tail | Raw scale z-scores |
| D5 | **Rolling** 27-day median/MAD baseline | Solar cycle drift + 27-day rotation make a global threshold flag whole active years | Global z-score (kept as a baseline to show it fails) |
| D6 | Median/MAD, not mean/std | Anomalies inflate mean/std and hide themselves | Classical z |
| D7 | k-th largest \|z\| > thr (k=2) | Equivalent to "≥2 parameters anomalous", gives a continuous score for ROC/PR | Hard AND/OR of flags |
| D8 | Jump rule on 1-h differences | Shocks are step changes that level-based z can miss at hourly resolution | — |
| D9 | **Unsupervised** ML | No complete labels; catalogues are partial/biased; anomalies rare and heterogeneous | Supervised on ICME list (learns catalogue bias) |
| D10 | 4 models: IF (global isolation), LOF (local density), MCD (correlation structure), AE (nonlinear manifold) | Four different notions of "unusual" → disagreement is informative | One model |
| D11 | Threshold = TRAIN quantile (contamination 3 %) | Same alarm budget for all ML models, no test leakage | Per-model arbitrary cutoffs |
| D12 | **LOF k=500**, not 50 | Measured on synthetic data: k=50 gave ROC-AUC 0.43 (masking: ~35 similar ICME hours look like a normal cluster); k=300 → 0.81; k=1000 → 0.98. LOF fit points also score themselves as neighbours → use `negative_outlier_factor_` for fit rows | Default k |
| D13 | One shared hour→interval rule (gap ≤3 h, ≥3 h long) | Apples-to-apples comparison | Per-method merging |
| D14 | Validation = ICME recall (+bootstrap CI), precision *proxy*, ROC/PR vs ICME-hour pseudo-labels, Jaccard, temporal split, sweeps | No ground truth exists; use several imperfect views and state they are lower bounds | Single accuracy number |
| D15 | Rule-based tagger with additive evidence score + printed evidence | Auditable, defensible in a viva; no labels to train on | Black-box classifier |
| D16 | Geoeffective ⇔ min Dst in [start, end+12 h] ≤ −50 nT; also report intense ≤ −100 | Common moderate-storm cutoff; lag because ring current responds late | — |
| D17 | Ensemble = vote ≥2 of 5 + mean percentile rank | Robust consensus; catalogue = ensemble intervals with `detected_by` provenance | Union (too noisy) |
| D18 | OMNI `COLS`/`FILL` verified word-by-word against `omni2.text` | Bz col 17 (0-based 16) is **Bz GSM** as required; Dst word 41 idx 40; fills match (V 9999, Np 999.9, Tp 9999999, B/Bz 999.9, Pdyn 99.99, Dst 99999) | Trusting repo constants — all confirmed correct |
| D19 | Downloaded via `r.jina.ai` reader proxy | spdf.gsfc.nasa.gov, omniweb and cdaweb resolve to link-local 169.254.x.x sinkhole answers from this network (even via 8.8.8.8/DoH), so direct fetch impossible; proxy returned byte-exact rows | Hand-copying data (fabrication risk) — proxy output verified: 55 cols/row, full year row counts incl. leap years, year column matches filename |
| D20 | Expected row count is **113,952**, not 113,880 | 2010-2022 inclusive = 4748 days (2012/2016/2020 leap) × 24 h; brief's 113,880 omits the 3 leap days | Brief constant — wrong |
| D21 | `heliowatch download` left unchanged | From a normal network it works; raw files are now present so it is a no-op here | Hard-coding the proxy into code (fragile, nonstandard) |
| D25 | `Tex` uses the **piecewise** Lopez & Freeman (1986)/Lopez (1987) relation verified against published sources: (0.031V−5.1)² for V<500 km/s, 0.51V−142 for V≥500 (in 10³ K) | The repo's single-branch formula overestimated Tex for fast wind, biasing Tp/Tex low → fast ICMEs looked "colder" than they are | Single quadratic branch (original code) |
| D24 | ML features = **level only** (V, logNp, logTp, B, Bz); variability (_std, _d1) features dropped | **Dataset:** `omni_clean.parquet` train split (`2010–2016`). **Metric:** hourly ROC-AUC and PR-AUC vs Richardson–Cane ICME pseudo-labels. **Selection rule:** drop variability features if level-only beats level+variability on train ROC-AUC and PR-AUC across all 4 ML models (`outputs/tuning/ablation_features.csv`, `scripts/validate.py`). Level-only won on all four (e.g. MCD 0.868 vs 0.794 ROC-AUC, 0.443 vs 0.205 PR-AUC). **Train-only proof:** masking test years (`2017–2022`) to `NaN` gave `0` diff in train intervals/recall and `<= 2.4e-5` AUC diff. | Keeping engineered variability features — they looked reasonable a priori but measurably hurt |
| D23 | Tuned on **train 2010-2016 only** (`scripts/tune.py` → `outputs/tuning/*.csv`): `stats.z_thr` 3.5→**2.5** (k=2, 27 d window kept — recall 0.47→0.64 vs ICME catalogue, still 49 intervals/yr, precision proxy 0.79); `lof.n_neighbors` 500→**200** (best train ROC-AUC 0.818); `ml.contamination` kept **0.03** (0.05 gave +0.1 recall but ~50 intervals/yr per model — too noisy for the ensemble vote); IF n_estimators kept **300** (100/600 within noise) | Numbers in `outputs/tuning/`; test years never used for selection | Higher recall at cost of precision — justified because catalogue recall is the headline metric and precision is only a proxy (incomplete catalogue) |
| D22 | ICME catalogue = Richardson & Cane `icmetable2.htm` parsed live → `data/external/icme_rc.csv` (644 events, 227 in 2010-2022) | Only near-Earth ICME list with start/end/shock times; `shock_time` = "Disturbance" column; `mc` = leading digit of MC? flag (2=cloud,1=partial,0=none) | Hand-copying rows — parser verified against 3 rows read by eye + known storms (2015-03-17 04:45 UT shock, Dst −234 in source) |

## Known limitations (put in report)
Hourly resolution blurs shocks · OMNI is time-shifted to the bow shock (timing ±~minutes-hour) · ICME catalogue incomplete (precision = lower bound) · tagger thresholds are heuristic · thresholds tuned on one period · Dst after ~2020 may be provisional.
