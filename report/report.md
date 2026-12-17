# आकाश गंगा
## Detection of Unusual Variations in Solar Wind Conditions Using Statistical and Machine Learning Techniques
**Author:** Akash · IIT Roorkee · 16 December 2026  ·  Code: heliowatch  ·  Run: config hash 7130b60f1383

## 1. Introduction
The solar wind is a continuous outflow of magnetised plasma. Its properties vary on timescales from minutes to years, and embedded in it are coherent structures — interplanetary coronal mass ejections (ICMEs), high-speed streams (HSS) from coronal holes, stream-interaction regions (SIR/CIR), and shocks. These structures are the primary drivers of space weather. NASA's OMNI dataset now provides ~114,000 hourly measurements covering 2010–2022 — far more than anyone can inspect by eye — so automated anomaly detection is essential. This project detects unusual solar-wind intervals with complementary statistical and machine-learning methods, compares them rigorously, builds a classified catalogue of anomalies, and tests which of them were geoeffective using the Dst index.

Scope: hourly OMNI2 parameters Vsw, Np, Tp, |B|, Bz(GSM), plus Dst; period 2010–01-01 to 2022-12-31.

## 2. Data
We use OMNI2 hourly data from NASA SPDF (King & Papitashvili 2005), 2010–2022: 113,952 hourly rows with no timestamp gaps. The Dst index is the Kyoto index distributed inside OMNI. The ICME reference catalogue is Richardson & Cane's near-Earth list (227 events overlapping our window).

Cleaning is deliberately conservative. OMNI fill values become NaN; physically impossible values are removed (0 rows); gaps of 3 h or less are linearly interpolated (0.13 % of hours); the worst remaining missingness is 0.75 % (Np) — all far below the 10 % threshold. We then derive extra parameters: log Np, log Tp, dynamic pressure Pdyn, expected temperature Tex and the ratio Tp/Tex, and the southward reconnection electric-field proxy VBs = −Bz·V·10⁻³.

## 3. Exploratory analysis
The distributions of Np and Tp are strongly right-skewed, so we work with log transforms. V shows the expected solar-cycle modulation: yearly means range 378–455 km/s, with the minimum in 2020. The autocorrelation of V has a clear peak at the 27-day solar rotation (ρ = 0.42 at lag 648 h). The correlation matrix reproduces known couplings (V–Tp 0.68, Np–Pdyn 0.80, Bz–Dst +0.32).

Key observations (`docs/eda_notes.md`, figures `eda_*.png`): (1) coverage is essentially complete; (2) heavy tails justify log and robust statistics; (3) within-year variance exceeds between-year drift, so rolling baselines are required; (4) the 27-day recurrence is real; (5) Dst correlates with IMF orientation, not ram pressure; (6) all three sanity storms (2012-03, 2015-03-17, 2017-09) show textbook structure with Dst minima of −145, −234 and −148 nT.

![](../outputs/figures/eda_hist.png)
![](../outputs/figures/eda_acf_V.png)
![](../outputs/figures/eda_corr.png)
![](../outputs/figures/eda_stpatricks_2015.png)

## 4. Methods
**4.1 Statistical detector.** Each parameter $x_i$ gets a rolling 27-day robust z-score against its own recent baseline:

$$z_i(t) = \frac{x_i(t) - \operatorname{median}_{W}\!\left(x_i\right)(t)}{1.4826 \cdot \operatorname{MAD}_{W}\!\left(x_i\right)(t)}, \qquad |W| = 648\ \text{h}$$

An hour is flagged if at least $k = 2$ parameters are simultaneously anomalous — i.e. the $k$-th largest $|z_i(t)|$ exceeds $z_{thr} = 2.5$ — or a simultaneous 1-hour jump in ≥2 of {V, logNp, B} exceeds 5 robust-z, or $B_z < -10$ nT. *Why rolling:* the solar cycle drifts the baseline. *Why robust:* anomalies inflate mean/std and would hide themselves. *Why k-of-n:* single-parameter excursions are mostly noise.

**4.2 Machine learning.** We chose unsupervised detection because no complete label set exists: published catalogues are partial and biased, and a supervised model would inherit that bias. The features are the five level parameters (V, logNp, logTp, B, Bz). An ablation on the training period showed that variability features reduced ROC/PR-AUC for every model, so we dropped them. Four models encode four different notions of "unusual": Isolation Forest (global isolation, 300 trees), LOF (local density, k = 200 — a smaller k suffers the masking effect, where ~k similar anomalous hours look normal to each other), MCD (robust Mahalanobis distance over the correlation structure), and a tanh autoencoder (nonlinear reconstruction). All models are fit on the **train period only** (2010–2016); LOF and the autoencoder use ≤30k subsamples for speed. Each threshold is the train-period quantile at contamination $c = 0.03$:

$$\tau = Q_{\,1-c}\!\left(s_{\mathrm{train}}\right) = Q_{0.97}\!\left(s_{\mathrm{train}}\right)$$

**4.3 Intervals & ensemble.** Flagged hours are merged into intervals (gap ≤ 3 h, minimum 3 h) by one shared rule. The ensemble flags an hour when at least 2 of the 5 detectors vote for it, and scores it by mean percentile rank:

$$\sum_{d=1}^{5} v_d(t) \ge 2, \qquad \bar{s}(t) = \frac{1}{5}\sum_{d=1}^{5} \operatorname{pct}_d(t)$$

— a consensus robust to any single detector's failure mode.

**4.4 Classification.** A transparent additive-evidence rule tagger assigns ICME / ICME (shock-driven) / HSS / SIR-CIR / Shock / Unclassified from physically motivated conditions (cold Tp/Texp, enhanced |B|, smooth Bz rotation, density compression leading speed rise, 27-day recurrence), with every satisfied condition printed as evidence.

**4.5 Geoeffectiveness.** An interval is geoeffective if the deepest Dst reading inside the interval plus a 12 h ring-current lag stays at or below the moderate-storm level:

$$\min_{t \,\in\, [\,t_{\mathrm{start}},\; t_{\mathrm{end}} + 12\,\mathrm{h}\,]} \mathrm{Dst}(t) \;\le\; -50\ \mathrm{nT} \qquad (\text{intense: } \le -100\ \mathrm{nT})$$

## 5. Results
### 5.1 Detector comparison
All metrics are **lower bounds** — the ICME catalogue is incomplete and precision figures are proxies. Train = 2010–2016 (tuning), test = 2017–2022 (frozen).

| detector | alarms/yr (test) | % hours flagged | ICME recall [95% CI] | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| stats | 44.7 | 4.2 | 0.684 [0.561, 0.807] | 0.739 | 0.152 |
| iforest | 15.5 | 1.6 | 0.474 [0.351, 0.596] | 0.809 | 0.196 |
| lof | 12.5 | 1.7 | 0.526 [0.386, 0.649] | 0.886 | 0.226 |
| mcd | 12.5 | 1.6 | 0.526 [0.404, 0.649] | 0.892 | 0.372 |
| ae (autoencoder) | 18.2 | 2.0 | 0.439 [0.316, 0.579] | 0.840 | 0.192 |
| **ensemble** | 20.8 | 2.4 | **0.579** [0.456, 0.719] | **0.868** | 0.258 |

![](../outputs/figures/metrics_test.png)
![](../outputs/figures/jaccard.png)
![](../outputs/figures/per_year_recall.png)

Threshold sweeps (stats z, window, k; ML contamination, LOF k, IF trees) are in `outputs/tuning/`; chosen values and reasons are in `docs/decisions.md` (D23, D24). Disagreement case studies: `disagree_stats_only_*.png` (physics-rule detections ML misses) and `disagree_ml_only_*.png` (multivariate anomalies the rule tagger misses). Note: `mcd` has the highest hourly ranking quality (ROC-AUC 0.892), followed by `lof` (0.886); the ensemble's value is consensus robustness, not peak ranking.

### 5.2 Matched alarm budgets
Raw recall is not comparable across detectors because they alarm at different rates (`stats` 44.7 int/yr vs ML 12.5–18.2). We therefore swept ~60 train-score quantiles per detector, froze each threshold at the train budget nearest B ∈ {12, 20, 45} intervals/yr, and applied it to the frozen test period (`outputs/budget/matched_budget.csv`, `outputs/figures/budget_curves.png`). All recall/precision figures remain lower bounds.

| detector | 12 alarms/yr: recall [CI] | 20 alarms/yr: recall [CI] | 45 alarms/yr: recall [CI] |
|---|---|---|---|
| stats | 0.333 [0.21, 0.46] | 0.491 [0.37, 0.61] | 0.684 [0.56, 0.81] |
| iforest | 0.298 [0.18, 0.42] | 0.368 [0.25, 0.49] | 0.649 [0.53, 0.77] |
| lof | 0.263 [0.16, 0.39] | 0.474 [0.35, 0.61] | 0.772 [0.65, 0.88] |
| mcd | 0.333 [0.21, 0.46] | 0.456 [0.33, 0.60] | **0.842 [0.74, 0.93]** |
| ae (autoencoder) | 0.281 [0.18, 0.40] | 0.386 [0.26, 0.53] | 0.596 [0.47, 0.72] |
| ensemble | 0.298 [0.18, 0.42] | 0.439 [0.32, 0.56] | 0.754 [0.63, 0.86] |

![](../outputs/figures/budget_curves.png)

**Winner criterion:** highest test ICME recall at each frozen train budget, with the precision proxy as tiebreaker. ***No single detector wins everywhere.***

At 12 alarms/yr, `stats` and `mcd` tie on recall (0.333), with `mcd` slightly ahead on precision. At 20 alarms/yr, `stats` leads (0.491). Its 27-day rolling baseline adapts to the quieter 2017–2022 solar minimum, while the ML thresholds — frozen on the more active 2010–2016 years — fire roughly half as often on test data. At 45 alarms/yr, **`mcd` wins clearly** (recall 0.842, precision proxy 0.626). The ensemble is never the top single-budget detector, but it remains the balanced choice for the catalogue. All detectors reach 4/4 intense-storm recall at every budget except `lof` at 12/yr (3/4). Separately, the rule-augmented `stats` operating point (jump + Bz rules) reaches 0.684 recall at 44.7 alarms/yr.

### 5.3 Catalogue
**346 anomalous intervals** over 13 years — about 27 per year: SIR/CIR 136, ICME (shock-driven) 117, ICME 47, HSS 37, Unclassified 6, Shock 3. Every row carries start, end, duration, parameter maxima, minimum Bz and Dst, type, confidence, evidence, which detectors fired, and `top_features` — the parameters with the largest deviation inside the interval (e.g. `B(+9.5), V(+6.4)`). In other words, each entry explains *why* it was flagged.

We manually reviewed the top-15 intervals by ensemble score. The tagger agreed on 11/15; all disagreements were hot shock-driven ICMEs mislabeled HSS — a known heuristic limitation. Agreement with Richardson–Cane: 45% of catalogue intervals overlap a listed ICME, the catalogue covers 61% of RC events, and among RC-overlapping intervals 64% are tagged ICME. Type counts are partially threshold-sensitive: ±20% perturbations of the classifier thresholds move up to ~±60 intervals across the SIR/CIR ↔ shock-driven-ICME boundary, while pure ICME and HSS counts are comparatively robust.

Table 5.1 shows the five highest-scoring intervals — what a catalogue row actually contains. `n_detectors` is how many of the five detectors voted for the interval; `geoeffective` means the interval produced Dst ≤ −50 nT within its window plus a 12 h ring-current lag.

| id | start (UTC) | end (UTC) | dur (h) | max V (km/s) | min Bz (nT) | min Dst (nT) | type | detectors |
|---|---|---|---|---|---|---|---|---|
| HW-2015062218 | 2015-06-22 18:00 | 2015-06-23 20:00 | 27 | 742 | −26.2 | −198 | HSS | 5/5 |
| HW-2012061620 | 2012-06-16 20:00 | 2012-06-17 12:00 | 17 | 517 | −16.5 | −80 | ICME (shock-driven) | 5/5 |
| HW-2017090721 | 2017-09-07 21:00 | 2017-09-08 17:00 | 21 | 817 | −24.2 | −148 | ICME (shock-driven) | 5/5 |
| HW-2011092613 | 2011-09-26 13:00 | 2011-09-27 02:00 | 14 | 688 | −24.1 | −118 | ICME (shock-driven) | 5/5 |
| HW-2011021802 | 2011-02-18 02:00 | 2011-02-19 10:00 | 33 | 678 | −5.0 | −32 | HSS | 5/5 |

![](../outputs/figures/geoeff_scatter.png)
![](../outputs/review/HW-2015031705_ICME_shock-driven.png)

### 5.4 Geoeffectiveness
45% of catalogue intervals are geoeffective (156/346 produce a storm). By type: shock-driven ICME 60 %, HSS 46 %, ICME 43 %, SIR/CIR 35 %. A Mann–Whitney U test confirms ICMEs are significantly more geoeffective than SIR/CIR regions (p = 3.6e-6); the ICME–HSS difference is not significant. For what drives the storms, Spearman correlations against minimum Dst give: VBs ρ = −0.74, min Bz ρ = +0.71, hours of southward Bz ρ = −0.70, |B| ρ = −0.41, V ρ = −0.37, Pdyn ρ = −0.24. IMF orientation matters far more than ram pressure. Finally, all 29 gap-merged (≤ 6 h) Dst ≤ −100 nT storm episodes in the period overlap a catalogue interval — the deepest being −234 nT on 2015-03-17.

Figure 5.2 shows three case studies — speed, density, field magnitude, southward field and Dst around each storm, with ensemble-flagged hours shaded and the −50 nT storm level marked. In each case the flagged interval brackets the storm main phase: a sharp speed rise, sustained southward Bz, then the Dst collapse a few hours later.

![](../outputs/figures/case_stpatricks_2015.png)
![](../outputs/figures/case_storm_2012_03.png)
![](../outputs/figures/case_storm_2017_09.png)

### 5.5 Are these results better than chance?
Dst storms cluster in active years, so a naive random baseline is biased. We therefore compared the catalogue against **B = 1,000 random interval sets** built from the exact observed duration multiset — once uniformly at random (Uniform null) and once preserving the observed count per calendar year (Year-stratified null, our primary test). Results are in `outputs/null/null_summary.csv` and `outputs/figures/null_baselines.png`. Significance is the one-sided empirical p-value

$$p \;=\; \frac{1 + \#\{\,b : s_b \ge s_{\mathrm{obs}}\,\}}{1 + B}, \qquad B = 1000$$

| metric | catalogue | year-matched null [95% band] | p (year) | uniform null [95% band] | p (uniform) |
|---|---|---|---|---|---|
| Geoeffective (≤ −50 nT) | 0.451 | 0.096 [0.069, 0.127] | 0.001 | 0.076 [0.052, 0.101] | 0.001 |
| Intense (≤ −100 nT) | 0.084 | 0.010 [0.000, 0.023] | 0.001 | 0.007 [0.000, 0.017] | 0.001 |
| 27-day recurrence | 0.760 | 0.738 [0.685, 0.786] | 0.199 | 0.700 [0.647, 0.757] | 0.023 |
| RC ICME overlap (proxy) | 0.454 | 0.130 [0.098, 0.165] | 0.001 | 0.109 [0.078, 0.142] | 0.001 |

![](../outputs/figures/null_baselines.png)

*The catalogue's geoeffective, intense-storm and ICME-overlap rates are 3.5×–8.2× above the year-stratified null — all at p = 0.001, the resolution limit at B = 1,000. The detector is genuinely selective.* The 27-day recurrence flag is different: it is **not** significant under the year-stratified null (p = 0.199). Its ~76% rate is largely explained by solar-cycle clustering, not by any periodicity the detector found.

We also ran a 200-set tagger null to check whether the type labels mean anything. The ICME rules are strongly informative: ICME + shock-driven intervals make up 47.4% of the catalogue vs 5.8% under the null (p = 0.005). The SIR/CIR (39.3% vs 42.7%, p = 0.896) and HSS (10.7% vs 27.9%, p = 1.000) labels are **weakly informative** — random windows in active years attract those labels at equal or higher rates. We report this honestly rather than claim all six types are equally trustworthy.

## 6. Application
Two interactive tools expose the results, and both read only the pipeline outputs — nothing is recomputed or hard-coded.

The **Streamlit explorer** (`make app`) has seven tabs: an interactive Explorer showing all five solar-wind parameters with per-detector flag strips and an optional Richardson–Cane ICME overlay; a sortable Catalogue of all 346 intervals; Detector comparison metrics; a Geoeffectiveness scatter; per-interval Event detail with the case plot and the tagger's evidence; the Alarm budgets study; and the Chance test null results. It loads in seconds on a laptop and runs fully offline after `heliowatch run`.

The **static site** (`make site` → `site/index.html`, ~10 MB, no server needed) presents the same results for anyone who just wants to look: an interactive timeline with preset storm windows, the matched-budget curves, the detector-agreement heatmap, the null-baseline table, the full filterable catalogue, a case gallery, and a plain-language methods section. It is deployed at https://calmsky2811.github.io/Akash-Ganga/site/.

## 7. Limitations
Hourly resolution blurs shock ramps and sub-hourly structure · OMNI is propagated to the bow shock (timing uncertainty ~hours) · the ICME catalogue is incomplete, so recall and precision-proxy are lower bounds, not true scores · the rule tagger is heuristic (hot ICMEs can be mislabeled HSS) · thresholds were tuned on one 7-year period · Dst after ~2020 may be provisional · the 27-day recurrence flag has a high chance-coincidence rate at ~27 intervals/yr.

## 8. Conclusions, deliverables & future work

**Verdict.** At matched alarm budgets no single detector dominates: `stats` leads at low budgets (12–20 alarms/yr), `mcd` wins decisively at B = 45/yr (test recall 0.842 [0.74, 0.93]), and `lof`/`mcd` post the highest hourly ranking quality (ROC-AUC 0.886/0.892 vs ensemble 0.868). For catalogue building we therefore use the ensemble (vote ≥ 2 of 5) — the balanced consensus detector. It recalls ~58% of listed ICMEs at ~21 alarms/yr, a lower bound on true performance, and its geoeffective, intense-storm and ICME-overlap rates are 3.5×–8.2× above a year-stratified chance null (all p = 0.001). Geoeffectiveness is governed by southward IMF (VBs, Bz); shock-driven ICMEs are the most reliably dangerous class.

### 8.1 Deliverables map

| # | Required deliverable | Where it lives |
|---|---|---|
| 1 | Python source code | `src/heliowatch/` (package), `scripts/` (analysis), `app/` (UI), `tests/` |
| 2 | Processed dataset | `data/processed/omni_clean.parquet` and `omni_clean.csv.gz` (113,952 hourly rows) |
| 3 | Statistical + ML results | `outputs/metrics_{train,test,all}.csv`, `outputs/tuning/`, `outputs/figures/` |
| 4 | Catalogue of anomalous intervals | `outputs/catalogue.csv` — 346 classified intervals with evidence and scores |
| 5 | Comparative analysis | §5.1–5.2, `outputs/budget/matched_budget.csv`, `outputs/budget/curves_*.csv` |
| 6 | Scientific interpretation | §5.3–5.5, `outputs/review/` case plots, `docs/results.md` |
| 7 | Final report | this document (`report/report.md` → `report/report.pdf`) |
| 8 | Visualization tool (extra credit) | Streamlit explorer (`make app`) and self-contained `site/index.html`, live at https://calmsky2811.github.io/Akash-Ganga/site/ |

Repository: https://github.com/calmsky2811/Akash-Ganga

Future work: change-point shock timing (CUSUM/PELT), peaks-over-threshold EVT thresholds, a convolutional or sequence autoencoder, cross-cycle train/test splits, and a published SIR list for independent SIR validation.

## References
King, J. H. & Papitashvili, N. E. (2005), J. Geophys. Res., OMNI 2 dataset · Richardson, I. G. & Cane, H. V. (2010), J. Geophys. Res., near-Earth ICMEs since 1996 · Burton, R. K., McPherron, R. L. & Russell, C. T. (1975), J. Geophys. Res., Dst formulation · WDC for Geomagnetism, Kyoto (Dst) · Liu et al. (2018), solar-wind categorization (context only).
