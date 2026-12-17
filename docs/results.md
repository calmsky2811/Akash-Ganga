# Results — heliowatch on real OMNI2 (2010–2022)

**All metrics are LOWER BOUNDS.** The Richardson–Cane ICME catalogue is incomplete (it lists only clearly identified near-Earth ICMEs), so "recall" misses real anomalies the catalogue doesn't know about, and "precision" figures are *proxies* (fraction of intervals near a catalogue ICME / Dst storm / jump), not true precision.

Train = 2010–2016 (thresholds tuned here only), test = 2017–2022 (frozen config, reported once). Sources: `outputs/metrics_{train,test,all}.csv`, `outputs/tuning/*.csv`.

## Detector comparison

### Train 2010–2016 (n_icme = 170)

| detector | intervals | int/yr | flagged | ICME recall [95% CI] | prec_any (proxy) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| stats | 340 | 48.6 | 5.1% | 0.635 [0.559, 0.706] | 0.785 | 0.738 | 0.234 |
| iforest | 183 | 26.1 | 3.0% | 0.565 [0.494, 0.635] | 0.902 | 0.792 | 0.272 |
| lof | 163 | 23.3 | 3.0% | 0.459 [0.382, 0.535] | 0.693 | 0.854 | 0.331 |
| mcd | 165 | 23.6 | 3.0% | 0.582 [0.512, 0.659] | 0.885 | 0.868 | 0.443 |
| ae | 205 | 29.3 | 3.0% | 0.535 [0.465, 0.612] | 0.727 | 0.820 | 0.285 |
| **ensemble** | 221 | 31.6 | 4.0% | **0.618** [0.541, 0.688] | 0.814 | 0.846 | 0.342 |

### Test 2017–2022 (n_icme = 57, frozen)

| detector | intervals | int/yr | flagged | ICME recall [95% CI] | prec_any (proxy) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| stats | 268 | 44.7 | 4.2% | 0.684 [0.561, 0.807] | 0.638 | 0.739 | 0.152 |
| iforest | 93 | 15.5 | 1.6% | 0.474 [0.351, 0.596] | 0.742 | 0.809 | 0.196 |
| lof | 75 | 12.5 | 1.7% | 0.526 [0.386, 0.649] | 0.653 | 0.886 | 0.226 |
| mcd | 75 | 12.5 | 1.6% | 0.526 [0.404, 0.649] | 0.733 | 0.892 | 0.372 |
| ae | 109 | 18.2 | 2.0% | 0.439 [0.316, 0.579] | 0.578 | 0.840 | 0.192 |
| **ensemble** | 125 | 20.8 | 2.4% | **0.579** [0.456, 0.719] | 0.704 | 0.868 | 0.258 |

(CI = percentile bootstrap over catalogue events, 1000 resamples.)

## Best model — justified

**The ensemble is the catalogue detector.** It does not have the single best score on any one metric, but it is the only method whose train→test behaviour is stable *and* interpretable: test ICME recall 0.579 sits between the best single model (stats 0.684, noisy) and the worst (ae 0.439), while its hourly ranking is strong (ROC-AUC 0.868, PR-AUC 0.258 on test; MCD is highest overall at ROC-AUC 0.892, PR-AUC 0.372). The vote≥2-of-5 rule means an interval must be independently suspicious to two different "notions of unusual" (level outlier, local density, correlation structure, nonlinear manifold, physics-motivated robust z) — this suppresses the false-alarm modes that dominate each single detector (stats: 44.7 int/yr with prec_any 0.64; iforest: only 15.5 int/yr). For a catalogue whose precision can only be bounded, consensus is the defensible choice. MCD is the strongest *single* model (test ROC 0.892, PR 0.372) and is retained as an ensemble member and reported separately.

## Matched-alarm-budget comparison (test 2017–2022, thresholds frozen on train)

Because `stats` raises 44.7 intervals/yr while ML models raise 12.5–18.2 intervals/yr at their default cutoffs, raw recall is not apples-to-apples. We sweep 60 train-score quantiles per detector (using `score_stats` alone without the jump/Bz rules), freeze the threshold nearest each target train budget $B \in \{12, 20, 45\}$ intervals/yr, and evaluate on test (`outputs/budget/matched_budget.csv`, `outputs/figures/budget_curves.png`).

| detector | B=12 test int/yr | B=12 recall [95% CI] | B=12 prec_any | B=20 test int/yr | B=20 recall [95% CI] | B=20 prec_any | B=45 test int/yr | B=45 recall [95% CI] | B=45 prec_any |
|---|---|---|---|---|---|---|---|---|---|
| stats (score only) | 11.5 | **0.333** [0.211, 0.456] | 0.725 | 21.2 | **0.491** [0.368, 0.614] | 0.606 | 43.0 | 0.684 [0.561, 0.807] | 0.504 |
| iforest | 5.7 | 0.298 [0.175, 0.421] | 0.765 | 10.7 | 0.368 [0.246, 0.491] | 0.703 | 33.7 | 0.649 [0.526, 0.772] | 0.604 |
| lof | 5.2 | 0.263 [0.158, 0.386] | 0.677 | 11.0 | 0.474 [0.350, 0.614] | 0.636 | 27.0 | 0.772 [0.649, 0.877] | 0.537 |
| mcd | 5.7 | **0.333** [0.211, 0.456] | 0.735 | 11.8 | 0.456 [0.333, 0.596] | 0.718 | 31.2 | **0.842** [0.737, 0.930] | 0.626 |
| ae | 5.7 | 0.281 [0.175, 0.404] | 0.735 | 11.2 | 0.386 [0.263, 0.526] | 0.657 | 31.7 | 0.596 [0.474, 0.719] | 0.495 |
| ensemble | 5.0 | 0.298 [0.175, 0.421] | 0.767 | 12.0 | 0.439 [0.316, 0.561] | 0.653 | 33.7 | 0.754 [0.632, 0.860] | 0.619 |

*Rule-augmented `stats` operating point (with jump + Bz rules, reported separately):* 44.7 int/yr, ICME recall 0.684 [0.561, 0.807], `prec_any` 0.638, intense-storm recall 1.000 (4/4). All detectors reach 1.000 (4/4) intense-storm recall at every budget except `lof` at B=12 (0.750, 3/4).

**Which detector wins at which budget (criterion: highest test ICME recall at the frozen train budget, `prec_any` as tiebreaker):**
No single detector dominates every budget. At **B = 12/yr**, `mcd` and `stats` tie on recall (0.333), with `mcd` edging ahead on `prec_any` (0.735 vs 0.725) at half the test alarm rate (5.7 vs 11.5 int/yr). At **B = 20/yr**, `stats` leads on recall (0.491 vs `lof` 0.474 and `mcd` 0.456) because its 27-day rolling baseline adapts to the quieter 2017–2022 solar minimum, whereas ML thresholds frozen on active 2010–2016 years fire half as often on test (~11–12 int/yr). At **B = 45/yr**, **`mcd` wins clearly** (0.842 [0.737, 0.930], `prec_any` 0.626), followed by `lof` (0.772) and `ensemble` (0.754) — all three outperform `stats` (0.684) while issuing 22–37% fewer test alarms. The ensemble is never the single highest-recall detector at a fixed budget, but remains the balanced consensus choice for building the main catalogue.

## Ablation — feature sets (train-fit, both periods reported)

`outputs/tuning/ablation_features.csv`: level-only features beat level+variability for **all four** ML models on both ROC-AUC and (mostly) PR-AUC — e.g. MCD train ROC 0.868 vs 0.783. Variability features (rolling std, |Δ|) were therefore dropped (`ml.build_features`, decision D24).

## Stability & disagreement

- `outputs/figures/per_year_recall.png` + `outputs/tuning/per_year_stability.csv`: per-year ICME recall per detector. Recall is noisy year-to-year (ICME counts per year vary 4–35); no detector collapses in any single year — the lowest ensemble recall is 2020 (0.25, only 4 catalogue events that year) and the highest 2014 (0.80).
- Disagreement case studies: `outputs/figures/disagree_stats_only_*.png` (stats flags hours no ML model supports — mostly shock/jump-driven spikes the robust-z catches but density models don't) and `disagree_ml_only_*.png` (catalogue intervals found by ≥2 ML models with no stats vote — typically slow density/field enhancements without a sharp level excursion).

## Jaccard agreement between detectors

See `outputs/jaccard.csv` / `outputs/figures/jaccard.png`. Stats overlaps ML detectors only moderately (Jaccard 0.13–0.38) — expected, since the robust-z detector fires on single-parameter excursions while ML models need multivariate unusualness.

## Catalogue (M6)

`outputs/catalogue.csv`: **346 intervals** (ensemble vote≥2 of 5), all required fields populated (start, end, duration, maxima of V/Np/Tp/|B|, min Bz, type, confidence, evidence, detected_by — zero missing). Type breakdown: SIR/CIR 136, ICME (shock-driven) 117, ICME 47, HSS 37, Unclassified 6, Shock (isolated) 3.

Review plots for the top-15 by `peak_score_ensemble`: `outputs/review/`. Manual labels (`docs/manual_labels.csv`, labelled from the plotted signatures + RC cross-check): **11/15 agreement (73%)**. All 4 disagreements are the same failure mode — the tagger calls hot, fast, shock-driven streams **HSS** that are in fact **ICMEs** (or ICME-like): hot ICMEs exist and the HSS rule (V≥500, hot, low density) fires before the ICME rule's cold-plasma evidence accumulates. This is a known heuristic-tagge limitation, reported rather than tuned away (thresholds were fixed before review).

**Agreement with Richardson–Cane** (±12 h pad): 157/346 catalogue intervals (45%) overlap a listed ICME; of the 164 ICME-tagged intervals, 101 (62%) overlap RC — the other 63 are either RC-incomplete events or tagger false positives (unresolvable without a complete catalogue). Conversely the catalogue covers 138/227 (61%) of RC events 2010–2022. Tagging accuracy *among RC-overlapping intervals*: 101/157 (64%) are tagged ICME*.

**27-day recurrence**: `recurs_27d` is set for 66–80% of intervals across types (HSS 0.76, SIR/CIR 0.80, ICME (shock-driven) 0.76, ICME 0.66). As shown by the year-stratified null below, this is **not** distinguishable from chance alignments in active years (`p = 0.199`).

## Null baselines (B = 1,000 random interval sets)

To test whether the catalogue's geoeffectiveness, 27-day recurrence, and ICME overlap exceed chance, we generate $B = 1{,}000$ non-overlapping random interval sets with the exact observed duration multiset (`N = 346`), using both a **Uniform null (Null U)** and a **Year-stratified null (Null Y, primary)** that preserves the observed interval count per calendar year (`outputs/null/null_summary.csv`, `outputs/figures/null_baselines.png`). Empirical one-sided $p = (1 + \#\{\text{null} \ge \text{obs}\}) / (1 + B)$.

| metric | observed | Null Y mean [95% band] | Null Y effect | Null Y p | Null U mean [95% band] | Null U p |
|---|---|---|---|---|---|---|
| Geoeffective rate (Dst ≤ −50 nT) | **0.451** | 0.096 [0.069, 0.127] | +0.355 | 0.001 | 0.076 [0.052, 0.101] | 0.001 |
| Intense storm rate (Dst ≤ −100 nT) | **0.084** | 0.010 [0.000, 0.023] | +0.074 | 0.001 | 0.007 [0.000, 0.017] | 0.001 |
| 27-day recurrence rate | 0.760 | 0.738 [0.685, 0.786] | +0.023 | **0.199** | 0.700 [0.647, 0.757] | 0.023 |
| RC ICME overlap (precision proxy) | **0.454** | 0.130 [0.098, 0.165] | +0.323 | 0.001 | 0.109 [0.078, 0.142] | 0.001 |

**Tagger null (200 Null Y sets, `outputs/null/tagger_null_summary.csv`):**
- `ICME (shock-driven)`: **33.8%** observed vs **2.9%** [1.2%, 4.6%] under Null Y ($p = 0.005$)
- `ICME`: **13.6%** observed vs **3.0%** [1.2%, 5.2%] under Null Y ($p = 0.005$)
- `SIR/CIR`: **39.3%** observed vs **42.7%** [37.6%, 47.7%] under Null Y ($p = 0.896$)
- `HSS`: **10.7%** observed vs **27.9%** [22.8%, 32.4%] under Null Y ($p = 1.000$)
- `Shock (isolated)`: **0.9%** vs **1.1%** ($p = 0.781$); `Unclassified`: **1.7%** vs **22.5%** ($p = 1.000$)

**Plain-language interpretation:** The detector catalogue is genuinely selective for space-weather disturbances: its geoeffective rate (45.1% vs 9.6% chance), intense-storm rate (8.4% vs 1.0% chance), and Richardson–Cane ICME overlap (45.4% vs 13.0% chance) are 3.5×–8.2× above the year-stratified null ($p = 0.001$). By contrast, the 76.0% 27-day recurrence rate is *not* statistically significant once solar-cycle year clustering is controlled for (Null Y $p = 0.199$, vs misleading $p = 0.023$ under Null U). Likewise, while the tagger's **ICME** rules are strongly informative over chance (47.4% combined vs 5.8% null), the **SIR/CIR** and **HSS** rules are **weakly informative** on their own—random windows in active years receive SIR/CIR (42.7%) and HSS (27.9%) labels at rates equal to or higher than the catalogue.

## Geoeffectiveness (M7)

`outputs/geoeff_by_type.csv`, `outputs/geoeff_drivers.csv`, `outputs/storm_table.csv`.

| type | n | geoeffective (min Dst ≤ −50 nT) | rate | median min Dst | median lag [h] |
|---|---|---|---|---|---|
| ICME (shock-driven) | 117 | 70 | **0.60** | −62 | 10 |
| ICME | 47 | 20 | 0.43 | −43 | 7 |
| HSS | 37 | 17 | 0.46 | −43 | 6 |
| SIR/CIR | 136 | 48 | 0.35 | −34 | 10 |
| Shock (isolated) | 3 | 0 | 0.00 | −36 | 8 |
| Unclassified | 6 | 1 | 0.17 | −14 | 8 |

- **Mann–Whitney U** on `dst_min_window`: ICME vs SIR/CIR p = 2.8e-6 (ICMEs significantly more geoeffective); ICME vs HSS p = 0.18 (not significant — fast hot streams also drive storms); HSS vs SIR/CIR p = 0.08.
- **Spearman drivers of min Dst** (more negative Dst ↔ stronger driver): max_VBs ρ = −0.74, min_Bz ρ = +0.71, bz_south_h ρ = −0.70, max_V ρ = −0.37, max_B ρ = −0.41, max_Pdyn ρ = −0.24 — the southward IMF electric-field proxy dominates, as reconnection theory predicts; ram pressure is weakest.
- **Intense storms (Dst ≤ −100 nT)**: 29 contiguous episodes in 2010–2022 (`outputs/storm_table.csv`); every one overlaps a catalogue interval (some episodes are sub-parts of the same storm, e.g. the double minima of 2015-10-07). Deepest: −234 nT (2015-03-17, St. Patrick's storm).

**Physics in three sentences:** Geoeffectiveness is controlled by the *orientation* of the IMF, not by speed or density alone — intervals with sustained southward Bz (large VBs) produce the deepest Dst depressions, while fast hot streams (HSS) are only moderately effective unless they carry a southward field. Shock-driven ICMEs are the most reliably geoeffective class because their sheaths and magnetic clouds combine strong, long-duration southward Bz with high dynamic pressure. SIR/CIR compressions raise density and |B| but usually lack sustained southward turning, so they produce weaker, shorter storms — consistent with the median Dst of −34 nT vs −62 nT for shock-driven ICMEs.
