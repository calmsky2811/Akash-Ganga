# EDA notes — real OMNI2 hourly, 2010-2022 (113,952 h)

Figures: `outputs/figures/eda_*.png` (script: `scripts/eda.py`).

1. **Coverage is essentially complete.** Remaining missing after cleaning: V 0.21 %, Np 0.75 %, Tp 0.29 %, B 0.19 %, Bz 0.22 %, Dst 0 %; only 0.13 % of hours needed short-gap interpolation (≤3 h). No rows were dropped for physical implausibility.
2. **Distributions are heavy-tailed.** Np median 4.8 cm⁻³ but p99.9 ≈ 43; Tp median ~6×10⁴ K, p99.9 ≈ 7.7×10⁵ K; V spans 240–878 km/s. Log-transforming Np/Tp (already in pipeline) is justified; raw z-scores would be dominated by rare extremes.
3. **Solar-cycle drift is visible but moderate in V.** Yearly mean V ranges 378 (2020, cycle minimum) to 455 km/s (2017); the spread within each year is larger than the between-year drift, which is exactly why the stats detector uses a *rolling* 27-day baseline rather than a global threshold.
4. **27-day recurrence is real.** V autocorrelation at lag 648 h (27 d) is 0.42 (vs 0.03 at 168 h); the 54-day harmonic is 0.28. Coronal-hole streams recur with the solar rotation — supports the 27-day rolling window and the `recur_27d` catalogue flag.
5. **Correlations match known solar-wind physics.** V–Tp r=0.68 (hot fast wind), Np–Pdyn r=0.80 (pressure ∝ N·V²), B–Np r=0.29, Bz–Dst r=+0.32 (southward, i.e. negative, Bz excursions drive Dst negative — a positive correlation between the signed quantities). Pdyn–Dst ≈ 0 confirms Dst is driven by IMF orientation, not ram pressure alone.
6. **Sanity storms check out.** All three `sanity_windows` show clear storm structure (V/Np/B enhancements, Bz southward excursions) with Dst minima −145 (2012-03), −234 (2015-03-17, matches the Richardson–Cane ICME 2015-03-17 13:00 UT and Kyoto final Dst), −148 nT (2017-09).
7. **Dst coverage is complete for the period**, including the deep 2015 minimum of −234 nT; post-2020 values may be provisional (WDC Kyoto quicklook) — noted as a limitation.
