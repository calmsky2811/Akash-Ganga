# Open questions / caveats carried into the report

1. **Dst after ~2020 may be provisional** (OMNI distributes WDC Kyoto quicklook values that get revised). All post-2020 Dst-dependent numbers (geoeffectiveness, storm table) should be re-checked against `dst_final` before publication.
2. **Richardson & Cane catalogue is a living document** — it is revised (last noted revision July 2026 in the page header) and also has a DOI version (10.7910/DVN/C2MHTH). `icme_rc.csv` is a snapshot from 2026-12-16; re-fetch for reproducibility.
3. **Tex formula**: verified as Lopez & Freeman (1986)/Lopez (1987) piecewise form used by Richardson & Cane (see D25). The `R^β` radial correction is 1 at 1 AU and was not applied.
4. **recurs_27d has a high chance-coincidence rate** (~27 intervals/yr); it is corroborating evidence only, not a recurrence proof. A stricter test (e.g. requiring similar plasma signatures 27 d apart) is future work.
5. **Precision is a proxy everywhere** — no complete ground truth exists; reported "prec_*" columns must never be quoted as true precision.
6. **Network note**: NASA SPDF/OMNI hosts were unreachable (DNS sinkhole) from the build machine; OMNI2 files were fetched via a reader proxy and verified row-by-row. `heliowatch download` works normally elsewhere.
