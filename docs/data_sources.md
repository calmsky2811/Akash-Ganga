# Data sources

| Need | Source | Notes |
|---|---|---|
| Solar wind + IMF hourly | NASA SPDF OMNI2: `https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_YYYY.dat` (also `omni2_all_years.dat`) | Format doc: `.../low_res_omni/omni2.text`. Whitespace-delimited, 55 words/row. |
| Column map (0-based, = word−1) | year 0, doy 1, hour 2, \|B\| 8, Bz GSM 16, Tp 22, Np 23, V 24, flow pressure 28, **Dst 40** | In `src/heliowatch/data/omni.py::COLS`. Verified against `omni2.text` (see `docs/AUDIT.md` A1). |
| Fill values | \|B\| 999.9 · Bz 999.9 · Tp 9999999. · Np 999.9 · V 9999. · Pdyn 99.99 · Dst 99999 | `omni.py::FILL`. Verified. |
| Dst | Included in OMNI (source: WDC Kyoto). Cross-checked at `https://wdc.kugi.kyoto-u.ac.jp/dst_final/` | Kyoto `dst_final` matched OMNI for 3 storms (AUDIT A2). |
| ICME list | Richardson & Cane, "Near-Earth ICMEs since 1996", `https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm` | `events.fetch_richardson_cane` → `data/external/icme_rc.csv`; schema = `ICME_COLS` in `events.py`. |
| Shocks (optional) | NOAA SWPC event lists / Harvard-Smithsonian CfA ACE-Wind shock database | optional extra validation |
| Kp/G-scale (optional) | OMNI word 39 (Kp×10) | not required |

Citations: King & Papitashvili (2005) OMNI; Richardson & Cane (2010) ICME catalogue; Burton et al. (1975) Dst; Iyemori/WDC Kyoto for Dst.
