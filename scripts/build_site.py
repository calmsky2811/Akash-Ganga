from __future__ import annotations
import json, math, random, urllib.parse
from pathlib import Path

import pandas as pd
import plotly.offline as py_off

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PROC = ROOT / "data" / "processed"
SITE = ROOT / "site"
SITE.mkdir(parents=True, exist_ok=True)


def _milky_way_svg() -> str:
    rng = random.Random(42)
    cx, cy, angle = 50.0, 30.0, -16.0
    rad = angle * 3.14159265 / 180.0
    dx, dy = -math.sin(rad), math.cos(rad)
    stars = []
    for i in range(260):
        if i < 150:
            t = rng.uniform(-38, 38)
            off = rng.gauss(0, 5.5)
            x = cx + dx * t - dy * off
            y = cy + dy * t + dx * off
        else:
            x, y = rng.uniform(0, 100), rng.uniform(0, 100)
        if not (0 <= x <= 100 and 0 <= y <= 100):
            continue
        r = rng.uniform(0.35, 1.1)
        o = rng.uniform(0.18, 0.75)
        tint = rng.choice(["#ffffff", "#dfe6ff", "#ffe9c9"])
        stars.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.2f}" fill="{tint}" opacity="{o:.2f}"/>')
    band = ('<ellipse cx="50" cy="30" rx="72" ry="13" fill="url(#mw)" transform="rotate(-16 50 30)"/>'
            '<radialGradient id="mw"><stop offset="0" stop-color="#aebaff" stop-opacity="0.14"/>'
            '<stop offset="0.55" stop-color="#aebaff" stop-opacity="0.07"/>'
            '<stop offset="1" stop-color="#aebaff" stop-opacity="0"/></radialGradient>')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">{band}{"".join(stars)}</svg>'
    return "data:image/svg+xml," + urllib.parse.quote(svg)


def main():
    pal = json.loads((ROOT / "assets" / "palette.json").read_text(encoding="utf-8"))

    df = pd.read_parquet(PROC / "omni_clean.parquet")
    cat = pd.read_csv(OUT / "catalogue.csv")
    jac = pd.read_csv(OUT / "jaccard.csv", index_col=0)
    curves_te = pd.read_csv(OUT / "budget" / "curves_test.csv")
    mb = pd.read_csv(OUT / "budget" / "matched_budget.csv")
    null_sum = pd.read_csv(OUT / "null" / "null_summary.csv")
    null_samp = pd.read_csv(OUT / "null" / "null_samples.csv")
    storms = pd.read_csv(OUT / "storm_table.csv")

    ts_data = {
        "t": df.index.strftime("%Y-%m-%dT%H:%M").tolist(),
        "V": [None if pd.isna(x) else round(float(x), 1) for x in df["V"]],
        "Np": [None if pd.isna(x) else round(float(x), 2) for x in df["Np"]],
        "B": [None if pd.isna(x) else round(float(x), 2) for x in df["B"]],
        "Bz": [None if pd.isna(x) else round(float(x), 2) for x in df["Bz"]],
        "Dst": [None if pd.isna(x) else round(float(x), 1) for x in df["Dst"]],
    }

    def to_records(frame: pd.DataFrame) -> list[dict]:
        return json.loads(frame.to_json(orient="records"))

    cat_records = to_records(cat)
    top10_ids = cat.sort_values("peak_score_ensemble", ascending=False).head(10)["id"].tolist()

    null_y_samp = null_samp[null_samp["null_model"] == "year_stratified"]
    null_u_samp = null_samp[null_samp["null_model"] == "uniform"]

    ny_geoeff = null_sum[(null_sum.null_model == "year_stratified") & (null_sum.metric == "geoeff_rate")].iloc[0]
    mb_ens = mb[mb.detector == "ensemble"].set_index("target_budget")

    payload = {
        "pal": pal,
        "kpis": {
            "hours": len(df),
            "intervals": len(cat),
            "geoeff_pct": round(100 * float(cat["geoeffective"].mean()), 1),
            "geoeff_null_lo": round(100 * float(ny_geoeff["band_lo"]), 1),
            "geoeff_null_hi": round(100 * float(ny_geoeff["band_hi"]), 1),
            "geoeff_p": round(float(ny_geoeff["p_value"]), 4),
            "ens_b12": round(float(mb_ens.loc[12, "icme_recall"]), 3),
            "ens_b20": round(float(mb_ens.loc[20, "icme_recall"]), 3),
            "ens_b45": round(float(mb_ens.loc[45, "icme_recall"]), 3),
            "storms_covered": int(storms["detected"].sum()),
            "storms_total": len(storms),
        },
        "ts": ts_data,
        "cat": cat_records,
        "top10_ids": top10_ids,
        "jaccard": {"labels": jac.columns.tolist(), "z": jac.values.round(3).tolist()},
        "curves_te": to_records(curves_te[["detector", "intervals_per_year", "icme_recall", "recall_lo", "recall_hi", "prec_any"]]),
        "matched_budget": to_records(mb),
        "null_sum": to_records(null_sum),
        "null_y": {c: [round(float(x), 4) for x in null_y_samp[c]] for c in ["geoeff_rate", "intense_rate", "recur_27d_rate", "icme_overlap_rate"]},
        "null_u": {c: [round(float(x), 4) for x in null_u_samp[c]] for c in ["geoeff_rate", "intense_rate", "recur_27d_rate", "icme_overlap_rate"]},
    }

    csv_data_uri = "data:text/csv;charset=utf-8," + urllib.parse.quote(cat.to_csv(index=False))
    plotly_js = py_off.get_plotlyjs()
    data_json = json.dumps(payload, separators=(",", ":"))

    html = (HTML_TEMPLATE.replace("__PLOTLY_JS__", plotly_js)
            .replace("__DATA_JSON__", data_json)
            .replace("__CSV_DATA_URI__", csv_data_uri)
            .replace("__MILKY_WAY__", _milky_way_svg()))
    out_file = SITE / "index.html"
    out_file.write_text(html, encoding="utf-8")
    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"wrote {out_file} ({size_mb:.2f} MB)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>आकाश गंगा — Solar-Wind Anomaly Catalogue (2010–2022)</title>
<style>
:root {
  --bg: #141416;
  --panel: #1B1B1F;
  --panel-2: #242429;
  --line: #2E2E34;
  --text: #ECECE8;
  --mute: #9B9BA2;
  --accent: #D9A648;
  --focus: #8FA8FF;
  --serif: Georgia, 'Times New Roman', serif;
}
body::before {
  content: ""; position: fixed; inset: 0; z-index: -1; pointer-events: none;
  background-image: url("__MILKY_WAY__");
  background-size: cover; background-position: center 15%; background-repeat: no-repeat;
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
}
*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
  line-height: 1.6;
}
code, pre, .mono { font-family: ui-monospace, 'Cascadia Code', Consolas, monospace; }
a { color: var(--focus); }
::selection { background: color-mix(in srgb, var(--accent) 30%, transparent); }
h1, h2, .hero-sub { text-wrap: balance; }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; border-radius: 4px; }
.skip-link {
  position: absolute; left: -9999px; top: 8px; z-index: 1000;
  background: var(--panel); color: var(--text); padding: 8px 14px; border: 1px solid var(--line);
}
.skip-link:focus { left: 12px; }

.topbar {
  position: sticky; top: 0; z-index: 50;
  background: color-mix(in srgb, var(--bg) 80%, transparent);
  backdrop-filter: blur(12px) saturate(1.2);
  border-bottom: 1px solid var(--line);
}
.topbar-inner {
  max-width: 1120px; margin: 0 auto; padding: 12px 20px;
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.brand { font-weight: 650; letter-spacing: -0.01em; font-size: 0.98rem; }
.brand em { font-style: normal; color: var(--accent); }
.nav-links { display: flex; gap: 18px; flex-wrap: wrap; font-size: 0.88rem; }
.nav-links a { color: var(--mute); text-decoration: none; }
.nav-links a:hover { color: var(--text); }

.hero {
  border-bottom: 1px solid var(--line);
  padding: 64px 20px 48px;
}
.container { max-width: 1120px; margin: 0 auto; padding: 0 20px; }
.eyebrow {
  display: block; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.14em;
  color: var(--accent); font-weight: 600; margin-bottom: 14px;
}
h1 {
  font-family: var(--serif); font-weight: 500;
  font-size: clamp(2rem, 4vw, 3rem); line-height: 1.12; margin: 0 0 14px; letter-spacing: -0.01em;
}
.hero-sub { max-width: 720px; color: var(--mute); font-size: 1rem; margin: 0 0 10px; }
.hero-by { color: var(--mute); font-size: 0.85rem; margin: 0 0 32px; }
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 1px;
  background: var(--line); border: 1px solid var(--line); border-radius: 10px; overflow: hidden;
}
.kpi-card {
  background: color-mix(in srgb, var(--panel) 82%, transparent);
  backdrop-filter: blur(10px); padding: 18px 20px;
}
.kpi-label { font-size: 0.72rem; color: var(--mute); text-transform: uppercase; letter-spacing: 0.08em; }
.kpi-val { font-family: var(--serif); font-size: 1.6rem; font-weight: 500; margin: 6px 0 2px; letter-spacing: -0.01em; }
.kpi-note { font-size: 0.78rem; color: var(--mute); }

section { padding: 48px 0; border-bottom: 1px solid var(--line); }
h2 { font-size: 1.3rem; margin: 0 0 8px; letter-spacing: -0.01em; font-weight: 650; }
.sec-lead { color: var(--mute); margin: 0 0 24px; max-width: 780px; font-size: 0.95rem; }
.card {
  background: color-mix(in srgb, var(--panel) 84%, transparent);
  backdrop-filter: blur(10px);
  border: 1px solid var(--line); border-radius: 10px;
  padding: 20px; margin-bottom: 18px;
}
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 14px; }
.btn, .chip {
  background: var(--panel-2); color: var(--text); border: 1px solid var(--line);
  padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 0.82rem; font-weight: 500;
  text-decoration: none; display: inline-block;
  transition: border-color 0.15s ease, color 0.15s ease;
}
.btn:hover, .chip:hover { border-color: var(--mute); }
.btn.active, .chip.active {
  background: color-mix(in srgb, var(--accent) 16%, var(--panel-2));
  color: var(--accent); border-color: color-mix(in srgb, var(--accent) 55%, var(--line));
}
input[type="search"], select {
  background: var(--panel-2); color: var(--text); border: 1px solid var(--line);
  padding: 7px 12px; border-radius: 6px; font-size: 0.88rem;
}
input[type="search"]::placeholder { color: var(--mute); }

.table-wrap {
  overflow-x: auto; width: 100%; border: 1px solid var(--line); border-radius: 8px;
  background: color-mix(in srgb, var(--panel) 90%, transparent);
}
table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
th, td { padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { background: var(--panel-2); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--mute); position: sticky; top: 0; }
#budgetTable thead th { position: static; }
th.sortable { cursor: pointer; user-select: none; }
tbody tr:hover { background: color-mix(in srgb, var(--text) 4%, transparent); }
tbody tr.clickable { cursor: pointer; }
.badge {
  display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
  border: 1px solid currentColor;
}
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
.gallery-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }
.case-card {
  background: color-mix(in srgb, var(--panel) 84%, transparent);
  backdrop-filter: blur(10px);
  border: 1px solid var(--line); border-radius: 10px; padding: 16px;
  cursor: pointer; transition: border-color 0.15s ease, transform 0.15s ease;
}
.case-card:hover { border-color: var(--mute); transform: translateY(-1px); }
.modal-backdrop {
  position: fixed; inset: 0; background: rgba(10, 10, 12, 0.7); z-index: 200;
  display: none; align-items: center; justify-content: center; padding: 16px;
}
.modal-backdrop.open { display: flex; }
.modal {
  background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
  max-width: 960px; width: 100%; max-height: 90vh; overflow-y: auto; padding: 22px;
}
details {
  background: color-mix(in srgb, var(--panel) 84%, transparent);
  backdrop-filter: blur(10px);
  border: 1px solid var(--line); border-radius: 8px;
  padding: 12px 16px; margin-bottom: 10px;
}
summary { font-weight: 600; cursor: pointer; font-size: 0.95rem; }

.type-legend { display: flex; flex-wrap: wrap; gap: 14px; margin: 0 0 12px; font-size: 0.8rem; color: var(--mute); }
.type-legend span { display: inline-flex; align-items: center; gap: 6px; }
.type-legend i { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
.plot-box { width: 100%; min-height: 360px; }
</style>
</head>
<body>
<a class="skip-link" href="#main">Skip to content</a>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">आकाश <em>गंगा</em></div>
    <nav class="nav-links" aria-label="Primary navigation">
      <a href="#timeline">Timeline</a>
      <a href="#comparison">Detectors</a>
      <a href="#nulls">Chance test</a>
      <a href="#catalogue">Catalogue</a>
      <a href="#gallery">Cases</a>
      <a href="#how">Method</a>
    </nav>
  </div>
</header>

<section class="hero" aria-label="Overview metrics">
  <div class="container">
    <span class="eyebrow">Solar wind · OMNI2 hourly · 2010–2022</span>
    <h1>Solar-wind anomaly detection &amp; geoeffectiveness</h1>
    <p class="hero-sub">
      A statistical and unsupervised ML ensemble over 13 years of solar-wind plasma and IMF measurements —
      compared at matched alarm budgets and tested against chance baselines.
    </p>
    <p class="hero-by">by Akash</p>
    <div class="kpi-grid" id="kpiGrid"></div>
  </div>
</section>

<main id="main" class="container">
  <section id="timeline">
    <h2>Interactive solar-wind timeline</h2>
    <p class="sec-lead">
      Hourly solar wind speed, density, IMF field and Dst. Shaded bands are the 346 flagged intervals, coloured by type.
    </p>
    <div class="card">
      <div class="controls" role="group" aria-label="Timeline presets">
        <button class="btn preset-btn active" data-start="2015-03-15" data-end="2015-03-21" type="button">2015-03 · St Patrick's Day</button>
        <button class="btn preset-btn" data-start="2012-03-06" data-end="2012-03-13" type="button">2012-03 storm</button>
        <button class="btn preset-btn" data-start="2017-09-05" data-end="2017-09-11" type="button">2017-09 storm</button>
        <button class="btn preset-btn" data-start="2010-01-01" data-end="2022-12-31" type="button">Full 2010–2022</button>
      </div>
      <div id="typeLegend" class="type-legend" aria-label="Interval type colours"></div>
      <div id="timelinePlot" class="plot-box" style="min-height:660px;" aria-label="Interactive solar wind time series plot"></div>
    </div>
  </section>

  <section id="comparison">
    <h2>Which detector works best?</h2>
    <p class="sec-lead">
      Detectors raise different numbers of alarms, so recall is only comparable at equal budgets. Thresholds were tuned on
      <strong>2010–2016</strong> and frozen; all scores below are on held-out <strong>2017–2022</strong> and are lower bounds
      (the ICME catalogue is incomplete).
    </p>
    <div class="grid-2">
      <div class="card">
        <div id="budgetPlot" class="plot-box" aria-label="Matched alarm budget recall curves"></div>
      </div>
      <div class="card">
        <div id="jaccardPlot" class="plot-box" aria-label="Jaccard overlap heatmap between detectors"></div>
      </div>
    </div>
    <div class="card">
      <p style="margin-top:0;"><strong>Which detector to use:</strong> at low budgets (12–20 alarms/yr) the rolling-baseline
      <code>stats</code> detector adapts best to quiet solar minima; at 45/yr <code>mcd</code> is strongest
      (recall 0.842 [0.737, 0.930]); the <code>ensemble</code> — hours flagged by at least 2 of 5 detectors — is the balanced
      default used for this catalogue.</p>
      <div class="table-wrap">
        <table id="budgetTable">
          <thead>
            <tr>
              <th scope="col">Detector</th>
              <th colspan="3">target 12 alarms / yr</th>
              <th colspan="3">target 20 alarms / yr</th>
              <th colspan="3">target 45 alarms / yr</th>
            </tr>
            <tr>
              <th scope="col"></th>
              <th scope="col">test alarms/yr</th><th scope="col">ICME recall [CI]</th><th scope="col">precision proxy</th>
              <th scope="col">test alarms/yr</th><th scope="col">ICME recall [CI]</th><th scope="col">precision proxy</th>
              <th scope="col">test alarms/yr</th><th scope="col">ICME recall [CI]</th><th scope="col">precision proxy</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="nulls">
    <h2>Is it better than chance?</h2>
    <p class="sec-lead">
      Could chance produce the same catalogue? We test this by drawing 1,000 random sets of intervals
      with the same lengths as ours — once completely at random, and once keeping each year's count fixed
      (the fairer test, since storms cluster in active years).
    </p>
    <div class="card">
      <div id="nullPlot" class="plot-box" style="min-height:540px;" aria-label="Null baseline histograms"></div>
      <p class="sec-lead" style="margin-top:12px;margin-bottom:12px;">
        Geoeffectiveness, intense storms and ICME overlap all sit far above the chance band (p = 0.001).
        The 27-day recurrence rate, however, is <em>not</em> significant once year clustering is controlled for (p = 0.199) —
        storms recur because the Sun is active in clusters, not because the detector found periodic structure.
        The tagger tells a similar story: ICME labels separate real intervals from random windows,
        while SIR/CIR and HSS labels appear at near-chance rates on random windows.
      </p>
      <div class="table-wrap">
        <table id="nullTable">
          <thead>
            <tr>
              <th scope="col">What we measured</th><th scope="col">Catalogue</th>
              <th scope="col">Year-matched null [95% band]</th><th scope="col">Difference</th><th scope="col">p (year)</th>
              <th scope="col">Uniform null [95% band]</th><th scope="col">p (uniform)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="catalogue">
    <h2>The anomaly catalogue</h2>
    <p class="sec-lead">Filter by type or geoeffectiveness, search, sort, or click a row for its time series and evidence.</p>
    <div class="card">
      <div class="controls">
        <input id="catSearch" type="search" placeholder="Search ID, evidence, features..." aria-label="Search catalogue">
        <div id="typeChips" class="controls" style="margin-bottom:0;" role="group" aria-label="Filter by type"></div>
        <label style="display:flex;align-items:center;gap:6px;font-size:0.84rem;cursor:pointer;">
          <input id="geoOnly" type="checkbox"> Geoeffective only (Dst ≤ −50 nT)
        </label>
        <button id="showAllBtn" class="btn" type="button">Show all 346</button>
        <a class="btn" href="__CSV_DATA_URI__" download="akash_ganga_catalogue.csv">Download CSV</a>
      </div>
      <div id="catCount" class="kpi-note" style="margin-bottom:8px;"></div>
      <div class="table-wrap" style="max-height:520px;overflow-y:auto;">
        <table id="catTable">
          <thead>
            <tr>
              <th scope="col" class="sortable" data-key="id">ID</th>
              <th scope="col" class="sortable" data-key="start">Start (UTC)</th>
              <th scope="col" class="sortable" data-key="duration_h">Dur (h)</th>
              <th scope="col" class="sortable" data-key="type">Type</th>
              <th scope="col" class="sortable" data-key="max_V">max V</th>
              <th scope="col" class="sortable" data-key="max_B">max |B|</th>
              <th scope="col" class="sortable" data-key="min_Bz">min Bz</th>
              <th scope="col" class="sortable" data-key="dst_min_window">min Dst</th>
              <th scope="col" class="sortable" data-key="peak_score_ensemble">Score</th>
              <th scope="col">Key features</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="gallery">
    <h2>Case gallery</h2>
    <p class="sec-lead">The ten highest-scoring intervals. Click one for the full time series and evidence.</p>
    <div class="gallery-grid" id="galleryGrid"></div>
  </section>

  <section id="how">
    <h2>How it works</h2>
    <details open>
      <summary>1 · Data &amp; cleaning</summary>
      <p>We start from NASA OMNI2 hourly measurements, 2010–2022 — 113,952 rows, verified against the archive checksum. Only physically impossible values are removed; real extremes are kept. Gaps of 3 h or less are linearly interpolated (0.13% of hours). From the raw parameters we derive log-density, log-temperature, dynamic pressure, expected temperature, and a proxy for the southward electric field that drives reconnection.</p>
    </details>
    <details>
      <summary>2 · Five detectors, one vote</summary>
      <p>The statistical detector flags hours where 2 or more parameters sit far from their own 27-day rolling baseline (robust z-score), plus sudden 1-hour jumps and strongly southward field. Four unsupervised ML models — Isolation Forest, LOF, MCD, and a small autoencoder — each learn what "normal" looks like from the <strong>train years 2010–2016 only</strong>. An hour counts as anomalous when at least 2 of the 5 detectors agree.</p>
    </details>
    <details>
      <summary>3 · Labels &amp; storm response</summary>
      <p>A set of transparent, evidence-printing rules labels each interval as ICME, shock-driven ICME, high-speed stream, SIR/CIR, isolated shock, or unclassified. An interval counts as geoeffective if the deepest Dst reading within it (plus a 12 h lag for the ring current) reaches −50 nT or lower. The chance tests below show the ICME labels are strongly informative, while the stream-type labels are weaker — we say so rather than oversell them.</p>
    </details>
    <details>
      <summary>Limitations</summary>
      <p>Hourly resolution blurs shock ramps; OMNI is propagated to the bow shock, so timing carries ~hour uncertainty; the ICME catalogue is incomplete, so recall and precision figures are lower bounds; post-2020 Dst may be provisional; and the 27-day recurrence flag has a ~74% chance-coincidence rate in active years.</p>
    </details>
  </section>

</main>

<div id="eventModal" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="modalTitle">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:10px;">
      <h3 id="modalTitle" style="margin:0;">Event</h3>
      <button id="closeModal" class="btn" type="button" aria-label="Close event details">Close</button>
    </div>
    <p id="modalMeta" style="margin:0 0 8px;"></p>
    <p id="modalEvidence" class="kpi-note" style="margin:0 0 12px;"></p>
    <div id="modalPlot" style="min-height:480px;"></div>
  </div>
</div>

<script>__PLOTLY_JS__</script>
<script>
const D = __DATA_JSON__;
const PAL = D.pal;

function plotLayoutBase() {
  return {
    paper_bgcolor: '#1B1B1F',
    plot_bgcolor: '#141416',
    font: { color: '#ECECE8', family: 'system-ui, Segoe UI, sans-serif', size: 12 },
    gridcolor: '#2E2E34',
    linecolor: '#2E2E34',
  };
}

const LINE_COLORS = { V: '#D9A648', Np: '#4FB3A9', B: '#7C9BD4', Bz: '#DE7E8E' };

document.getElementById('typeLegend').innerHTML = Object.entries(PAL.types)
  .map(([t, c]) => `<span><i style="background:${c}"></i>${t}</span>`).join('');

const kpiGrid = document.getElementById('kpiGrid');
const kpis = [
  ['Hours analysed', D.kpis.hours.toLocaleString(), 'OMNI2 hourly, 2010–2022'],
  ['Anomalous intervals', String(D.kpis.intervals), 'flagged by ≥ 2 of 5 detectors'],
  ['Geoeffective intervals', `${D.kpis.geoeff_pct}%`, `produced Dst ≤ −50 nT · chance range ${D.kpis.geoeff_null_lo}–${D.kpis.geoeff_null_hi}%`],
  ['ICME recall', `${D.kpis.ens_b12} / ${D.kpis.ens_b20} / ${D.kpis.ens_b45}`, 'at 12 / 20 / 45 alarms per year'],
  ['Storms covered', `${D.kpis.storms_covered} / ${D.kpis.storms_total}`, 'every Dst ≤ −100 nT episode'],
];
kpiGrid.innerHTML = kpis.map(([l, v, n]) => `
  <div class="kpi-card">
    <div class="kpi-label">${l}</div>
    <div class="kpi-val">${v}</div>
    <div class="kpi-note">${n}</div>
  </div>`).join('');

function renderTimeline(startStr, endStr) {
  const base = plotLayoutBase();
  const sIdx = D.ts.t.findIndex(x => x >= startStr);
  let eIdx = D.ts.t.findIndex(x => x > endStr + 'T23:59');
  if (eIdx < 0) eIdx = D.ts.t.length;
  const step = (eIdx - sIdx) > 15000 ? 6 : 1;
  const idx = [];
  for (let i = Math.max(0, sIdx); i < eIdx; i += step) idx.push(i);
  const tx = idx.map(i => D.ts.t[i]);
  const vars = [
    ['V', 'V [km/s]', LINE_COLORS.V, 1],
    ['Np', 'Np [cm⁻³]', LINE_COLORS.Np, 2],
    ['B', '|B| [nT]', LINE_COLORS.B, 3],
    ['Bz', 'Bz [nT]', LINE_COLORS.Bz, 4],
    ['Dst', 'Dst [nT]', base.font.color, 5],
  ];
  const traces = vars.map(([k, lab, col, row]) => ({
    x: tx, y: idx.map(i => D.ts[k][i]), type: 'scatter', mode: 'lines',
    name: lab, line: { color: col, width: 1.3 }, xaxis: 'x', yaxis: row === 1 ? 'y' : `y${row}`
  }));
  const shapes = [];
  const hoverX = [], hoverY = [], hoverText = [];
  for (const r of D.cat) {
    if (r.end.slice(0, 10) >= startStr && r.start.slice(0, 10) <= endStr) {
      const col = PAL.types[r.type] || PAL.flare;
      shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: r.start.replace(' ', 'T'), x1: r.end.replace(' ', 'T'), y0: 0, y1: 1, fillcolor: col, opacity: 0.16, line: { width: 0 } });
      hoverX.push(r.start.replace(' ', 'T'));
      hoverY.push(r.dst_min_window);
      hoverText.push(`${r.id} (${r.type})<br>min Dst: ${r.dst_min_window} nT<br>${r.evidence}`);
    }
  }
  traces.push({
    x: hoverX, y: hoverY, text: hoverText, hoverinfo: 'text', mode: 'markers',
    marker: { size: 7, color: PAL.flare, symbol: 'diamond' }, name: 'Interval start', xaxis: 'x', yaxis: 'y5'
  });
  const layout = {
    paper_bgcolor: base.paper_bgcolor, plot_bgcolor: base.plot_bgcolor, font: base.font,
    height: 660, margin: { l: 55, r: 20, t: 16, b: 40 }, showlegend: false, shapes,
    grid: { rows: 5, columns: 1, pattern: 'independent', roworder: 'top to bottom' },
    xaxis: { rangeslider: { visible: true, thickness: 0.05 }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis: { title: { text: 'V' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis2: { title: { text: 'Np' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis3: { title: { text: '|B|' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis4: { title: { text: 'Bz' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis5: { title: { text: 'Dst' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
  };
  Plotly.react('timelinePlot', traces, layout, { responsive: true, displaylogo: false });
}

document.querySelectorAll('.preset-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderTimeline(btn.dataset.start, btn.dataset.end);
  });
});

function renderBudgetAndJaccard() {
  const base = plotLayoutBase();
  const detColors = {
    ensemble: '#D9A648',
    mcd: '#0072B2', lof: '#009E73', iforest: '#E69F00', ae: '#CC79A7', stats: '#D55E00'
  };
  const traces = Object.keys(detColors).map(det => {
    const g = D.curves_te.filter(r => r.detector === det).sort((a, b) => a.intervals_per_year - b.intervals_per_year);
    return {
      x: g.map(r => r.intervals_per_year), y: g.map(r => r.icme_recall),
      mode: 'lines', name: det, line: { color: detColors[det], width: det === 'ensemble' ? 3 : 2 }
    };
  });
  const shapes = [12, 20, 45].map(b => ({ type: 'line', x0: b, x1: b, y0: 0, y1: 0.9, line: { color: base.linecolor, dash: 'dash', width: 1 } }));
  Plotly.react('budgetPlot', traces, {
    paper_bgcolor: base.paper_bgcolor, plot_bgcolor: base.plot_bgcolor, font: base.font,
    title: { text: 'ICME recall vs alarms per year', font: { size: 13 } }, height: 400, margin: { l: 50, r: 14, t: 64, b: 36 },
    xaxis: { title: { text: 'Test alarms per year' }, range: [0, 62], gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis: { title: { text: 'ICME recall (lower bound)' }, range: [0, 0.92], gridcolor: base.gridcolor, linecolor: base.linecolor },
    shapes, legend: { orientation: 'h', y: 1.14, x: 0 }
  }, { responsive: true, displaylogo: false });

  const zHi = D.jaccard.z.map(row => row.map(v => v >= 0.55 ? v : null));
  const zLo = D.jaccard.z.map(row => row.map(v => v < 0.55 ? v : null));
  const txtHi = D.jaccard.z.map(row => row.map(v => v >= 0.55 ? v.toFixed(2) : ''));
  const txtLo = D.jaccard.z.map(row => row.map(v => v < 0.55 ? v.toFixed(2) : ''));
  const heatBase = {
    x: D.jaccard.labels, y: D.jaccard.labels, type: 'heatmap', colorscale: 'Viridis', zmin: 0, zmax: 1,
    showscale: false, hoverinfo: 'skip'
  };
  Plotly.react('jaccardPlot', [
    { ...heatBase, z: zHi, text: txtHi, texttemplate: '%{text}', textfont: { color: '#0F172A', size: 10 } },
    { ...heatBase, z: zLo, text: txtLo, texttemplate: '%{text}', textfont: { color: '#E6EDF6', size: 10 } },
  ], {
    paper_bgcolor: base.paper_bgcolor, plot_bgcolor: base.plot_bgcolor, font: base.font,
    title: { text: 'Agreement between detectors' }, height: 380, margin: { l: 70, r: 16, t: 40, b: 50 }
  }, { responsive: true, displaylogo: false });

  const tbody = document.querySelector('#budgetTable tbody');
  const dets = [...new Set(D.matched_budget.map(r => r.detector))];
  tbody.innerHTML = dets.map(det => {
    const byB = Object.fromEntries(D.matched_budget.filter(r => r.detector === det).map(r => [r.target_budget, r]));
    const cells = [12, 20, 45].map(b => {
      const r = byB[b];
      if (!r.reachable) return `<td>n/a (max ${r.max_reachable_train})</td><td>—</td><td>—</td>`;
      return `<td>${r.test_int_yr.toFixed(1)}</td><td><strong>${r.icme_recall.toFixed(3)}</strong> [${r.recall_lo.toFixed(2)}, ${r.recall_hi.toFixed(2)}]</td><td>${r.prec_any.toFixed(3)}</td>`;
    }).join('');
    return `<tr><td><strong>${det}</strong></td>${cells}</tr>`;
  }).join('');
}

function renderNulls() {
  const base = plotLayoutBase();
  const cY = '#6BA3E8';
  const cU = '#8A8A92';
  const cObs = '#DE7E8E';
  const specs = [
    ['geoeff_rate', 'Geoeffective (Dst ≤ −50 nT)', 1],
    ['intense_rate', 'Intense storms (Dst ≤ −100 nT)', 2],
    ['recur_27d_rate', 'Recurs within 27 days', 3],
    ['icme_overlap_rate', 'Overlaps a listed ICME', 4],
  ];
  const traces = [];
  const shapes = [];
  const annotations = [];
  specs.forEach(([k, title, i]) => {
    const ax = i === 1 ? '' : i;
    traces.push({ x: D.null_y[k], type: 'histogram', nbinsx: 24, name: 'Null Y', marker: { color: cY, opacity: 0.75 }, xaxis: `x${ax}`, yaxis: `y${ax}`, showlegend: i === 1 });
    traces.push({ x: D.null_u[k], type: 'histogram', nbinsx: 24, name: 'Null U', marker: { color: cU, opacity: 0.45 }, xaxis: `x${ax}`, yaxis: `y${ax}`, showlegend: i === 1 });
    const row = D.null_sum.find(r => r.null_model === 'year_stratified' && r.metric === k);
    shapes.push({ type: 'line', xref: `x${ax}`, yref: `y${ax} domain`, x0: row.observed, x1: row.observed, y0: 0, y1: 1, line: { color: cObs, width: 2 } });
    annotations.push({ text: `${title} (obs=${row.observed.toFixed(3)}, p=${row.p_value.toFixed(3)})`, xref: `x${ax} domain`, yref: `y${ax} domain`, x: 0.5, y: 1.1, showarrow: false, font: { size: 11 } });
  });
  Plotly.react('nullPlot', traces, {
    paper_bgcolor: base.paper_bgcolor, plot_bgcolor: base.plot_bgcolor, font: base.font,
    barmode: 'overlay', height: 560, margin: { l: 48, r: 20, t: 58, b: 40 },
    grid: { rows: 2, columns: 2, pattern: 'independent' }, shapes, annotations,
    legend: { orientation: 'h', y: 1.08, x: 0.8 }
  }, { responsive: true, displaylogo: false });

  const tbody = document.querySelector('#nullTable tbody');
  tbody.innerHTML = specs.map(([k, title]) => {
    const ny = D.null_sum.find(r => r.null_model === 'year_stratified' && r.metric === k);
    const nu = D.null_sum.find(r => r.null_model === 'uniform' && r.metric === k);
    return `<tr>
      <td><strong>${title}</strong></td><td><strong>${ny.observed.toFixed(3)}</strong></td>
      <td>${ny.null_mean.toFixed(3)} [${ny.band_lo.toFixed(3)}, ${ny.band_hi.toFixed(3)}]</td>
      <td>+${ny.effect.toFixed(3)}</td><td><strong>${ny.p_value.toFixed(4)}</strong></td>
      <td>${nu.null_mean.toFixed(3)} [${nu.band_lo.toFixed(3)}, ${nu.band_hi.toFixed(3)}]</td><td>${nu.p_value.toFixed(4)}</td>
    </tr>`;
  }).join('');
}

let activeTypes = new Set(Object.keys(PAL.types));
let showAll = false;
let sortKey = 'peak_score_ensemble';
let sortAsc = false;

const typeChips = document.getElementById('typeChips');
Object.keys(PAL.types).forEach(t => {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'chip active';
  b.textContent = t;
  b.style.borderColor = PAL.types[t];
  b.addEventListener('click', () => {
    if (activeTypes.has(t)) { activeTypes.delete(t); b.classList.remove('active'); }
    else { activeTypes.add(t); b.classList.add('active'); }
    renderCatTable();
  });
  typeChips.appendChild(b);
});

document.getElementById('catSearch').addEventListener('input', renderCatTable);
document.getElementById('geoOnly').addEventListener('change', renderCatTable);
document.getElementById('showAllBtn').addEventListener('click', e => {
  showAll = !showAll;
  e.target.textContent = showAll ? 'Show top 50' : 'Show all 346';
  renderCatTable();
});
document.querySelectorAll('#catTable th.sortable').forEach(th => {
  th.addEventListener('click', () => {
    const k = th.dataset.key;
    if (sortKey === k) sortAsc = !sortAsc;
    else { sortKey = k; sortAsc = k === 'id' || k === 'start' || k === 'type'; }
    renderCatTable();
  });
});

function renderCatTable() {
  const q = document.getElementById('catSearch').value.trim().toLowerCase();
  const geo = document.getElementById('geoOnly').checked;
  let rows = D.cat.filter(r => activeTypes.has(r.type) && (!geo || r.geoeffective) &&
    (!q || r.id.toLowerCase().includes(q) || (r.evidence || '').toLowerCase().includes(q) || (r.top_features || '').toLowerCase().includes(q)));
  rows.sort((a, b) => {
    const av = a[sortKey], bv = b[sortKey];
    if (typeof av === 'number' && typeof bv === 'number') return sortAsc ? av - bv : bv - av;
    return sortAsc ? String(av).localeCompare(String(bv)) : String(bv).localeCompare(String(av));
  });
  const total = rows.length;
  const shown = showAll ? rows : rows.slice(0, 50);
  document.getElementById('catCount').textContent = `Showing ${shown.length} of ${total} matching intervals (click any row for details).`;
  const tbody = document.querySelector('#catTable tbody');
  tbody.innerHTML = shown.map(r => `
    <tr class="clickable" data-id="${r.id}" tabindex="0">
      <td class="mono">${r.id}</td><td>${r.start}</td><td>${r.duration_h}</td>
      <td><span class="badge" style="color:${PAL.types[r.type] || PAL.flare}">${r.type}</span></td>
      <td>${Number(r.max_V).toFixed(0)}</td><td>${Number(r.max_B).toFixed(1)}</td>
      <td>${Number(r.min_Bz).toFixed(1)}</td><td>${Number(r.dst_min_window).toFixed(0)}</td>
      <td>${Number(r.peak_score_ensemble).toFixed(3)}</td><td>${r.top_features || ''}</td>
    </tr>`).join('');
  tbody.querySelectorAll('tr').forEach(tr => {
    tr.addEventListener('click', () => openModal(tr.dataset.id));
    tr.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openModal(tr.dataset.id); } });
  });
}

const galleryGrid = document.getElementById('galleryGrid');
galleryGrid.innerHTML = D.top10_ids.map(id => {
  const r = D.cat.find(x => x.id === id);
  return `<div class="case-card" data-id="${r.id}" tabindex="0" role="button" aria-label="Inspect ${r.id}">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <strong class="mono">${r.id}</strong>
      <span class="badge" style="color:${PAL.types[r.type] || PAL.flare}">${r.type}</span>
    </div>
    <div class="kpi-note">${r.start} → ${r.end} (${r.duration_h} h)</div>
    <div style="margin:6px 0;font-size:0.86rem;">Vmax <strong>${Number(r.max_V).toFixed(0)}</strong> km/s · Bz min <strong>${Number(r.min_Bz).toFixed(1)}</strong> nT · Dst min <strong>${Number(r.dst_min_window).toFixed(0)}</strong> nT</div>
    <div class="kpi-note">${r.top_features || ''}</div>
  </div>`;
}).join('');
galleryGrid.querySelectorAll('.case-card').forEach(c => {
  c.addEventListener('click', () => openModal(c.dataset.id));
  c.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openModal(c.dataset.id); } });
});

const modal = document.getElementById('eventModal');
document.getElementById('closeModal').addEventListener('click', () => modal.classList.remove('open'));
modal.addEventListener('click', e => { if (e.target === modal) modal.classList.remove('open'); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') modal.classList.remove('open'); });

function openModal(id) {
  const r = D.cat.find(x => x.id === id);
  if (!r) return;
  document.getElementById('modalTitle').textContent = `${r.id} — ${r.type}`;
  document.getElementById('modalMeta').innerHTML = `${r.start} to ${r.end} (${r.duration_h} h) · min Dst <strong>${Number(r.dst_min_window).toFixed(0)} nT</strong> (${r.dst_class}) · detected by <code>${r.detected_by}</code>`;
  document.getElementById('modalEvidence').textContent = `Evidence: ${r.evidence} · Top features: ${r.top_features}`;
  modal.classList.add('open');

  const sTime = new Date(new Date(r.start.replace(' ', 'T') + 'Z').getTime() - 36 * 3600 * 1000).toISOString().slice(0, 16);
  const eTime = new Date(new Date(r.end.replace(' ', 'T') + 'Z').getTime() + 48 * 3600 * 1000).toISOString().slice(0, 16);
  const i0 = Math.max(0, D.ts.t.findIndex(x => x >= sTime));
  let i1 = D.ts.t.findIndex(x => x > eTime);
  if (i1 < 0) i1 = D.ts.t.length;
  const tx = D.ts.t.slice(i0, i1);
  const base = plotLayoutBase();
  const traces = [
    ['V', 'V', LINE_COLORS.V, 1], ['Np', 'Np', LINE_COLORS.Np, 2], ['B', '|B|', LINE_COLORS.B, 3], ['Bz', 'Bz', LINE_COLORS.Bz, 4], ['Dst', 'Dst', base.font.color, 5]
  ].map(([k, lab, col, row]) => ({
    x: tx, y: D.ts[k].slice(i0, i1), type: 'scatter', mode: 'lines', name: lab,
    line: { color: col, width: 1.5 }, xaxis: 'x', yaxis: row === 1 ? 'y' : `y${row}`
  }));
  Plotly.react('modalPlot', traces, {
    paper_bgcolor: base.paper_bgcolor, plot_bgcolor: base.plot_bgcolor, font: base.font,
    height: 480, margin: { l: 48, r: 16, t: 10, b: 36 }, showlegend: false,
    grid: { rows: 5, columns: 1, pattern: 'independent', roworder: 'top to bottom' },
    yaxis: { title: { text: 'V' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis2: { title: { text: 'Np' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis3: { title: { text: '|B|' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis4: { title: { text: 'Bz' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    yaxis5: { title: { text: 'Dst' }, gridcolor: base.gridcolor, linecolor: base.linecolor },
    shapes: [{ type: 'rect', xref: 'x', yref: 'paper', x0: r.start.replace(' ', 'T'), x1: r.end.replace(' ', 'T'), y0: 0, y1: 1, fillcolor: PAL.types[r.type] || PAL.flare, opacity: 0.18, line: { width: 0 } }]
  }, { responsive: true, displaylogo: false });
}

function renderAllPlots() {
  const activeBtn = document.querySelector('.preset-btn.active');
  renderTimeline(activeBtn ? activeBtn.dataset.start : '2015-03-15', activeBtn ? activeBtn.dataset.end : '2015-03-21');
  renderBudgetAndJaccard();
  renderNulls();
}

renderCatTable();
renderAllPlots();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
