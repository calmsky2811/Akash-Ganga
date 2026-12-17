import json, os
from pathlib import Path
import pandas as pd, plotly.graph_objects as go, streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("HELIO_OUT", ROOT / "outputs")); PROC = Path(os.environ.get("HELIO_PROC", ROOT / "data/processed"))
PAL = json.loads((ROOT / "assets/palette.json").read_text())
st.set_page_config(page_title="आकाश गंगा", page_icon="☀️", layout="wide")


@st.cache_data
def load(out, proc):
    df = pd.read_parquet(Path(proc) / "omni_clean.parquet"); res = pd.read_parquet(Path(out) / "flags.parquet")
    cat = pd.read_csv(Path(out) / "catalogue.csv", parse_dates=["start", "end", "dst_min_time"])
    mets = {s: pd.read_csv(Path(out) / f"metrics_{s}.csv", index_col=0) for s in ("train", "test", "all") if (Path(out) / f"metrics_{s}.csv").exists()}
    return df, res, cat, mets


try:
    df, res, cat, mets = load(str(OUT), str(PROC))
except FileNotFoundError as e:
    st.error(f"Outputs not found ({e}). Run `heliowatch run` (or `heliowatch demo`) first."); st.stop()

ICME_CSV = ROOT / "data" / "external" / "icme_rc.csv"
icme = pd.read_csv(ICME_CSV, parse_dates=["icme_start", "icme_end"]) if ICME_CSV.exists() else pd.DataFrame(columns=["icme_start", "icme_end"])

DETS = [c[5:] for c in res.columns if c.startswith("flag_") and c not in ("flag_jump", "flag_bz_south")]
PANELS = [("V", "Vsw km/s", PAL["sun"]), ("Np", "Np cm⁻³", PAL["ion"]), ("B", "|B| nT", PAL["blue"]), ("Bz", "Bz GSM nT", PAL["flare"]), ("Dst", "Dst nT", PAL["text"])]


def figure(a, b, show_cat=True, dets=(), height=760, show_icme=False):
    d = df.loc[a:b]
    fig = make_subplots(rows=len(PANELS) + 1, cols=1, shared_xaxes=True, vertical_spacing=.025, row_heights=[1] * len(PANELS) + [.6])
    for i, (c, lab, col) in enumerate(PANELS, 1):
        fig.add_trace(go.Scattergl(x=d.index, y=d[c], mode="lines", line=dict(color=col, width=1), name=c, showlegend=False), row=i, col=1)
        fig.update_yaxes(title_text=lab, row=i, col=1)
    fig.add_hline(y=-50, line=dict(color="grey", dash="dash", width=1), row=len(PANELS), col=1)
    for j, n in enumerate(dets):
        f = res.loc[d.index, f"flag_{n}"]
        fig.add_trace(go.Scattergl(x=d.index[f], y=[n] * int(f.sum()), mode="markers", marker=dict(size=4), name=n, showlegend=False), row=len(PANELS) + 1, col=1)
    if show_cat:
        for _, r in cat[(cat.end >= a) & (cat.start <= b)].iterrows():
            fig.add_vrect(x0=r.start, x1=r.end, fillcolor=PAL["types"].get(r.get("type", ""), PAL["flare"]), opacity=.22, line_width=0)
    if show_icme and len(icme):
        for _, r in icme[(icme.icme_end >= a) & (icme.icme_start <= b)].iterrows():
            for row in range(1, len(PANELS) + 1):
                fig.add_vrect(x0=r.icme_start, x1=r.icme_end, fillcolor="rgba(0,0,0,0)", line=dict(color="#00E5FF", width=1.2, dash="dot"), row=row, col=1)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), template="plotly_dark", paper_bgcolor=PAL["bg"], plot_bgcolor=PAL["bg"])
    return fig


c1, c2 = st.columns([1, 8])
c1.image(str(ROOT / "assets/logo.svg"), width=70)
c2.title("आकाश गंगा"); c2.caption("Solar-wind anomaly detection · statistics + machine learning · ICME / HSS / SIR · Dst geoeffectiveness · by Akash")
k = st.columns(4)
k[0].metric("Hours analysed", f"{len(df):,}"); k[1].metric("Anomalous intervals", len(cat))
k[2].metric("Geoeffective (Dst ≤ −50 nT)", f"{int(cat.geoeffective.sum())} ({cat.geoeffective.mean():.0%})")
k[3].metric("Types found", cat.type.nunique())
t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Explorer", "Catalogue", "Detector comparison", "Geoeffectiveness", "Event detail", "Alarm budgets", "Chance test"])

with t1:
    lo, hi = df.index.min().date(), df.index.max().date()
    rng = st.date_input("Window", (hi - pd.Timedelta(days=60) if (hi - lo).days > 60 else lo, hi), min_value=lo, max_value=hi)
    dets = st.multiselect("Detector strips", DETS, default=["stats", "iforest", "ensemble"] if "ensemble" in DETS else DETS[:3])
    show_icme = st.checkbox("Overlay Richardson–Cane ICME catalogue", value=False)
    if len(rng) == 2:
        st.plotly_chart(figure(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]) + pd.Timedelta(hours=23), True, dets, show_icme=show_icme), width="stretch")
        st.caption("Shaded bands = catalogue intervals coloured by type. Strips = hours flagged by each detector. Cyan dotted boxes = Richardson–Cane ICMEs.")

with t2:
    types = st.multiselect("Type", sorted(cat.type.unique()), default=sorted(cat.type.unique()))
    geo = st.checkbox("Geoeffective only")
    v = cat[cat.type.isin(types) & (cat.geoeffective if geo else True)]
    cols = ["id", "start", "end", "duration_h", "type", "confidence", "max_V", "max_Np", "max_Tp", "max_B", "min_Bz", "dst_min_window", "dst_class", "top_features", "detected_by"] if "top_features" in cat else ["id", "start", "end", "duration_h", "type", "confidence", "max_V", "max_Np", "max_Tp", "max_B", "min_Bz", "dst_min_window", "dst_class", "detected_by"]
    st.dataframe(v[cols], width="stretch", hide_index=True)
    st.download_button("Download catalogue CSV", v.to_csv(index=False), "catalogue.csv")

with t3:
    sp = st.radio("Period", list(mets), index=min(1, len(mets) - 1), horizontal=True)
    st.dataframe(mets[sp].round(3), width="stretch")
    m = mets[sp]; cols = [c for c in ["icme_recall", "prec_any", "pr_auc", "roc_auc"] if c in m]
    st.bar_chart(m[cols])
    jp = OUT / "jaccard.csv"
    if jp.exists():
        j = pd.read_csv(jp, index_col=0); st.plotly_chart(go.Figure(go.Heatmap(z=j.values, x=j.columns, y=j.index, zmin=0, zmax=1, colorscale="Viridis", text=j.round(2).values, texttemplate="%{text}")).update_layout(height=420, template="plotly_dark", title="Jaccard of flagged hours"), width="stretch")
    st.caption("All numbers are lower bounds: event catalogues are incomplete. 'test' = held-out period.")

with t4:
    fig = go.Figure()
    for t, g in cat.groupby("type"):
        fig.add_trace(go.Scatter(x=g.min_Bz, y=g.dst_min_window, mode="markers", name=t, text=g.id, marker=dict(size=6 + g.duration_h / 4, color=PAL["types"].get(t), opacity=.8)))
    fig.add_hline(y=-50, line=dict(dash="dash", color="grey")); fig.update_layout(template="plotly_dark", height=480, xaxis_title="min Bz in interval (nT)", yaxis_title="min Dst, interval + lag (nT)")
    st.plotly_chart(fig, width="stretch")
    gp = OUT / "geoeff_by_type.csv"
    if gp.exists(): st.dataframe(pd.read_csv(gp).round(2), hide_index=True, width="stretch")

with t5:
    pick = st.selectbox("Interval", cat.sort_values("peak_score_ensemble", ascending=False).id)
    r = cat[cat.id == pick].iloc[0]
    st.markdown(f"**{r.type}** · confidence {r.confidence} · {r.duration_h} h · min Dst **{r.dst_min_window:.0f} nT** ({r.dst_class}) · detected by `{r.detected_by}`")
    st.info(f"Evidence: {r.evidence}" + (f" · top features: {r.top_features}" if "top_features" in cat and pd.notna(r.get("top_features")) else ""))
    st.plotly_chart(figure(r.start - pd.Timedelta(hours=48), r.end + pd.Timedelta(hours=72), True, ["stats", "iforest", "ensemble"] if "ensemble" in DETS else DETS[:3], 700), width="stretch")

with t6:
    mb_p, cv_p = OUT / "budget" / "matched_budget.csv", OUT / "budget" / "curves_test.csv"
    if mb_p.exists() and cv_p.exists():
        mb, cv = pd.read_csv(mb_p), pd.read_csv(cv_p)
        st.caption("Thresholds were chosen on 2010–2016 and frozen; scores are on held-out 2017–2022. Recall is a lower bound (the ICME catalogue is incomplete).")
        fig = go.Figure()
        for det, g in cv.groupby("detector"):
            g = g.sort_values("intervals_per_year")
            fig.add_trace(go.Scatter(x=g.intervals_per_year, y=g.icme_recall, mode="lines", name=det))
        for b in (12, 20, 45):
            fig.add_vline(x=b, line=dict(dash="dash", color="grey"))
        st.plotly_chart(fig.update_layout(template="plotly_dark", height=420, xaxis_title="test intervals / yr", yaxis_title="ICME recall", paper_bgcolor=PAL["bg"], plot_bgcolor=PAL["bg"]), width="stretch")
        st.dataframe(mb.round(3), hide_index=True, width="stretch")
    else:
        st.info("Run `python scripts/budget_compare.py` to generate matched-budget outputs.")

with t7:
    ns_p, ts_p, sm_p = OUT / "null" / "null_samples.csv", OUT / "null" / "null_summary.csv", OUT / "null" / "tagger_null_summary.csv"
    if ns_p.exists() and ts_p.exists():
        ns, summ = pd.read_csv(ns_p), pd.read_csv(ts_p)
        st.caption("We resampled 1,000 random interval sets with the same durations as the catalogue; p = (1 + #{null ≥ obs}) / (1 + B).")
        for _, row in summ[summ.null_model == "year_stratified"].iterrows():
            samp = ns[ns.null_model == "year_stratified"][row.metric]
            fig = go.Figure([go.Histogram(x=samp, nbinsx=30, marker_color="#6EA8FE", opacity=.75)])
            fig.add_vline(x=row.observed, line=dict(color="#EE6A93", width=3))
            fig.update_layout(template="plotly_dark", height=260, margin=dict(l=10, r=10, t=30, b=10),
                              title=f"{row.label}: observed {row.observed:.3f} vs null mean {row.null_mean:.3f} (p={row.p_value:.3f})",
                              paper_bgcolor=PAL["bg"], plot_bgcolor=PAL["bg"], showlegend=False, xaxis_title=row.metric, yaxis_title="count")
            st.plotly_chart(fig, width="stretch")
        if sm_p.exists():
            st.markdown("**Do the labels mean anything?** — share of intervals receiving each type label under the 200 chance resamples:")
            st.dataframe(pd.read_csv(sm_p).round(3), hide_index=True, width="stretch")
    else:
        st.info("Run `python scripts/null_baselines.py` to generate null-baseline outputs.")
