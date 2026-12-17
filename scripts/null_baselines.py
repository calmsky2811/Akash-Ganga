from __future__ import annotations
import sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from heliowatch.config import load_config  # noqa: E402
from heliowatch.data import events  # noqa: E402
from heliowatch import evaluate as ev, nulls  # noqa: E402

t0 = time.time()
cfg = load_config()
OUT = cfg.path("outputs") / "null"
FIG = cfg.path("outputs") / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(cfg.path("processed") / "omni_clean.parquet")
cat = pd.read_csv(cfg.path("outputs") / "catalogue.csv", parse_dates=["start", "end", "dst_min_time"])
icme = events.load_icme(cfg.path("external") / cfg.events["icme_csv"])

ic_win = icme[(icme.icme_end >= df.index.min()) & (icme.icme_start <= df.index.max())]
obs_icme_ov = ev.overlap_hits(cat.start, cat.end, ic_win.rename(columns={"icme_start": "start", "icme_end": "end"})[["start", "end"]], cfg.evaluate["pad_h"])
obs_recur = nulls.recurrence_27d_mask(cat.start.to_numpy("datetime64[ns]"), cfg.classify["recur_days"], cfg.classify["recur_tol_days"])
obs = dict(
    geoeff_rate=float(cat["geoeffective"].mean()),
    intense_rate=float((cat["dst_min_window"] <= cfg.geomag["classes"]["intense"]).mean()),
    recur_27d_rate=float(obs_recur.mean()),
    icme_overlap_rate=float(obs_icme_ov.mean()),
)
print("Observed:", {k: round(v, 4) for k, v in obs.items()})
for t in ["HSS", "SIR/CIR", "ICME (shock-driven)", "ICME"]:
    m = cat["type"] == t
    if m.any():
        print(f"  Observed 27d recurrence ({t:20s}, n={int(m.sum()):3d}): {obs_recur[m].mean():.3f}")

B = 1000
s_u, fb_u = nulls.sample_null_sets(df.index, cat, mode="uniform", n_boot=B, seed=42)
s_y, fb_y = nulls.sample_null_sets(df.index, cat, mode="year", n_boot=B, seed=43)
print(f"Sampled Null U (fallbacks={fb_u}) and Null Y (fallbacks={fb_y}) in {time.time() - t0:.1f}s")

df_u = nulls.evaluate_null_samples(df, ic_win, s_u, cfg).assign(null_model="uniform")
df_y = nulls.evaluate_null_samples(df, ic_win, s_y, cfg).assign(null_model="year_stratified")
samples_df = pd.concat([df_u, df_y], ignore_index=True)
samples_df.to_csv(OUT / "null_samples.csv", index=False)

metrics = [
    ("geoeff_rate", "Geoeffective rate (Dst <= -50 nT)"),
    ("intense_rate", "Intense storm rate (Dst <= -100 nT)"),
    ("recur_27d_rate", "27-day recurrence rate"),
    ("icme_overlap_rate", "RC ICME overlap (precision proxy)"),
]
sum_rows = []
for nm, ndf in [("uniform", df_u), ("year_stratified", df_y)]:
    for col, label in metrics:
        vals = ndf[col].to_numpy()
        ob = obs[col]
        mu = float(np.mean(vals))
        lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        p = nulls.empirical_p(vals, ob)
        sum_rows.append(dict(null_model=nm, metric=col, label=label, observed=ob,
                             null_mean=mu, band_lo=lo, band_hi=hi, effect=ob - mu, p_value=p))
sum_df = pd.DataFrame(sum_rows)
sum_df.to_csv(OUT / "null_summary.csv", index=False)
print("\n=== NULL SUMMARY ===")
print(sum_df[["null_model", "metric", "observed", "null_mean", "band_lo", "band_hi", "effect", "p_value"]].round(4).to_string(index=False))

print("\nRunning tagger null (200 Null Y sets)...", flush=True)
t_tag = nulls.tagger_null(df, s_y, cfg, n_tagger=200)
obs_types = cat["type"].value_counts(normalize=True).to_dict()
tag_rows = []
for t in sorted(set(obs_types) | set(t_tag.columns) - {"sample"}):
    vals = t_tag[t].to_numpy() if t in t_tag else np.zeros(len(t_tag))
    ob = obs_types.get(t, 0.0)
    tag_rows.append(dict(type=t, observed_frac=ob, null_mean_frac=float(vals.mean()),
                         null_lo=float(np.percentile(vals, 2.5)), null_hi=float(np.percentile(vals, 97.5)),
                         p_value=nulls.empirical_p(vals, ob)))
tag_sum = pd.DataFrame(tag_rows)
tag_sum.to_csv(OUT / "tagger_null_summary.csv", index=False)
print("=== TAGGER NULL (200 Null Y sets) ===")
print(tag_sum.round(4).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=200)
for ax, (col, title) in zip(axes.flat, metrics):
    vy = df_y[col].to_numpy()
    vu = df_u[col].to_numpy()
    ob = obs[col]
    row_y = sum_df[(sum_df.null_model == "year_stratified") & (sum_df.metric == col)].iloc[0]
    ax.hist(vy, bins=25, color="#0072B2", alpha=0.55, density=True, label="Null Y (year-stratified)")
    ax.hist(vu, bins=25, histtype="step", color="#E69F00", lw=1.6, density=True, label="Null U (uniform)")
    ax.axvspan(row_y["band_lo"], row_y["band_hi"], color="#0072B2", alpha=0.14, label="Null Y 95% band")
    ax.axvline(ob, color="#D55E00", lw=2.2, ls="-", label=f"Observed ({ob:.3f}, p={row_y['p_value']:.4f})")
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("rate / fraction")
    ax.set_ylabel("density")
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(alpha=0.2, lw=0.5)

fig.suptitle("Null baselines vs observed 346-interval catalogue (B = 1,000)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "null_baselines.png", dpi=200)
plt.close(fig)
print(f"Done in {time.time() - t0:.1f}s -> {FIG / 'null_baselines.png'}")
