from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from heliowatch.config import load_config  # noqa: E402
from heliowatch.viz import PAL  # noqa: E402

cfg = load_config()
PROC = cfg.path("processed")
FIG = cfg.path("outputs") / "figures"
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(PROC / "omni_clean.parquet")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].hist(df.Np.dropna(), bins=120, log=True); ax[0].set_xlabel("Np [cm$^{-3}$]"); ax[0].set_yscale("log")
ax[1].hist(np.log10(df.Tp.dropna()), bins=120); ax[1].set_xlabel("log10 Tp [K]")
ax[2].hist(df.V.dropna(), bins=120); ax[2].set_xlabel("V [km/s]")
for a in ax: a.set_ylabel("count")
fig.tight_layout(); fig.savefig(FIG / "eda_hist.png", dpi=200); plt.close(fig)

df["year"] = df.index.year
fig, ax = plt.subplots(figsize=(9, 4))
data = [df.loc[df.year == y, "V"].dropna() for y in sorted(df.year.unique())]
ax.boxplot(data, tick_labels=sorted(df.year.unique()), showfliers=False)
ax.set_xlabel("year"); ax.set_ylabel("V [km/s]")
ax.set_title("Yearly Vsw distribution (solar cycle 24 decline -> 25 rise)")
fig.tight_layout(); fig.savefig(FIG / "eda_yearly_V.png", dpi=200); plt.close(fig)

v = df.V.interpolate(limit=6).dropna().to_numpy(dtype=float)
x = v - v.mean()
max_lag = 24 * 80
lags = np.arange(0, max_lag)
ac = np.array([np.dot(x[:-k or None], x[k:]) / np.dot(x, x) for k in lags])
ac = pd.Series(ac, index=lags)
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(ac.index, ac.values); ax.axvline(27 * 24, color="r", ls="--", lw=1, label="27 d")
ax.axvline(13 * 24, color="grey", ls=":", lw=1, label="13.5 d")
ax.set_xlabel("lag [h]"); ax.set_ylabel("autocorrelation")
ax.set_xlim(0, 24 * 80); ax.legend(); ax.set_title("Vsw autocorrelation")
fig.tight_layout(); fig.savefig(FIG / "eda_acf_V.png", dpi=200); plt.close(fig)

cols = ["V", "Np", "Tp", "B", "Bz", "Dst", "Pdyn"]
corr = df[cols].corr()
fig, ax = plt.subplots(figsize=(6.4, 5))
im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right")
ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im); fig.tight_layout(); fig.savefig(FIG / "eda_corr.png", dpi=200); plt.close(fig)

for w in cfg.get("sanity_windows", []):
    d = df.loc[w["start"]:w["end"]]
    fig, ax = plt.subplots(5, 1, figsize=(11, 8), sharex=True)
    for a, (c, lab) in zip(ax, [("V", "Vsw [km/s]"), ("Np", "Np [cm$^{-3}$]"), ("B", "|B| [nT]"), ("Bz", "Bz GSM [nT]"), ("Dst", "Dst [nT]")]):
        a.plot(d.index, d[c], color=PAL[c], lw=1); a.set_ylabel(lab)
        if c == "Dst":
            a.axhline(-100, color="grey", ls="--", lw=.8); a.axhline(-50, color="grey", ls=":", lw=.8)
    ax[0].set_title(f"{w['name']}  {w['start']}..{w['end']}   min Dst = {d.Dst.min():.0f} nT")
    fig.tight_layout(); fig.savefig(FIG / f"eda_{w['name']}.png", dpi=200); plt.close(fig)
    print(w["name"], "min Dst", d.Dst.min())

print("EDA figures ->", FIG)
