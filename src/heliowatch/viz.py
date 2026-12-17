from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PAL = {"V": "#F5B53D", "Np": "#3CCDB7", "B": "#6EA8FE", "Bz": "#EE6A93", "Dst": "#E6EDF6"}


def case_plot(df, res, cat, start, end, path, title=""):
    d = df.loc[start:end]; fig, ax = plt.subplots(5, 1, figsize=(11, 8), sharex=True)
    for a, (c, lab) in zip(ax, [("V", "Vsw [km/s]"), ("Np", "Np [cm$^{-3}$]"), ("B", "|B| [nT]"), ("Bz", "Bz GSM [nT]"), ("Dst", "Dst [nT]")]):
        a.plot(d.index, d[c], color=PAL[c], lw=1); a.set_ylabel(lab)
        if "flag_ensemble" in res:
            f = res.loc[d.index, "flag_ensemble"]
            a.fill_between(d.index, *a.get_ylim(), where=f.to_numpy(), color="#EE6A93", alpha=.18, lw=0)
    ax[-1].axhline(-50, color="grey", ls="--", lw=.8)
    ax[0].set_title(title); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
TYPE_COLORS = {"ICME": "#EE6A93", "ICME (shock-driven)": "#FF8FB1", "HSS": "#F5B53D", "SIR/CIR": "#3CCDB7",
               "Shock (isolated)": "#6EA8FE", "Shock": "#6EA8FE", "Unclassified": "#97A6BB"}


def metrics_plot(metrics: pd.DataFrame, path):
    cols = [c for c in ["icme_recall", "prec_any", "pr_auc"] if c in metrics]
    ax = metrics[cols].plot.bar(figsize=(8, 4), color=OKABE_ITO[: len(metrics)]); ax.set_ylabel("score"); ax.set_title("Detector comparison (lower bounds)")
    ax.figure.tight_layout(); ax.figure.savefig(path, dpi=200); plt.close(ax.figure)


def heatmap(m: pd.DataFrame, path, title="Jaccard of flagged hours"):
    fig, ax = plt.subplots(figsize=(5, 4.2)); im = ax.imshow(m.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(m))); ax.set_xticklabels(m.columns, rotation=45, ha="right"); ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index)
    for i in range(len(m)):
        for j in range(len(m)): ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_title(title); fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def geoeff_plot(cat, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for t, g in cat.groupby("type"): ax.scatter(g.min_Bz, g.dst_min_window, s=20 + g.duration_h, alpha=.7, label=t, color=TYPE_COLORS.get(t, "#97A6BB"))
    ax.axhline(-50, color="grey", ls="--"); ax.set_xlabel("min Bz in interval [nT]"); ax.set_ylabel("min Dst (interval + lag) [nT]")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
