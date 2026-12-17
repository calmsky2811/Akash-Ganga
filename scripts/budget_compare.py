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
from heliowatch.data import events  # noqa: E402
from heliowatch import evaluate as ev  # noqa: E402
from heliowatch.intervals import flags_to_intervals  # noqa: E402
from heliowatch.utils import in_range  # noqa: E402

cfg = load_config()
OUT = cfg.path("outputs") / "budget"
FIG = cfg.path("outputs") / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(cfg.path("processed") / "omni_clean.parquet")
res = pd.read_parquet(cfg.path("outputs") / "flags.parquet")
icme = events.load_icme(cfg.path("external") / cfg.events["icme_csv"])

curves_tr, curves_te = ev.budget_curves(df, res, icme, cfg)
curves_tr.to_csv(OUT / "curves_train.csv", index=False)
curves_te.to_csv(OUT / "curves_test.csv", index=False)

mb = ev.matched_budget(curves_tr, curves_te, budgets=(12, 20, 45))
mb.to_csv(OUT / "matched_budget.csv", index=False)
print("=== MATCHED BUDGET (TEST, FROZEN FROM TRAIN) ===")
print(mb[["detector", "target_budget", "reachable", "max_reachable_train", "train_int_yr", "test_int_yr", "icme_recall", "recall_lo", "recall_hi", "prec_any", "intense_recall"]].round(3).to_string(index=False))

m_te = np.asarray(in_range(df.index, cfg.split["test"]))
d_te, r_te = df[m_te], res[m_te]
ic_te = icme[np.asarray(in_range(pd.DatetimeIndex(icme.icme_start), cfg.split["test"]))]
iv_st = flags_to_intervals(r_te["flag_stats"], cfg.intervals["max_gap_h"], cfg.intervals["min_len_h"])
st_te = flags_to_intervals(d_te.Dst <= cfg.geomag["classes"]["intense"], max_gap_h=6, min_len_h=1)
lag = pd.Timedelta(hours=cfg.evaluate["dst_lag_h"])
st_hit = ev.overlap_hits(st_te.start, st_te.end, iv_st.assign(end=iv_st["end"] + lag), 0)
m_test_csv = pd.read_csv(cfg.path("outputs") / "metrics_test.csv", index_col=0).loc["stats"]
print(f"\nRule-augmented stats (test): {m_test_csv['intervals_per_year']:.1f} int/yr, recall={m_test_csv['icme_recall']:.3f} [{m_test_csv['recall_lo']:.3f}, {m_test_csv['recall_hi']:.3f}], prec_any={m_test_csv['prec_any']:.3f}, intense_recall={st_hit.mean():.3f} ({int(st_hit.sum())}/{len(st_hit)})")

PAL = {
    "ensemble": "#000000",
    "mcd": "#0072B2",
    "lof": "#009E73",
    "iforest": "#E69F00",
    "ae": "#CC79A7",
    "stats": "#D55E00",
}
LABELS = {
    "ensemble": "Ensemble (vote score)",
    "mcd": "MCD",
    "lof": "LOF",
    "iforest": "Isolation Forest",
    "ae": "Autoencoder",
    "stats": "Stats (k-th |z| only)",
}

fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=200)
for det in ["stats", *cfg.ml["models"], "ensemble"]:
    g = curves_te[curves_te["detector"] == det].sort_values("intervals_per_year")
    lw = 2.4 if det == "ensemble" else 1.7
    ax.plot(g["intervals_per_year"], g["icme_recall"], label=LABELS[det], color=PAL[det], lw=lw)
    if det in ("ensemble", "mcd", "stats"):
        ax.fill_between(g["intervals_per_year"], g["recall_lo"], g["recall_hi"], color=PAL[det], alpha=0.10)

ax.scatter([m_test_csv["intervals_per_year"]], [m_test_csv["icme_recall"]], marker="*", s=160,
           color="#D55E00", edgecolor="k", zorder=6, label="Stats (with jump + Bz rules)")

for b in (12, 20, 45):
    ax.axvline(b, color="#666666", ls="--", lw=1.0, alpha=0.75)
    ax.text(b + 0.6, 0.04, f"{b}/yr", fontsize=8.5, color="#444444", rotation=90, va="bottom")

ax.set_xlim(0, 65)
ax.set_ylim(0, 0.92)
ax.set_xlabel("Test alarm rate (intervals / year)")
ax.set_ylabel("Test ICME recall (lower bound, ±12 h pad)")
ax.set_title("Matched-alarm-budget comparison on held-out test period (2017–2022)")
ax.grid(alpha=0.25, lw=0.6)
ax.legend(loc="lower right", fontsize=8.5, frameon=True, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "budget_curves.png", dpi=200)
plt.close(fig)
print("wrote", FIG / "budget_curves.png")
