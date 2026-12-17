from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from heliowatch.config import load_config  # noqa: E402
from heliowatch.data import events  # noqa: E402
from heliowatch.detectors import ml as ml_det  # noqa: E402
from heliowatch import evaluate as ev  # noqa: E402
from heliowatch.intervals import flags_to_intervals  # noqa: E402
from heliowatch.utils import in_range  # noqa: E402
from heliowatch.viz import case_plot  # noqa: E402

cfg = load_config()
OUT = cfg.path("outputs")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(OUT / "tuning").mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(cfg.path("processed") / "omni_clean.parquet")
res = pd.read_parquet(OUT / "flags.parquet")
icme = events.load_icme(cfg.path("external") / cfg.events["icme_csv"])
names = ["stats", *cfg.ml["models"], "ensemble"]
pad = cfg.evaluate["pad_h"]

years = sorted(df.index.year.unique())
rows = []
for y in years:
    sl = (df.index.year == y)
    ivc = cfg.intervals
    icy = icme[(icme.icme_start < pd.Timestamp(y, 12, 31, 23)) & (icme.icme_end >= pd.Timestamp(y, 1, 1))]
    for n in names:
        iv = flags_to_intervals(res.loc[sl, f"flag_{n}"], ivc["max_gap_h"], ivc["min_len_h"])
        r = dict(year=y, detector=n, n_intervals=len(iv))
        if len(icy):
            r["icme_recall"] = float(ev.overlap_hits(icy.icme_start, icy.icme_end, iv[["start", "end"]], pad).mean())
            r["n_icme"] = len(icy)
        if len(iv):
            sup_near = ev.overlap_hits(iv.start, iv.end,
                                       icy.rename(columns={"icme_start": "start", "icme_end": "end"})[["start", "end"]], pad) \
                if len(icy) else np.zeros(len(iv), bool)
            r["prec_icme"] = float(sup_near.mean())
        rows.append(r)
per_year = pd.DataFrame(rows)
per_year.to_csv(OUT / "tuning" / "per_year_stability.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 4))
for n in names:
    g = per_year[per_year.detector == n].dropna(subset=["icme_recall"])
    ax.plot(g.year, g.icme_recall, marker="o", ms=3, label=n)
ax.set_xlabel("year"); ax.set_ylabel("ICME recall (lower bound)"); ax.legend(fontsize=8)
ax.set_title("Per-year ICME recall stability"); fig.tight_layout()
fig.savefig(FIG / "per_year_recall.png", dpi=200); plt.close(fig)


def features_variant(kind, frame=df):
    cols = ["V", "logNp", "logTp", "B", "Bz"]
    X = frame[cols].copy()
    if kind == "full":
        w = cfg.ml["rolling_h"]
        for c in cols:
            X[f"{c}_std"] = frame[c].rolling(w, center=True, min_periods=2).std()
            X[f"{c}_d1"] = frame[c].diff().abs()
    return X


def run_ablation(frame=df, mask_test=False):
    f_use = frame.copy()
    train_mask = np.asarray(in_range(f_use.index, cfg.split["train"]))
    test_mask = np.asarray(in_range(f_use.index, cfg.split["test"]))
    if mask_test:
        for c in ["V", "Np", "Tp", "B", "Bz", "Dst", "Pdyn", "logNp", "logTp", "Tex", "Tp_ratio", "VBs"]:
            f_use.loc[test_mask, c] = np.nan
    abl_rows = []
    for kind in ("level", "full"):
        X = features_variant(kind, f_use)
        valid = X.notna().all(axis=1).to_numpy()
        train = valid & train_mask
        scaler = RobustScaler().fit(X[train])
        Xs = scaler.transform(X[valid])
        pos = np.flatnonzero(valid)
        train_local = np.flatnonzero(train[valid])
        rng = np.random.default_rng(cfg.ml["seed"])
        for name in cfg.ml["models"]:
            cap = cfg.ml.get(name, {}).get("fit_subsample", len(train_local)) if name != "iforest" else len(train_local)
            fit_idx = rng.choice(train_local, size=min(cap, len(train_local)), replace=False)
            s = np.full(len(f_use), np.nan)
            s[pos] = ml_det._score(name, cfg.ml, Xs, fit_idx, cfg.ml["seed"])
            s = pd.Series(s, index=f_use.index)
            thr = np.nanquantile(s[train_mask], 1 - cfg.ml["contamination"])
            periods = (("train", train_mask),) if mask_test else (("train", train_mask), ("test", test_mask))
            for period, mask in periods:
                str_ = s[mask]
                flag = pd.Series(np.nan_to_num(s.to_numpy(), nan=-np.inf) > thr, index=f_use.index)
                iv = flags_to_intervals(flag[mask], cfg.intervals["max_gap_h"], cfg.intervals["min_len_h"])
                icy = icme[np.asarray(in_range(pd.DatetimeIndex(icme.icme_start), cfg.split[period]))]
                dper = f_use[mask]
                r = dict(features=kind, model=name, period=period, n_intervals=len(iv),
                         flagged_frac=float(flag[mask].mean()))
                if len(iv) and len(icy):
                    r["icme_recall"] = float(ev.overlap_hits(icy.icme_start, icy.icme_end, iv[["start", "end"]], pad).mean())
                y = ev.hour_labels(dper.index, icy)
                ok = str_.notna()
                if y[ok].nunique() == 2:
                    from sklearn.metrics import roc_auc_score, average_precision_score
                    r["roc_auc"] = float(roc_auc_score(y[ok], str_[ok]))
                    r["pr_auc"] = float(average_precision_score(y[ok], str_[ok]))
                abl_rows.append(r)
            print(kind, name, "done", flush=True)
    return pd.DataFrame(abl_rows)


abl = run_ablation(df, mask_test=False)
abl.to_csv(OUT / "tuning" / "ablation_features.csv", index=False)
print(abl.to_string())

empty_cat = pd.DataFrame(columns=["type"])
plots = []
stats_only = res.flag_stats & ~res[[f"flag_{m}" for m in cfg.ml["models"]]].any(axis=1)
ml_only = ~res.flag_stats & res[[f"flag_{m}" for m in cfg.ml["models"]]].sum(axis=1) >= 2
for tag, mask in (("stats_only", stats_only), ("ml_consensus_only", ml_only)):
    cand = res[mask].score_ensemble.dropna().sort_values(ascending=False)
    taken = 0
    last = None
    for t in cand.index:
        if last is not None and abs((t - last).total_seconds()) < 7 * 24 * 3600:
            continue
        s, e = t - pd.Timedelta(hours=24), t + pd.Timedelta(hours=36)
        p = FIG / f"disagree_{tag}_{t:%Y%m%d%H}.png"
        case_plot(df, res, empty_cat, s, e, p, f"{tag} @ {t}  score_ens={cand[t]:.2f}")
        plots.append(str(p.name))
        last = t
        taken += 1
        if taken >= 3:
            break
print("disagreement plots:", plots)
