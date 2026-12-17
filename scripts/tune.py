from __future__ import annotations
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from heliowatch.config import load_config  # noqa: E402
from heliowatch.data import events  # noqa: E402
from heliowatch.features import rolling_robust_z  # noqa: E402
from heliowatch.utils import in_range  # noqa: E402
from heliowatch.detectors import ml as ml_det  # noqa: E402
from heliowatch import evaluate as ev  # noqa: E402
from heliowatch.intervals import flags_to_intervals  # noqa: E402

cfg = load_config()
OUT = cfg.path("outputs") / "tuning"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(cfg.path("processed") / "omni_clean.parquet")
icme = events.load_icme(cfg.path("external") / cfg.events["icme_csv"])
train_mask = np.asarray(in_range(df.index, cfg.split["train"]))
dtr = df[train_mask]
ic_tr = icme[np.asarray(in_range(pd.DatetimeIndex(icme.icme_start), cfg.split["train"]))]
yrs = len(dtr) / 8766.0
p = cfg.stats
ivc = cfg.intervals
pad = cfg.evaluate["pad_h"]


def eval_flag(flag_full, jump_train, score_train=None):
    flag_tr = flag_full[train_mask].fillna(False).astype(bool)
    iv = flags_to_intervals(flag_tr, ivc["max_gap_h"], ivc["min_len_h"])
    r = dict(n_intervals=len(iv), intervals_per_year=len(iv) / yrs,
             flagged_frac=float(flag_tr.mean()))
    if len(ic_tr):
        r["icme_recall"] = float(ev.overlap_hits(ic_tr.icme_start, ic_tr.icme_end, iv[["start", "end"]], pad).mean())
        r["n_icme"] = len(ic_tr)
    if len(iv):
        resj = pd.DataFrame({"flag_jump": jump_train}, index=dtr.index)
        sup = ev.interval_support(iv, dtr, resj, ic_tr, cfg)
        r["prec_any"] = float(sup.any(axis=1).mean())
        r["prec_icme"] = float(sup.near_icme.mean())
        r["prec_dst"] = float(sup.dst_storm.mean())
    if score_train is not None:
        y = ev.hour_labels(dtr.index, ic_tr)
        ok = score_train.notna()
        if y[ok].nunique() == 2:
            from sklearn.metrics import roc_auc_score, average_precision_score
            r["roc_auc"] = float(roc_auc_score(y[ok], score_train[ok]))
            r["pr_auc"] = float(average_precision_score(y[ok], score_train[ok]))
    return r


rows = []
for w in [7 * 24, 14 * 24, 27 * 24, 54 * 24]:
    t0 = time.time()
    zcols = {v: rolling_robust_z(df[v], w, p["center"]) for v in p["params"]}
    jcols = {v: rolling_robust_z(df[v].diff(), w, p["center"]) for v in p["jump_params"]}
    az = pd.DataFrame({v: zcols[v].abs() for v in p["params"]}).to_numpy()
    valid = ~np.isnan(az)
    srt = -np.sort(-np.where(valid, az, -1.0), axis=1)
    nvalid = valid.sum(1)
    jump = (pd.DataFrame(jcols).abs() > p["jump_z_thr"]).sum(axis=1) >= 2
    bz = df["Bz"] < p["bz_south_nT"]
    jump_tr = jump[train_mask].to_numpy()
    for k in (1, 2, 3):
        score = pd.Series(np.where(nvalid >= k, srt[:, k - 1], np.nan), index=df.index)
        score_tr = score[train_mask]
        for z in cfg.evaluate["sweep_z"]:
            flag = score > z
            if p["use_jump"]:
                flag = flag | jump
            if p["use_bz_rule"]:
                flag = flag | bz
            r = eval_flag(flag, jump_tr, score_tr)
            rows.append(dict(window_d=w // 24, k_params=k, z_thr=z, **r))
    print(f"stats window {w//24}d done in {time.time()-t0:.0f}s", flush=True)

pd.DataFrame(rows).to_csv(OUT / "stats_sweep.csv", index=False)
print("stats sweep done")

m = cfg.ml
X = ml_det.build_features(df, cfg)
valid = X.notna().all(axis=1).to_numpy()
train = valid & train_mask
scaler = RobustScaler().fit(X[train])
Xs = scaler.transform(X[valid])
pos = np.flatnonzero(valid)
train_local = np.flatnonzero(train[valid])
rng = np.random.default_rng(m["seed"])


def ml_scores(name, mcfg=None):
    mcfg = mcfg or m
    cap = mcfg.get(name, {}).get("fit_subsample", len(train_local)) if name != "iforest" else len(train_local)
    fit_idx = rng.choice(train_local, size=min(cap, len(train_local)), replace=False)
    s = np.full(len(df), np.nan)
    s[pos] = ml_det._score(name, mcfg, Xs, fit_idx, m["seed"])
    return pd.Series(s, index=df.index)


ml_rows = []
base_models = list(m["models"])
scores_default = {}
for name in base_models:
    t0 = time.time()
    scores_default[name] = ml_scores(name)
    print(f"scored {name} in {time.time()-t0:.0f}s", flush=True)
for name, s in scores_default.items():
    str_ = s[train_mask]
    for c in (0.01, 0.02, 0.03, 0.05):
        thr = np.nanquantile(str_, 1 - c)
        flag = (np.nan_to_num(s.to_numpy(), nan=-np.inf) > thr)
        flag = pd.Series(flag, index=df.index)
        jump_tr = np.zeros(len(dtr), bool)
        r = eval_flag(flag, jump_tr, str_)
        ml_rows.append(dict(model=name, param="contamination", value=c, **r))

for k in (50, 200, 500, 1000):
    t0 = time.time()
    mm = copy.deepcopy(m)
    mm["lof"]["n_neighbors"] = k
    s = ml_scores("lof", mm)
    str_ = s[train_mask]
    for c in (0.01, 0.02, 0.03, 0.05):
        thr = np.nanquantile(str_, 1 - c)
        flag = pd.Series(np.nan_to_num(s.to_numpy(), nan=-np.inf) > thr, index=df.index)
        r = eval_flag(flag, np.zeros(len(dtr), bool), str_)
        ml_rows.append(dict(model="lof", param="n_neighbors", value=k, contamination=c, **r))
    print(f"lof k={k} in {time.time()-t0:.0f}s", flush=True)

for ne in (100, 300, 600):
    t0 = time.time()
    mm = copy.deepcopy(m)
    mm["iforest"]["n_estimators"] = ne
    s = ml_scores("iforest", mm)
    str_ = s[train_mask]
    for c in (0.01, 0.02, 0.03, 0.05):
        thr = np.nanquantile(str_, 1 - c)
        flag = pd.Series(np.nan_to_num(s.to_numpy(), nan=-np.inf) > thr, index=df.index)
        r = eval_flag(flag, np.zeros(len(dtr), bool), str_)
        ml_rows.append(dict(model="iforest", param="n_estimators", value=ne, contamination=c, **r))
    print(f"iforest n={ne} in {time.time()-t0:.0f}s", flush=True)

pd.DataFrame(ml_rows).to_csv(OUT / "ml_sweep.csv", index=False)
print("ml sweep done")
