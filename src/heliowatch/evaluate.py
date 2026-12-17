from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from .intervals import flags_to_intervals
from .utils import in_range


def _a(x): return pd.DatetimeIndex(x).values.astype("datetime64[ns]")


def overlap_hits(a_start, a_end, b: pd.DataFrame, pad_h: float) -> np.ndarray:
    if len(a_start) == 0: return np.zeros(0, bool)
    if len(b) == 0: return np.zeros(len(a_start), bool)
    pad = np.timedelta64(int(pad_h), "h")
    return ((_a(b.start)[None, :] <= _a(a_end)[:, None] + pad) & (_a(b.end)[None, :] >= _a(a_start)[:, None] - pad)).any(axis=1)


def _icme_iv(icme): return icme.rename(columns={"icme_start": "start", "icme_end": "end"})[["start", "end"]]


def hour_labels(index, icme) -> pd.Series:
    y = pd.Series(False, index=index)
    for s, e in zip(icme.icme_start, icme.icme_end): y.loc[s:e] = True
    return y


def interval_support(iv, df, res, icme, cfg) -> pd.DataFrame:
    e = cfg.evaluate; lag = pd.Timedelta(hours=e["dst_lag_h"])
    sup = pd.DataFrame(index=iv.index)
    sup["near_icme"] = overlap_hits(iv.start, iv.end, _icme_iv(icme), e["pad_h"])
    sup["dst_storm"] = [df.Dst.loc[s:en + lag].min() <= e["dst_storm_nT"] for s, en in zip(iv.start, iv.end)]
    sup["has_jump"] = [bool(res["flag_jump"].loc[s:en].any()) for s, en in zip(iv.start, iv.end)]
    return sup


def evaluate_detectors(df, res, icme, cfg, period=None, names=None) -> pd.DataFrame:
    names = names or ["stats", *cfg.ml["models"], "ensemble"]
    m = np.asarray(in_range(df.index, period)) if period else np.ones(len(df), bool)
    d, r = df[m], res[m]
    ic = icme[np.asarray(in_range(pd.DatetimeIndex(icme.icme_start), period))] if (period and len(icme)) else icme
    if period is None and len(ic):
        ic = ic[(ic.icme_end >= d.index.min()) & (ic.icme_start <= d.index.max())]
    y = hour_labels(d.index, ic); yrs = max(len(d) / 8766.0, 1e-9); iv_cfg = cfg.intervals
    rng = np.random.default_rng(0); rows = []
    for n in names:
        iv = flags_to_intervals(r[f"flag_{n}"], iv_cfg["max_gap_h"], iv_cfg["min_len_h"])
        row = dict(detector=n, n_intervals=len(iv), intervals_per_year=len(iv) / yrs, flagged_frac=float(r[f"flag_{n}"].mean()))
        if len(ic):
            hit = overlap_hits(ic.icme_start, ic.icme_end, iv, cfg.evaluate["pad_h"])
            bs = rng.choice(hit, size=(cfg.evaluate["bootstrap"], len(hit))).mean(1)
            row.update(icme_recall=hit.mean(), recall_lo=np.percentile(bs, 2.5), recall_hi=np.percentile(bs, 97.5), n_icme=len(ic))
        if len(iv):
            sup = interval_support(iv, d, r, ic, cfg)
            row.update(prec_icme=sup.near_icme.mean(), prec_dst=sup.dst_storm.mean(), prec_any=sup.any(axis=1).mean())
        s = r[f"score_{n}"]; ok = s.notna()
        if y[ok].nunique() == 2:
            row.update(roc_auc=roc_auc_score(y[ok], s[ok]), pr_auc=average_precision_score(y[ok], s[ok]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("detector")


def _eval_threshold_set(d, r, ic, storm_iv, thr_list, det_name, cfg, seed=0):
    ivc = cfg.intervals
    pad = cfg.evaluate["pad_h"]
    lag = pd.Timedelta(hours=cfg.evaluate["dst_lag_h"])
    yrs = max(len(d) / 8766.0, 1e-9)
    s_arr = r[f"score_{det_name}"].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for q, thr in thr_list:
        f = pd.Series(np.nan_to_num(s_arr, nan=-np.inf) > thr, index=d.index)
        iv = flags_to_intervals(f, ivc["max_gap_h"], ivc["min_len_h"])
        row = dict(detector=det_name, train_quantile=float(q), threshold=float(thr),
                   n_intervals=len(iv), intervals_per_year=len(iv) / yrs, flagged_frac=float(f.mean()))
        if len(ic):
            hit = overlap_hits(ic.icme_start, ic.icme_end, iv, pad)
            bs = rng.choice(hit, size=(cfg.evaluate["bootstrap"], len(hit))).mean(1)
            row.update(icme_recall=float(hit.mean()), recall_lo=float(np.percentile(bs, 2.5)),
                       recall_hi=float(np.percentile(bs, 97.5)), n_icme=len(ic))
        else:
            row.update(icme_recall=np.nan, recall_lo=np.nan, recall_hi=np.nan, n_icme=0)
        if len(iv):
            sup = interval_support(iv, d, r, ic, cfg)
            row.update(prec_icme=float(sup.near_icme.mean()), prec_dst=float(sup.dst_storm.mean()),
                       prec_any=float(sup.any(axis=1).mean()))
        else:
            row.update(prec_icme=np.nan, prec_dst=np.nan, prec_any=np.nan)
        if len(storm_iv):
            iv_lag = iv.assign(end=iv["end"] + lag) if len(iv) else iv
            st_hit = overlap_hits(storm_iv.start, storm_iv.end, iv_lag, 0)
            row.update(intense_recall=float(st_hit.mean()), n_intense=len(storm_iv))
        else:
            row.update(intense_recall=np.nan, n_intense=0)
        rows.append(row)
    return rows


def budget_curves(df, res, icme, cfg, quantiles=None, names=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = names or ["stats", *cfg.ml["models"], "ensemble"]
    if quantiles is None:
        quantiles = np.concatenate([np.linspace(0.80, 0.95, 20, endpoint=False), np.linspace(0.95, 0.998, 40)])
    m_tr = np.asarray(in_range(df.index, cfg.split["train"]))
    m_te = np.asarray(in_range(df.index, cfg.split["test"]))
    d_tr, r_tr = df[m_tr], res[m_tr]
    d_te, r_te = df[m_te], res[m_te]
    ic_tr = icme[np.asarray(in_range(pd.DatetimeIndex(icme.icme_start), cfg.split["train"]))] if len(icme) else icme
    ic_te = icme[np.asarray(in_range(pd.DatetimeIndex(icme.icme_start), cfg.split["test"]))] if len(icme) else icme
    st_tr = flags_to_intervals(d_tr.Dst <= cfg.geomag["classes"]["intense"], max_gap_h=6, min_len_h=1)
    st_te = flags_to_intervals(d_te.Dst <= cfg.geomag["classes"]["intense"], max_gap_h=6, min_len_h=1)
    tr_rows, te_rows = [], []
    for n in names:
        s_tr = r_tr[f"score_{n}"].dropna().to_numpy()
        thrs = [(float(q), float(np.quantile(s_tr, q))) for q in quantiles]
        tr_rows.extend(_eval_threshold_set(d_tr, r_tr, ic_tr, st_tr, thrs, n, cfg, seed=0))
        te_rows.extend(_eval_threshold_set(d_te, r_te, ic_te, st_te, thrs, n, cfg, seed=0))
    return pd.DataFrame(tr_rows), pd.DataFrame(te_rows)


def matched_budget(curves_train: pd.DataFrame, curves_test: pd.DataFrame, budgets=(12, 20, 45), tol_frac: float = 0.25) -> pd.DataFrame:
    rows = []
    for det in curves_train["detector"].unique():
        gtr = curves_train[curves_train["detector"] == det].reset_index(drop=True)
        gte = curves_test[curves_test["detector"] == det].reset_index(drop=True)
        max_tr = float(gtr["intervals_per_year"].max())
        min_tr = float(gtr["intervals_per_year"].min())
        for b in budgets:
            idx = int((gtr["intervals_per_year"] - b).abs().idxmin())
            tr_row, te_row = gtr.loc[idx], gte.loc[idx]
            reachable = (min_tr - b <= b * tol_frac) and (b - max_tr <= b * tol_frac)
            rows.append(dict(
                detector=det, target_budget=b, reachable=bool(reachable),
                max_reachable_train=round(max_tr, 1),
                train_quantile=float(tr_row["train_quantile"]), threshold=float(tr_row["threshold"]),
                train_int_yr=float(tr_row["intervals_per_year"]),
                test_int_yr=float(te_row["intervals_per_year"]) if reachable else np.nan,
                test_flagged_frac=float(te_row["flagged_frac"]) if reachable else np.nan,
                icme_recall=float(te_row["icme_recall"]) if reachable else np.nan,
                recall_lo=float(te_row["recall_lo"]) if reachable else np.nan,
                recall_hi=float(te_row["recall_hi"]) if reachable else np.nan,
                prec_any=float(te_row["prec_any"]) if reachable else np.nan,
                intense_recall=float(te_row["intense_recall"]) if reachable else np.nan,
                n_intense=int(te_row["n_intense"]),
            ))
    return pd.DataFrame(rows)


def jaccard_matrix(res: pd.DataFrame, names) -> pd.DataFrame:
    F = {n: res[f"flag_{n}"].to_numpy(bool) for n in names}
    return pd.DataFrame([[(F[a] & F[b]).sum() / max((F[a] | F[b]).sum(), 1) for b in names] for a in names], index=names, columns=names)


def threshold_sweep(df, res, icme, cfg) -> pd.DataFrame:
    p, iv_cfg, rows = cfg.stats, cfg.intervals, []
    for z in cfg.evaluate["sweep_z"]:
        f = res["score_stats"] > z
        if p["use_jump"]: f |= res["flag_jump"]
        if p["use_bz_rule"]: f |= res["flag_bz_south"]
        iv = flags_to_intervals(f, iv_cfg["max_gap_h"], iv_cfg["min_len_h"])
        row = dict(z_thr=z, n_intervals=len(iv), flagged_frac=float(f.mean()))
        if len(icme): row["icme_recall"] = overlap_hits(icme.icme_start, icme.icme_end, iv, cfg.evaluate["pad_h"]).mean()
        if len(iv): row["prec_any"] = interval_support(iv, df, res, icme, cfg).any(axis=1).mean()
        rows.append(row)
    return pd.DataFrame(rows)
