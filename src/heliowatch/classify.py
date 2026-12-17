from __future__ import annotations
import numpy as np
import pandas as pd

H = pd.Timedelta(hours=1)


def _idxmax(s):
    s = s.dropna()
    return s.idxmax() if len(s) else pd.NaT


def interval_features(df, bg, r) -> dict:
    s, e = r.start, r.end
    w = df.loc[s:e]; ext = df.loc[s - 12 * H:e + 36 * H]; pre48 = df.loc[s - 48 * H:s - H]
    pre6 = df.loc[s - 6 * H:s - H]; post = df.loc[s - 2 * H:s + 3 * H]
    bgN, bgB = bg.loc[s, "Np"], bg.loc[s, "B"]
    z = w.Bz.rolling(3, center=True, min_periods=1).mean()
    tv, tn = _idxmax(ext.V), _idxmax(ext.Np)
    return dict(
        dV_shock=post.V.max() - pre6.V.median(), rN=post.Np.max() / pre6.Np.median(), rB=post.B.max() / pre6.B.median(),
        tp_ratio=w.Tp_ratio.median(), b_ratio=w.B.median() / bgB, np_ratio=w.Np.median() / bgN,
        relB=(w.B.std() / w.B.mean()) if len(w) > 2 else np.nan,
        bz_rot=bool(len(w) >= 8 and z.abs().max() >= 5 and (np.sign(z).diff().abs() > 0).sum() <= 2),
        v_ext_max=ext.V.max(), dV_ext=ext.V.max() - pre48.V.median(), np_peak=ext.Np.max() / bgN,
        np_lead_h=(tv - tn) / H if pd.notna(tv) and pd.notna(tn) else np.nan, dur=r.duration_h)


def _score(f, c, recur):
    ev = {"ICME": [], "HSS": [], "SIR/CIR": []}; sc = dict.fromkeys(ev, 0.0)

    def add(k, w, cond, label):
        if bool(cond): sc[k] += w; ev[k].append(label)
    i = c["icme"]
    add("ICME", .30, f["tp_ratio"] < i["tp_ratio_max"], f"cold plasma Tp/Texp={f['tp_ratio']:.2f}")
    add("ICME", .25, f["b_ratio"] >= i["b_ratio_min"], f"enhanced |B| x{f['b_ratio']:.1f}")
    add("ICME", .15, f["relB"] < i["relb_max"], f"smooth |B| (σ/μ={f['relB']:.2f})")
    add("ICME", .15, f["bz_rot"], "smooth Bz rotation")
    add("ICME", .15, i["dur_range"][0] <= f["dur"] <= i["dur_range"][1], f"duration {f['dur']}h")
    h = c["hss"]
    add("HSS", .30, f["v_ext_max"] >= h["v_min"], f"Vmax {f['v_ext_max']:.0f} km/s")
    add("HSS", .20, f["dV_ext"] >= h["dv_min"], f"ΔV {f['dV_ext']:.0f} km/s")
    add("HSS", .15, f["np_ratio"] <= h["np_ratio_max"], "low density")
    add("HSS", .15, f["tp_ratio"] >= h["tp_ratio_min"], "hot plasma")
    add("HSS", .10, f["dur"] >= h["dur_min"], f"long ({f['dur']}h)")
    add("HSS", .10, recur, "27-day recurrence")
    s = c["sir"]
    add("SIR/CIR", .30, f["np_peak"] >= s["np_peak_min"], f"density compression x{f['np_peak']:.1f}")
    add("SIR/CIR", .20, f["b_ratio"] >= s["b_ratio_min"], "enhanced |B|")
    add("SIR/CIR", .20, f["np_lead_h"] > 0 and f["dV_ext"] >= s["dv_min"], "Np peaks before V rise")
    add("SIR/CIR", .15, f["tp_ratio"] >= h["tp_ratio_min"], "not cold")
    add("SIR/CIR", .15, recur, "27-day recurrence")
    return sc, ev


def classify_catalogue(df, cat, cfg) -> pd.DataFrame:
    if cat.empty: return cat.assign(type=[], confidence=[], evidence=[], shock=[], recurs_27d=[])
    c = cfg.classify
    bg = df[["V", "Np", "B"]].rolling(cfg.stats["window_h"], center=True, min_periods=cfg.stats["window_h"] // 2).median().ffill().bfill()
    st = cat.start.to_numpy("datetime64[ns]"); d = np.abs(st[:, None] - st[None, :]).astype("timedelta64[h]").astype(float) / 24
    tol, P = c["recur_tol_days"], c["recur_days"]
    recur = (((np.abs(d - P) <= tol) | (np.abs(d - 2 * P) <= tol)) & (d > 0)).any(axis=1)
    rows = []
    for i, r in cat.iterrows():
        f = interval_features(df, bg, r)
        shock = bool(f["dV_shock"] >= c["shock_dV"] and (f["rN"] >= c["shock_ratio"] or f["rB"] >= c["shock_ratio"]))
        sc, ev = _score(f, c, bool(recur[i])); k = max(sc, key=sc.get); best = sc[k]
        if shock and sc["ICME"] >= c["min_score"]: t = "ICME (shock-driven)"; k = "ICME"
        elif best >= c["min_score"]: t = k
        elif shock: t = "Shock (isolated)"
        else: t = "Unclassified"
        rows.append(dict(type=t, confidence=round(best, 2), shock=shock, recurs_27d=bool(recur[i]),
                         evidence="; ".join((["shock jump"] if shock else []) + ev.get(k, []))))
    return pd.concat([cat.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
