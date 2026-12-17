from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def dst_class(x, g):
    if pd.isna(x): return "n/a"
    c = g["classes"]
    return "intense" if x <= c["intense"] else "moderate" if x <= c["moderate"] else "weak" if x <= c["weak"] else "quiet"


def annotate(df, cat, cfg) -> pd.DataFrame:
    if cat.empty: return cat
    g = cfg.geomag; lag = pd.Timedelta(hours=g["lag_h"]); rows = []
    for _, r in cat.iterrows():
        win, inn = df.loc[r.start:r.end + lag], df.loc[r.start:r.end]
        d = win.Dst.dropna(); mn = d.min() if len(d) else np.nan
        rows.append(dict(dst_min_window=mn, dst_min_time=d.idxmin() if len(d) else pd.NaT,
                         dst_lag_h=(d.idxmin() - r.start) / pd.Timedelta(hours=1) if len(d) else np.nan,
                         dst_class=dst_class(mn, g), geoeffective=bool(mn <= g["geoeff_nT"]) if pd.notna(mn) else False,
                         bz_south_h=int((inn.Bz < g["bz_south_thr"]).sum()), max_VBs=inn.VBs.max()))
    return pd.concat([cat.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def summary(cat: pd.DataFrame) -> pd.DataFrame:
    if cat.empty: return pd.DataFrame()
    s = cat.groupby("type").agg(n=("id", "size"), n_geoeff=("geoeffective", "sum"), median_min_dst=("dst_min_window", "median"),
                                median_lag_h=("dst_lag_h", "median"), median_bz_south_h=("bz_south_h", "median"))
    s["geoeff_rate"] = s.n_geoeff / s.n
    return s.sort_values("n", ascending=False)


def drivers(cat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ["min_Bz", "max_VBs", "max_Pdyn", "bz_south_h", "max_V", "max_B"]:
        d = cat[["dst_min_window", c]].dropna()
        if len(d) > 5:
            rho, p = spearmanr(d.dst_min_window, d[c]); rows.append(dict(driver=c, rho=rho, p=p, n=len(d)))
    return pd.DataFrame(rows)
