from __future__ import annotations
import pandas as pd
from .intervals import flags_to_intervals

COLS = ["id", "start", "end", "duration_h", "max_V", "max_Np", "max_Tp", "max_B", "min_Bz", "max_Pdyn", "min_Dst", "peak_score_ensemble", "detected_by", "n_detectors", "top_features"]


def _top_features(rw, params) -> str:
    zcols = [f"z_{p}" for p in params if f"z_{p}" in rw.columns]
    if not zcols or rw.empty:
        return ""
    peak = rw[zcols].abs().max()
    peak = peak.dropna().sort_values(ascending=False).head(3)
    out = []
    for c, v in peak.items():
        p = c[2:]
        zmax = rw[c].abs().max()
        sgn = "+" if rw[c].loc[rw[c].abs().idxmax()] > 0 else "-"
        out.append(f"{p}({sgn}{zmax:.1f})")
    return ", ".join(out)


def build_catalogue(df, res, cfg, primary="ensemble") -> pd.DataFrame:
    iv = flags_to_intervals(res[f"flag_{primary}"], cfg.intervals["max_gap_h"], cfg.intervals["min_len_h"])
    members = ["stats", *cfg.ml["models"]]; rows = []
    for _, r in iv.iterrows():
        w, rw = df.loc[r.start:r.end], res.loc[r.start:r.end]
        det = [m for m in members if rw[f"flag_{m}"].any()]
        rows.append(dict(id=f"HW-{r.start:%Y%m%d%H}", start=r.start, end=r.end, duration_h=int(r.duration_h),
                         max_V=w.V.max(), max_Np=w.Np.max(), max_Tp=w.Tp.max(), max_B=w.B.max(), min_Bz=w.Bz.min(),
                         max_Pdyn=w.Pdyn.max(), min_Dst=w.Dst.min(), peak_score_ensemble=rw.score_ensemble.max(),
                         detected_by="|".join(det), n_detectors=len(det),
                         top_features=_top_features(rw, cfg.stats["params"])))
    return pd.DataFrame(rows, columns=COLS)
