from __future__ import annotations
import numpy as np
import pandas as pd
from ..features import rolling_robust_z


def detect(df: pd.DataFrame, cfg) -> pd.DataFrame:
    p = cfg.stats; w, c = p["window_h"], p["center"]
    out = pd.DataFrame(index=df.index)
    for v in p["params"]:
        out[f"z_{v}"] = rolling_robust_z(df[v], w, c)
    for v in p["jump_params"]:
        out[f"jz_{v}"] = rolling_robust_z(df[v].diff(), w, c)
    az = out[[f"z_{v}" for v in p["params"]]].abs().to_numpy()
    valid = ~np.isnan(az); k = p["k_params"]
    srt = -np.sort(-np.where(valid, az, -1.0), axis=1)
    out["score_stats"] = np.where(valid.sum(1) >= k, srt[:, k - 1], np.nan)
    out["flag_jump"] = (out[[f"jz_{v}" for v in p["jump_params"]]].abs() > p["jump_z_thr"]).sum(axis=1) >= 2
    out["flag_bz_south"] = df["Bz"] < p["bz_south_nT"]
    flag = out["score_stats"] > p["z_thr"]
    if p["use_jump"]: flag = flag | out["flag_jump"]
    if p["use_bz_rule"]: flag = flag | out["flag_bz_south"]
    out["flag_stats"] = flag.fillna(False).astype(bool)
    return out
