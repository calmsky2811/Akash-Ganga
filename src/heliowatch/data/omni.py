from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

COLS = {"year": 0, "doy": 1, "hour": 2, "B": 8, "Bz": 16, "Tp": 22, "Np": 23, "V": 24, "Pdyn_omni": 28, "Dst": 40}
FILL = {"B": 999.9, "Bz": 999.9, "Tp": 9999999.0, "Np": 999.9, "V": 9999.0, "Pdyn_omni": 99.99, "Dst": 99999.0}
N_COLS = 55
VARS = ["V", "Np", "Tp", "B", "Bz", "Dst"]


def download_omni(cfg) -> list[Path]:
    import requests
    raw = cfg.path("raw"); raw.mkdir(parents=True, exist_ok=True)
    y0, y1 = int(cfg.period["start"][:4]), int(cfg.period["end"][:4])
    got = []
    for y in range(y0, y1 + 1):
        dest = raw / f"omni2_{y}.dat"
        if not dest.exists():
            r = requests.get(f"{cfg.omni['base_url']}/omni2_{y}.dat", timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
        got.append(dest)
    return got


def parse_omni2(path: Path) -> pd.DataFrame:
    names = list(COLS); idx = [COLS[n] for n in names]
    raw = pd.read_csv(path, sep=r"\s+", header=None, usecols=idx, engine="c")[idx]
    raw.columns = names
    t = (pd.to_datetime(raw["year"].astype(int).astype(str), format="%Y")
         + pd.to_timedelta(raw["doy"].astype(int) - 1, unit="D") + pd.to_timedelta(raw["hour"].astype(int), unit="h"))
    df = raw.drop(columns=["year", "doy", "hour"]).astype(float)
    df.index = pd.DatetimeIndex(t, name="time")
    for c, fill in FILL.items():
        df[c] = df[c].mask(df[c].eq(fill))
    return df


def load_raw(cfg) -> pd.DataFrame:
    files = sorted(cfg.path("raw").glob("omni2_*.dat"))
    if not files:
        raise FileNotFoundError(f"No omni2_*.dat in {cfg.path('raw')} (run `heliowatch download` or `heliowatch demo`)")
    df = pd.concat([parse_omni2(f) for f in files]).sort_index()
    return df[~df.index.duplicated()]


def interp_short_gaps(s: pd.Series, max_gap: int):
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    filled = s.interpolate(method="linear", limit_area="inside")
    ok = isna & (run_len <= max_gap) & filled.notna()
    out = s.copy()
    out[ok] = filled[ok]
    return out, ok


def clean(raw: pd.DataFrame, cfg):
    qc = []
    full = pd.date_range(cfg.period["start"], pd.Timestamp(cfg.period["end"]) + pd.Timedelta(hours=23), freq="h", name="time")
    df = raw.reindex(full)
    qc.append(("reindex_to_hourly_grid", "all", int(full.size - raw.index.isin(full).sum())))
    for v, (lo, hi) in cfg.validity.items():
        bad = df[v].notna() & ((df[v] < lo) | (df[v] > hi))
        df.loc[bad, v] = np.nan
        qc.append(("out_of_physical_range", v, int(bad.sum())))
    any_interp = pd.Series(False, index=df.index)
    for v in VARS:
        df[v], ok = interp_short_gaps(df[v], cfg.omni["max_interp_gap_h"])
        any_interp |= ok
        qc.append(("interpolated_short_gap", v, int(ok.sum())))
        qc.append(("remaining_missing", v, int(df[v].isna().sum())))
    df["interpolated"] = any_interp
    df["logNp"] = np.log10(df["Np"]); df["logTp"] = np.log10(df["Tp"])
    df["Pdyn"] = 1.6726e-6 * df["Np"] * df["V"] ** 2
    tex_k = np.where(df["V"] < 500, (0.031 * df["V"] - 5.1) ** 2, 0.51 * df["V"] - 142)
    df["Tex"] = pd.Series(np.clip(tex_k * 1e3, 1e3, None), index=df.index)
    df["Tp_ratio"] = df["Tp"] / df["Tex"]
    df["VBs"] = (-df["Bz"]).clip(lower=0) * df["V"] * 1e-3
    cols = ["V", "Np", "Tp", "B", "Bz", "Dst", "Pdyn", "logNp", "logTp", "Tex", "Tp_ratio", "VBs", "interpolated"]
    return df[cols], pd.DataFrame(qc, columns=["rule", "variable", "n"])
