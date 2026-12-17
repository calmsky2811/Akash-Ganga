from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from .omni import COLS, FILL, N_COLS


def _ar1(rng, n, phi, sigma):
    return lfilter([1.0], [1.0, -phi], rng.normal(0, sigma * np.sqrt(1 - phi ** 2), n))


def make_synthetic(start="2010-01-01", end="2012-12-31", seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h", name="time")
    n = len(idx); t = np.arange(n)
    V = 380 + 40 * np.sin(2 * np.pi * t / (27 * 24)) + _ar1(rng, n, 0.995, 35) + rng.normal(0, 6, n)
    V = np.clip(V, 290, None)
    Np = 7 * (400 / V) ** 2 * 10 ** _ar1(rng, n, 0.98, 0.12)
    Tex = (0.031 * V - 5.1) ** 2 * 1e3
    Tp = Tex * 10 ** _ar1(rng, n, 0.97, 0.10)
    B = 4.5 + np.abs(_ar1(rng, n, 0.97, 2.0)) + 1.0
    Bz = _ar1(rng, n, 0.9, 2.5)
    occ = np.zeros(n, bool); truth = []

    def free(a, b): return a > 24 and b < n - 24 and not occ[max(a - 48, 0):b + 48].any()

    n_icme = int(n / 24 / 30)
    for _ in range(n_icme * 3):
        if sum(1 for x in truth if x[0] == "ICME") >= n_icme: break
        s = int(rng.integers(48, n - 150)); sheath = int(rng.integers(4, 9)); dur = int(rng.integers(20, 45)); e = s + sheath + dur
        if not free(s, e): continue
        occ[s:e] = True
        dV = rng.uniform(80, 200); V[s:] += dV * np.exp(-np.arange(n - s) / 60.0)
        Np[s:s + sheath] *= rng.uniform(3, 5); B[s:s + sheath] *= rng.uniform(1.8, 2.5); Bz[s:s + sheath] += rng.normal(0, 6, sheath)
        u = np.linspace(0, 1, dur); Bmax = rng.uniform(14, 28); sgn = rng.choice([-1, 1])
        sl = slice(s + sheath, e)
        B[sl] = Bmax * (0.6 + 0.4 * np.sin(np.pi * u)) + rng.normal(0, 0.3, dur)
        Bz[sl] = sgn * Bmax * 0.8 * np.cos(np.pi * u)
        Tp[sl] = Tex[sl] * 0.25 * 10 ** rng.normal(0, 0.05, dur); Np[sl] *= 0.5
        truth.append(("ICME", idx[s], idx[e - 1]))
    t0 = int(rng.integers(100, 27 * 24)); k = 0
    while t0 + k * 27 * 24 < n - 150:
        s = t0 + k * 27 * 24; k += 1; dur = int(rng.integers(70, 100))
        if rng.random() > 0.8 or not free(s - 12, s + dur): continue
        occ[s - 12:s + dur] = True
        amp = rng.uniform(220, 320); rise = 10
        prof = np.r_[np.linspace(0, 1, rise), np.exp(-np.arange(dur - rise) / 45.0)]
        V[s:s + dur] += amp * prof
        Np[s - 12:s] *= rng.uniform(3, 4.5); B[s - 12:s] *= rng.uniform(1.8, 2.4); Bz[s - 12:s] += rng.normal(0, 4, 12)
        Np[s + rise:s + dur] *= 0.5; Tp[s:s + dur] *= 1.8 * prof + 1
        truth += [("SIR", idx[s - 12], idx[s + 11]), ("HSS", idx[s], idx[s + dur - 1])]
    Pdyn = 1.6726e-6 * Np * V ** 2; VBs = np.clip(-Bz, 0, None) * V * 1e-3
    Q = np.where(VBs > 0.5, -4.4 * (VBs - 0.5), 0.0); x = np.zeros(n)
    for i in range(1, n): x[i] = x[i - 1] + Q[i] - x[i - 1] / 7.7
    Dst = x + 7.26 * np.sqrt(Pdyn) - 11 + _ar1(rng, n, 0.9, 2)
    df = pd.DataFrame({"V": V, "Np": Np, "Tp": Tp, "B": B, "Bz": Bz, "Dst": Dst, "Pdyn_omni": Pdyn}, index=idx)
    for _ in range(60):
        a = int(rng.integers(0, n - 4)); df.iloc[a:a + int(rng.integers(1, 4)), :3] = np.nan
    for _ in range(40):
        a = int(rng.integers(0, n - 4)); df.iloc[a:a + int(rng.integers(1, 4)), 3:5] = np.nan
    for _ in range(4):
        a = int(rng.integers(0, n - 50)); df.iloc[a:a + int(rng.integers(10, 40))] = np.nan
    tr = pd.DataFrame(truth, columns=["type", "start", "end"]).sort_values("start").reset_index(drop=True)
    return df, tr


def write_fake_omni2(df: pd.DataFrame, outdir) -> None:
    from pathlib import Path
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    fmt = ["%6.1f"] * N_COLS
    fmt[COLS["year"]], fmt[COLS["doy"]], fmt[COLS["hour"]] = "%4d", "%4d", "%3d"
    fmt[COLS["Tp"]], fmt[COLS["V"]], fmt[COLS["Pdyn_omni"]], fmt[COLS["Dst"]] = "%9.0f", "%6.0f", "%6.2f", "%6d"
    for y, g in df.groupby(df.index.year):
        a = np.zeros((len(g), N_COLS))
        a[:, COLS["year"]] = y; a[:, COLS["doy"]] = g.index.dayofyear; a[:, COLS["hour"]] = g.index.hour
        for c in ["B", "Bz", "Tp", "Np", "V", "Pdyn_omni", "Dst"]:
            a[:, COLS[c]] = g[c].fillna(FILL[c]).to_numpy()
        np.savetxt(outdir / f"omni2_{y}.dat", a, fmt=fmt)


def write_demo(cfg) -> pd.DataFrame:
    df, truth = make_synthetic(cfg.period["start"], cfg.period["end"])
    write_fake_omni2(df, cfg.path("raw"))
    ext = cfg.path("external"); ext.mkdir(parents=True, exist_ok=True)
    ic = truth[truth.type == "ICME"].rename(columns={"start": "icme_start", "end": "icme_end"})
    ic.assign(shock_time=ic.icme_start, mc=True, source="synthetic")[["icme_start", "icme_end", "shock_time", "mc", "source"]].to_csv(ext / cfg.events["icme_csv"], index=False)
    truth.to_csv(ext / "truth_synthetic.csv", index=False)
    return truth
