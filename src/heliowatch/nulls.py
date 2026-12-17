from __future__ import annotations
import numpy as np
import pandas as pd
from . import classify


def recurrence_27d_mask(starts_ns: np.ndarray, recur_days: float = 27.0, tol_days: float = 2.0) -> np.ndarray:
    d = np.abs(starts_ns[:, None] - starts_ns[None, :]).astype("timedelta64[h]").astype(float) / 24.0
    return (((np.abs(d - recur_days) <= tol_days) | (np.abs(d - 2 * recur_days) <= tol_days)) & (d > 0)).any(axis=1)


def _sample_non_overlapping(pool_starts: np.ndarray, durations: np.ndarray, n_hours: int, rng: np.random.Generator, max_tries: int = 100) -> tuple[np.ndarray, int]:
    n = len(durations)
    order = rng.permutation(n)
    durs = durations[order]
    occupied = np.zeros(n_hours, dtype=bool)
    starts = np.empty(n, dtype=np.int64)
    fallbacks = 0
    for k, dur in enumerate(durs):
        valid_pool = pool_starts[pool_starts + dur <= n_hours]
        if len(valid_pool) == 0:
            valid_pool = pool_starts
        placed = False
        for _ in range(max_tries):
            s = int(valid_pool[rng.integers(0, len(valid_pool))])
            e = min(s + int(dur), n_hours)
            if not occupied[s:e].any():
                occupied[s:e] = True
                starts[order[k]] = s
                placed = True
                break
        if not placed:
            s = int(valid_pool[rng.integers(0, len(valid_pool))])
            e = min(s + int(dur), n_hours)
            occupied[s:e] = True
            starts[order[k]] = s
            fallbacks += 1
    return starts, fallbacks


def sample_null_sets(df_index: pd.DatetimeIndex, cat: pd.DataFrame, mode: str = "year", n_boot: int = 1000, seed: int = 42, max_tries: int = 100) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    rng = np.random.default_rng(seed)
    n_hours = len(df_index)
    durs_obs = cat["duration_h"].to_numpy(dtype=np.int64)
    years_obs = cat["start"].dt.year.to_numpy()
    idx_years = df_index.year.to_numpy()
    all_pool = np.arange(n_hours, dtype=np.int64)
    year_pools = {y: np.flatnonzero(idx_years == y) for y in np.unique(years_obs)}

    samples = []
    total_fallbacks = 0
    if mode == "uniform":
        for _ in range(n_boot):
            d_shuf = rng.permutation(durs_obs)
            s_idx, fb = _sample_non_overlapping(all_pool, d_shuf, n_hours, rng, max_tries)
            total_fallbacks += fb
            samples.append((s_idx, d_shuf))
    elif mode == "year":
        for _ in range(n_boot):
            d_shuf = rng.permutation(durs_obs)
            occupied = np.zeros(n_hours, dtype=bool)
            s_out = np.empty(len(durs_obs), dtype=np.int64)
            offset = 0
            for y, pool in year_pools.items():
                cnt = int((years_obs == y).sum())
                d_y = d_shuf[offset:offset + cnt]
                for j, dur in enumerate(d_y):
                    valid_pool = pool[pool + dur <= n_hours]
                    if len(valid_pool) == 0:
                        valid_pool = pool
                    placed = False
                    for _ in range(max_tries):
                        s = int(valid_pool[rng.integers(0, len(valid_pool))])
                        e = min(s + int(dur), n_hours)
                        if not occupied[s:e].any():
                            occupied[s:e] = True
                            s_out[offset + j] = s
                            placed = True
                            break
                    if not placed:
                        s = int(valid_pool[rng.integers(0, len(valid_pool))])
                        e = min(s + int(dur), n_hours)
                        occupied[s:e] = True
                        s_out[offset + j] = s
                        total_fallbacks += 1
                offset += cnt
            samples.append((s_out, d_shuf))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return samples, total_fallbacks


def empirical_p(null_vals: np.ndarray, obs_val: float) -> float:
    return float((1 + np.sum(null_vals >= obs_val)) / (1 + len(null_vals)))


def evaluate_null_samples(df: pd.DataFrame, icme: pd.DataFrame, samples: list[tuple[np.ndarray, np.ndarray]], cfg) -> pd.DataFrame:
    dst_arr = df["Dst"].to_numpy(dtype=float)
    n_hours = len(df)
    idx_ns = df.index.values.astype("datetime64[ns]")
    lag_h = int(cfg.geomag["lag_h"])
    geoeff_thr = float(cfg.geomag["geoeff_nT"])
    intense_thr = float(cfg.geomag["classes"]["intense"])
    pad = np.timedelta64(int(cfg.evaluate["pad_h"]), "h")
    ic_s = icme["icme_start"].values.astype("datetime64[ns]")
    ic_e = icme["icme_end"].values.astype("datetime64[ns]")
    rec_d = float(cfg.classify["recur_days"])
    rec_tol = float(cfg.classify["recur_tol_days"])

    rows = []
    for b, (s_idx, durs) in enumerate(samples):
        e_idx = np.minimum(s_idx + durs - 1, n_hours - 1)
        win_end = np.minimum(e_idx + lag_h, n_hours - 1)
        mins = np.array([np.nanmin(dst_arr[s:w + 1]) for s, w in zip(s_idx, win_end)])
        geoeff_rate = float(np.mean(mins <= geoeff_thr))
        intense_rate = float(np.mean(mins <= intense_thr))
        starts_ns = idx_ns[s_idx]
        ends_ns = idx_ns[e_idx]
        recur_rate = float(recurrence_27d_mask(starts_ns, rec_d, rec_tol).mean())
        ov = ((ic_s[None, :] <= ends_ns[:, None] + pad) & (ic_e[None, :] >= starts_ns[:, None] - pad)).any(axis=1)
        icme_rate = float(ov.mean())
        rows.append(dict(sample=b, geoeff_rate=geoeff_rate, intense_rate=intense_rate,
                         recur_27d_rate=recur_rate, icme_overlap_rate=icme_rate))
    return pd.DataFrame(rows)


def tagger_null(df: pd.DataFrame, samples: list[tuple[np.ndarray, np.ndarray]], cfg, n_tagger: int = 200) -> pd.DataFrame:
    idx = df.index
    n_hours = len(idx)
    all_rows = []
    for b, (s_idx, durs) in enumerate(samples[:n_tagger]):
        e_idx = np.minimum(s_idx + durs - 1, n_hours - 1)
        fake_cat = pd.DataFrame({
            "id": [f"NULL-{k}" for k in range(len(s_idx))],
            "start": idx[s_idx],
            "end": idx[e_idx],
            "duration_h": durs,
        })
        tagged = classify.classify_catalogue(df, fake_cat, cfg)
        vc = tagged["type"].value_counts(normalize=True).to_dict()
        vc["sample"] = b
        all_rows.append(vc)
    return pd.DataFrame(all_rows).fillna(0.0)
