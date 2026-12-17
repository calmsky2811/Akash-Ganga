from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from ..utils import in_range


def build_features(df: pd.DataFrame, cfg) -> pd.DataFrame:
    return df[["V", "logNp", "logTp", "B", "Bz"]].copy()


def _score(name, m, Xs, fit_idx, seed):
    if name == "iforest":
        from sklearn.ensemble import IsolationForest
        mod = IsolationForest(n_estimators=m["iforest"]["n_estimators"], random_state=seed, n_jobs=-1).fit(Xs[fit_idx])
        return -mod.score_samples(Xs)
    if name == "lof":
        from sklearn.neighbors import LocalOutlierFactor
        mod = LocalOutlierFactor(n_neighbors=m["lof"]["n_neighbors"], novelty=True, n_jobs=-1).fit(Xs[fit_idx])
        sc = -mod.score_samples(Xs)
        sc[fit_idx] = -mod.negative_outlier_factor_
        return sc
    if name == "mcd":
        from sklearn.covariance import MinCovDet
        return MinCovDet(random_state=seed).fit(Xs[fit_idx]).mahalanobis(Xs)
    if name == "ae":
        from sklearn.neural_network import MLPRegressor
        from sklearn.exceptions import ConvergenceWarning
        a = m["ae"]
        mod = MLPRegressor(hidden_layer_sizes=tuple(a["hidden"]), activation="tanh", max_iter=a["max_iter"], random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            mod.fit(Xs[fit_idx], Xs[fit_idx])
        return ((Xs - mod.predict(Xs)) ** 2).mean(axis=1)
    raise ValueError(name)


def detect(df: pd.DataFrame, cfg) -> pd.DataFrame:
    m = cfg.ml; seed = m["seed"]; rng = np.random.default_rng(seed)
    X = build_features(df, cfg)
    valid = X.notna().all(axis=1).to_numpy()
    train = valid & np.asarray(in_range(df.index, cfg.split["train"]))
    scaler = RobustScaler().fit(X[train])
    Xs = scaler.transform(X[valid])
    pos = np.flatnonzero(valid)
    train_local = np.flatnonzero(train[valid])
    out = pd.DataFrame(index=df.index)
    for name in m["models"]:
        cap = m.get(name, {}).get("fit_subsample", len(train_local)) if name != "iforest" else len(train_local)
        fit_idx = rng.choice(train_local, size=min(cap, len(train_local)), replace=False)
        s = np.full(len(df), np.nan); s[pos] = _score(name, m, Xs, fit_idx, seed)
        out[f"score_{name}"] = s
        thr = np.nanquantile(s[train], 1 - m["contamination"])
        out[f"flag_{name}"] = np.nan_to_num(s, nan=-np.inf) > thr
    return out
