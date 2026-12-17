import pandas as pd


def combine(res: pd.DataFrame, members, vote_k: int) -> pd.DataFrame:
    res = res.copy()
    res["votes"] = res[[f"flag_{m}" for m in members]].sum(axis=1)
    res["flag_ensemble"] = res["votes"] >= vote_k
    res["score_ensemble"] = pd.concat([res[f"score_{m}"].rank(pct=True) for m in members], axis=1).mean(axis=1)
    return res
