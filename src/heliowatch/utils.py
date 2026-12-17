from __future__ import annotations
import pandas as pd


def in_range(index: pd.DatetimeIndex, rng) -> "pd.Series | object":
    a, b = pd.Timestamp(rng[0]), pd.Timestamp(rng[1]) + pd.Timedelta(hours=23)
    return (index >= a) & (index <= b)
