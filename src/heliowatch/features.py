from __future__ import annotations
import numpy as np
import pandas as pd


def rolling_robust_z(s: pd.Series, window: int, center: bool = True, min_frac: float = 0.5, floor_frac: float = 0.2) -> pd.Series:
    mp = int(window * min_frac)
    med = s.rolling(window, center=center, min_periods=mp).median()
    mad = (s - med).abs().rolling(window, center=center, min_periods=mp).median()
    scale = 1.4826 * mad
    floor = floor_frac * np.nanmedian(scale.to_numpy())
    scale = scale.clip(lower=max(floor, 1e-9))
    return (s - med) / scale
