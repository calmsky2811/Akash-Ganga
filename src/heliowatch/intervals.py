from __future__ import annotations
import numpy as np
import pandas as pd

COLS = ["start", "end", "duration_h"]


def flags_to_intervals(flag: pd.Series, max_gap_h: int = 3, min_len_h: int = 3) -> pd.DataFrame:
    f = flag.fillna(False).to_numpy(bool)
    t = np.flatnonzero(f)
    if t.size == 0:
        return pd.DataFrame(columns=COLS)
    cut = np.flatnonzero(np.diff(t) - 1 > max_gap_h) + 1
    starts = t[np.r_[0, cut]]
    ends = t[np.r_[cut - 1, t.size - 1]]
    keep = (ends - starts + 1) >= min_len_h
    idx = flag.index
    out = pd.DataFrame({"start": idx[starts[keep]], "end": idx[ends[keep]], "duration_h": (ends - starts + 1)[keep]})
    return out.reset_index(drop=True)
