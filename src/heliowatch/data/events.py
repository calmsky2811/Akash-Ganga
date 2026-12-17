from __future__ import annotations
import re
from pathlib import Path
import pandas as pd

ICME_COLS = ["icme_start", "icme_end", "shock_time", "mc", "source"]


def load_icme(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=ICME_COLS).astype({"icme_start": "datetime64[ns]", "icme_end": "datetime64[ns]"})
    df = pd.read_csv(path, parse_dates=["icme_start", "icme_end"])
    if "shock_time" in df: df["shock_time"] = pd.to_datetime(df["shock_time"], errors="coerce")
    return df.dropna(subset=["icme_start", "icme_end"]).sort_values("icme_start").reset_index(drop=True)


RC_URL = "https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm"
_RC_TIME = re.compile(r"(\d{4})/(\d{1,2})/(\d{1,2})\D+(\d{2})(\d{2})")


def _rc_time(cell: str) -> pd.Timestamp | None:
    m = _RC_TIME.search(cell)
    if not m:
        return None
    y, mo, d, hh, mm = map(int, m.groups())
    return pd.Timestamp(y, mo, d, hh, mm)


def parse_rc_html(html: str) -> pd.DataFrame:
    from bs4 import BeautifulSoup
    rows = []
    for tr in BeautifulSoup(html, "html.parser").find_all("table")[0].find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) < 18:
            continue
        start, end = _rc_time(cells[1]), _rc_time(cells[2])
        if start is None or end is None or not start < end:
            continue
        mc = cells[14].strip()
        shock = _rc_time(cells[0])
        rows.append(dict(icme_start=start, icme_end=end,
                         shock_time=shock if shock is not None else pd.NaT,
                         mc=int(mc[0]) if mc[:1].isdigit() else 0,
                         source=RC_URL))
    if not rows:
        return pd.DataFrame(columns=ICME_COLS)
    return pd.DataFrame(rows).sort_values("icme_start").reset_index(drop=True)


def fetch_richardson_cane(dest: Path) -> pd.DataFrame:
    import requests
    df = parse_rc_html(requests.get(RC_URL, timeout=60).text)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    return df
