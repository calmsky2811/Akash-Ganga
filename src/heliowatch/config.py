from __future__ import annotations
import hashlib, json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


class Cfg(dict):
    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) else v

    def path(self, key: str) -> Path:
        p = Path(self["paths"][key])
        return p if p.is_absolute() else ROOT / p


def load_config(*layers: str | Path, overrides: dict | None = None) -> Cfg:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    for f in layers:
        f = Path(f)
        f = f if f.is_absolute() or f.exists() else ROOT / f
        _merge(cfg, yaml.safe_load(f.read_text()) or {})
    if overrides:
        _merge(cfg, overrides)
    return Cfg(cfg)


def cfg_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
