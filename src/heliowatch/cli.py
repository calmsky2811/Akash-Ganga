from __future__ import annotations
import argparse
from .config import load_config
from .data import omni, synthetic, events
from .pipeline import run_all


def main(argv=None):
    ap = argparse.ArgumentParser("heliowatch")
    ap.add_argument("cmd", choices=["download", "run", "demo", "synth"])
    ap.add_argument("--config", action="append", default=[], help="extra YAML layer(s) on top of config.yaml")
    a = ap.parse_args(argv)
    if a.cmd == "download":
        cfg = load_config(*a.config)
        print(*omni.download_omni(cfg), sep="\n")
        icme_csv = cfg.path("external") / cfg.events["icme_csv"]
        if not icme_csv.exists():
            try:
                df = events.fetch_richardson_cane(icme_csv)
                print(f"ICME catalogue: {len(df)} events -> {icme_csv}")
            except Exception as e:
                print(f"WARNING: ICME catalogue fetch failed ({e}); run will have NaN ICME metrics")
    elif a.cmd == "run":
        r = run_all(load_config(*a.config)); print(r["metrics"]["test"].round(3).to_string()); print(r["meta"])
    else:
        cfg = load_config("config.demo.yaml", *a.config)
        synthetic.write_demo(cfg)
        if a.cmd == "demo":
            r = run_all(cfg); print(r["metrics"]["all"].round(3).to_string()); print(r["cat"].type.value_counts()); print(r["meta"])


if __name__ == "__main__":
    main()
