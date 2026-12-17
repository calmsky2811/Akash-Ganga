from __future__ import annotations
import json, platform, subprocess, time
import pandas as pd
from .config import cfg_hash, ROOT
from .data import omni, events
from .detectors import stats as stats_det, ml as ml_det, ensemble
from .intervals import flags_to_intervals
from . import evaluate as ev, catalogue as catmod, classify, geomag, viz


def detector_names(cfg): return ["stats", *cfg.ml["models"], "ensemble"]


def run_all(cfg, figures: bool = True) -> dict:
    t0 = time.time(); out = cfg.path("outputs"); proc = cfg.path("processed")
    (out / "figures").mkdir(parents=True, exist_ok=True); proc.mkdir(parents=True, exist_ok=True)
    df, qc = omni.clean(omni.load_raw(cfg), cfg)
    df.to_parquet(proc / "omni_clean.parquet")
    df.to_csv(proc / "omni_clean.csv.gz", compression="gzip")
    qc.to_csv(out / "qc_report.csv", index=False)
    res = pd.concat([stats_det.detect(df, cfg), ml_det.detect(df, cfg)], axis=1)
    res = ensemble.combine(res, cfg.ensemble["members"], cfg.ensemble["vote_k"])
    res.to_parquet(out / "flags.parquet")
    names, ic = detector_names(cfg), cfg.intervals
    for n in names:
        flags_to_intervals(res[f"flag_{n}"], ic["max_gap_h"], ic["min_len_h"]).to_csv(out / f"intervals_{n}.csv", index=False)
    icme = events.load_icme(cfg.path("external") / cfg.events["icme_csv"])
    metrics = {s: ev.evaluate_detectors(df, res, icme, cfg, None if s == "all" else cfg.split[s]) for s in ("train", "test", "all")}
    for s, m in metrics.items(): m.to_csv(out / f"metrics_{s}.csv")
    jac = ev.jaccard_matrix(res, names); jac.to_csv(out / "jaccard.csv")
    ev.threshold_sweep(df, res, icme, cfg).to_csv(out / "sweep_stats_threshold.csv", index=False)
    cat = geomag.annotate(df, classify.classify_catalogue(df, catmod.build_catalogue(df, res, cfg), cfg), cfg)
    cat.to_csv(out / "catalogue.csv", index=False)
    geomag.summary(cat).to_csv(out / "geoeff_by_type.csv"); geomag.drivers(cat).to_csv(out / "geoeff_drivers.csv", index=False)
    if figures:
        fg = out / "figures"
        viz.metrics_plot(metrics["test"], fg / "metrics_test.png"); viz.heatmap(jac, fg / "jaccard.png")
        if len(cat): viz.geoeff_plot(cat, fg / "geoeff_scatter.png")
        for w in cfg.get("sanity_windows", []):
            viz.case_plot(df, res, cat, w["start"], w["end"], fg / f"case_{w['name']}.png", w["name"])
        for _, r in cat.sort_values("peak_score_ensemble", ascending=False).head(10).iterrows():
            viz.case_plot(df, res, cat, r.start - pd.Timedelta(hours=36), r.end + pd.Timedelta(hours=48), fg / f"top_{r.id}.png", f"{r.id} {r.get('type', '')}")
    meta = dict(config_hash=cfg_hash(cfg), seconds=round(time.time() - t0, 1), python=platform.python_version(), rows=len(df),
                n_catalogue=len(cat), git=_git())
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return dict(df=df, res=res, cat=cat, metrics=metrics, meta=meta)


def _git():
    try: return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception: return None
