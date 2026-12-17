import numpy as np, pandas as pd
from pathlib import Path
from heliowatch.intervals import flags_to_intervals
from heliowatch.config import load_config
from heliowatch.data import omni, synthetic, events
from heliowatch.detectors import stats as stats_det


def test_interval_merge_and_min_len():
    idx = pd.date_range("2020-01-01", periods=48, freq="h")
    f = pd.Series(False, idx); f.iloc[[2, 3, 4, 7, 8, 20]] = True
    iv = flags_to_intervals(f, 3, 3)
    assert len(iv) == 1 and iv.start[0] == idx[2] and iv.end[0] == idx[8] and iv.duration_h[0] == 7


def test_empty_flags():
    assert flags_to_intervals(pd.Series(False, pd.date_range("2020", periods=5, freq="h"))).empty


def test_omni_roundtrip(tmp_path):
    df, _ = synthetic.make_synthetic("2010-01-01", "2010-03-31", seed=1)
    synthetic.write_fake_omni2(df, tmp_path)
    back = omni.parse_omni2(tmp_path / "omni2_2010.dat")
    assert back.index.equals(df.index)
    for c in ["V", "Np", "B", "Bz"]:
        assert back[c].isna().equals(df[c].isna())
        assert np.allclose(back[c].dropna(), df[c].dropna(), atol=0.06 if c != "V" else 0.6)


def test_gap_interpolation_limit():
    s = pd.Series([1.0, np.nan, np.nan, 4.0, np.nan, np.nan, np.nan, np.nan, 9.0])
    out, ok = omni.interp_short_gaps(s, 3)
    assert out.iloc[1] == 2.0 and out.iloc[2] == 3.0 and out.iloc[4:8].isna().all()


def test_stats_flags_spike_not_drift():
    rng = np.random.default_rng(0); n = 24 * 90; idx = pd.date_range("2015-01-01", periods=n, freq="h")
    df = pd.DataFrame({"V": 400 + np.linspace(0, 150, n) + rng.normal(0, 5, n), "logNp": rng.normal(0.8, .05, n),
                       "logTp": rng.normal(4.8, .05, n), "B": 5 + rng.normal(0, .3, n), "Bz": rng.normal(0, 1, n)}, index=idx)
    df.iloc[1000:1010, [0, 3]] += [120, 15]
    cfg = load_config()
    r = stats_det.detect(df, cfg)
    assert r.flag_stats.iloc[1002:1008].all()
    assert r.flag_stats.mean() < 0.03


def test_real_columns():
    df = omni.parse_omni2(Path(__file__).parent / "fixtures" / "omni2_sample.dat")
    assert len(df) == 48
    assert df.index[0] == pd.Timestamp("2012-03-07 00:00") and df.index[-1] == pd.Timestamp("2012-03-08 23:00")
    assert df.index.equals(pd.date_range("2012-03-07", periods=48, freq="h", name="time"))
    assert df["V"].iloc[0] == 382.0 and df["B"].iloc[0] == 5.7
    assert df["V"].iloc[-1] == 655.0 and df["B"].iloc[-1] == 21.5 and df["Tp"].iloc[-1] == 1481962.0
    assert df["V"].between(200, 1500).all() and df["B"].between(0.1, 100).all()
    assert (df["Bz"] >= -100).all() and (df["Bz"] <= 100).all()
    assert df["V"].max() > 600


def test_rc_parser_known_rows():
    html = """<table><tr><td>1996/05/27 1500</td><td>1996/05/27 1500</td><td>1996/05/29 0300</td><td>...</td><td>...</td><td>0</td><td>+4</td><td>N</td><td>...</td><td>2</td><td>0</td><td>370</td><td>400</td><td>9</td><td>2</td><td>-33</td><td>...</td><td>&nbsp;</td></tr>
<tr><td>2010/04/05 0826</td><td>2010/04/05 1200</td><td>2010/04/06 1400</td><td>0</td><td>0</td><td>...</td><td>...</td><td>Y</td><td>...</td><td>1</td><td>200</td><td>640</td><td>790</td><td>9</td><td>2</td><td>-81</td><td>910</td><td>2010/04/03 1033 HDW</td></tr>
<tr><td>2015/03/17 0445</td><td>2015/03/17 1300</td><td>2015/03/18 0500</td><td>...</td><td>...</td><td>...</td><td>...</td><td>Y</td><td>...</td><td>1</td><td>90</td><td>560</td><td>620</td><td>20</td><td>2</td><td>-234</td><td>840</td><td>2015/03/15 0236 HD</td></tr>
<tr><td>not a date</td><td>x</td><td>y</td></tr></table>"""
    df = events.parse_rc_html(html)
    assert len(df) == 3 and df.icme_start.is_monotonic_increasing
    r = df.iloc[-1]
    assert r.icme_start == pd.Timestamp("2015-03-17 13:00") and r.icme_end == pd.Timestamp("2015-03-18 05:00")
    assert r.shock_time == pd.Timestamp("2015-03-17 04:45") and r.mc == 2
    assert df.iloc[1].icme_start == pd.Timestamp("2010-04-05 12:00") and df.iloc[1].mc == 2
    assert df.iloc[0].icme_end == pd.Timestamp("1996-05-29 03:00")


def test_demo_smoke(tmp_path):
    from heliowatch.pipeline import run_all
    ov = {"paths": {"raw": str(tmp_path / "raw"), "processed": str(tmp_path / "proc"), "outputs": str(tmp_path / "out"), "external": str(tmp_path / "ext")},
          "period": {"start": "2010-01-01", "end": "2011-06-30"},
          "split": {"train": ["2010-01-01", "2010-12-31"], "test": ["2011-01-01", "2011-06-30"]},
          "ml": {"models": ["iforest", "mcd"], "lof": {"fit_subsample": 3000}, "mcd": {"fit_subsample": 5000}},
          "ensemble": {"members": ["stats", "iforest", "mcd"], "vote_k": 2}, "sanity_windows": []}
    cfg = load_config("config.demo.yaml", overrides=ov)
    synthetic.write_demo(cfg)
    r = run_all(cfg, figures=False)
    assert len(r["cat"]) > 5 and {"type", "geoeffective", "dst_min_window"} <= set(r["cat"].columns)
    assert r["metrics"]["all"].loc["ensemble", "icme_recall"] >= 0.7
    assert (cfg.path("outputs") / "catalogue.csv").exists()


def test_budget_curves_frozen_threshold_no_leak():
    from heliowatch import evaluate as ev
    idx = pd.date_range("2015-01-01", "2018-12-31", freq="h")
    rng = np.random.default_rng(7)
    df1 = pd.DataFrame({"Dst": np.zeros(len(idx))}, index=idx)
    res1 = pd.DataFrame({"score_stats": rng.normal(0, 1, len(idx)), "flag_jump": False}, index=idx)
    res2 = res1.copy()
    res2.loc["2017-01-01":, "score_stats"] += 50.0
    icme = pd.DataFrame({"icme_start": [pd.Timestamp("2016-05-01")], "icme_end": [pd.Timestamp("2016-05-02")]})
    cfg = load_config("config.demo.yaml", overrides={
        "split": {"train": ["2015-01-01", "2016-12-31"], "test": ["2017-01-01", "2018-12-31"]},
        "evaluate": {"bootstrap": 50},
    })
    q = np.linspace(0.90, 0.99, 5)
    c_tr1, _ = ev.budget_curves(df1, res1, icme, cfg, quantiles=q, names=["stats"])
    c_tr2, _ = ev.budget_curves(df1, res2, icme, cfg, quantiles=q, names=["stats"])
    assert np.allclose(c_tr1["threshold"], c_tr2["threshold"])
    assert np.allclose(c_tr1["icme_recall"], c_tr2["icme_recall"])
    assert c_tr1["flagged_frac"].is_monotonic_decreasing


def test_budget_curves_synthetic_known_recall():
    from heliowatch import evaluate as ev
    idx = pd.date_range("2015-01-01", "2018-12-31", freq="h")
    df = pd.DataFrame({"Dst": np.zeros(len(idx))}, index=idx)
    s = np.zeros(len(idx))
    for d in ["2015-06-01", "2016-06-01", "2017-06-01", "2018-06-01"]:
        t0 = pd.Timestamp(d)
        m = (idx >= t0) & (idx <= t0 + pd.Timedelta(hours=10))
        s[m] = 10.0
    res = pd.DataFrame({"score_stats": s, "flag_jump": False}, index=idx)
    icme = pd.DataFrame({
        "icme_start": pd.to_datetime(["2015-06-01", "2016-06-01", "2017-06-01", "2018-06-01"]),
        "icme_end": pd.to_datetime(["2015-06-01 10:00", "2016-06-01 10:00", "2017-06-01 10:00", "2018-06-01 10:00"]),
    })
    cfg = load_config("config.demo.yaml", overrides={
        "split": {"train": ["2015-01-01", "2016-12-31"], "test": ["2017-01-01", "2018-12-31"]},
        "evaluate": {"bootstrap": 50},
    })
    c_tr, c_te = ev.budget_curves(df, res, icme, cfg, quantiles=[0.90, 0.9999], names=["stats"])
    assert c_te.iloc[0]["icme_recall"] == 1.0
    mb = ev.matched_budget(c_tr, c_te, budgets=(1, 100))
    assert mb.loc[mb["target_budget"] == 100, "reachable"].iloc[0] == False


def test_null_baselines_invariants():
    from heliowatch import nulls
    idx = pd.date_range("2015-01-01", "2016-12-31 23:00", freq="h")
    cat = pd.DataFrame({
        "start": pd.to_datetime(["2015-02-01", "2015-06-01", "2015-10-01", "2016-04-01"]),
        "duration_h": [5, 12, 8, 20],
    })
    s_u1, _ = nulls.sample_null_sets(idx, cat, mode="uniform", n_boot=3, seed=99)
    s_u2, _ = nulls.sample_null_sets(idx, cat, mode="uniform", n_boot=3, seed=99)
    s_y, _ = nulls.sample_null_sets(idx, cat, mode="year", n_boot=3, seed=99)
    assert np.array_equal(s_u1[0][0], s_u2[0][0]) and np.array_equal(s_u1[0][1], s_u2[0][1])
    for s_idx, durs in s_u1 + s_y:
        assert sorted(durs.tolist()) == [5, 8, 12, 20]
    for s_idx, _ in s_y:
        yrs = idx[s_idx].year
        assert (yrs == 2015).sum() == 3 and (yrs == 2016).sum() == 1
    assert np.isclose(nulls.empirical_p(np.array([0.1, 0.2, 0.5, 0.6]), 0.5), 3 / 5)
