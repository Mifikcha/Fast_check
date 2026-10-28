import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import m2_eval as ev, m2_signals as sg  # noqa: E402
from src.common import HoldoutLocked, load_config  # noqa: E402

CFG = sg.load_config_m2()[0]
WIN = load_config()[0]["sessions_msk"]
NAMES = CFG["data"]["instruments"]


def _candles(days: int, seed: int, roll_day: int | None = None) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=days * 1440, freq="min")
    out = {}
    for i, n in enumerate(NAMES):
        keep = idx[rng.random(len(idx)) < 0.7]
        c = 100.0 * (i + 1) * np.exp(np.cumsum(rng.normal(0, 5e-4, len(keep))))
        new = keep.normalize() >= idx[0] + pd.Timedelta(days=roll_day) if roll_day else np.zeros(len(keep), bool)
        sec = np.where(new, f"{n}B", f"{n}A")
        out[n] = pd.DataFrame({"begin": keep, "open": c, "close": c, "high": c * 1.0002, "low": c * 0.9998, "volume": 1.0, "secid": sec})
    return out


def _panel(monkeypatch, candles, days):
    monkeypatch.setattr(sg, "load", lambda name: candles[name.removeprefix("candles_").removesuffix(".parquet")])
    return sg.panel(NAMES, WIN, "2024-01-01", str((pd.Timestamp("2024-01-01") + pd.Timedelta(days=days - 1)).date()))


def test_signals_are_causal(monkeypatch):
    days, cut = 34, 30
    a = _candles(days, 1)
    b = {n: c.assign(close=np.where(c["begin"] >= pd.Timestamp("2024-01-01") + pd.Timedelta(days=cut), c["close"] * 1.5, c["close"]),
                     open=lambda x: x["close"]) for n, c in a.items()}
    pa, pb = _panel(monkeypatch, a, days), _panel(monkeypatch, b, days)
    ca, cb = sg.cells(pa, CFG), sg.cells(pb, CFG)
    before = pa["begin"] < pd.Timestamp("2024-01-01") + pd.Timedelta(days=cut)
    seen = set()
    for x, y in zip(ca, cb):
        np.testing.assert_array_equal(x["signal"][before], y["signal"][before], err_msg=f"{x['hyp']} {x['target']} {x['h']}")
        if np.isfinite(x["signal"][before]).any():
            seen.add(x["hyp"])
    assert seen == {"S1", "S2", "S3", "S4", "S5"}                 # every hypothesis had a usable signal before the cut


def test_forward_never_crosses_a_window(monkeypatch):
    p = _panel(monkeypatch, _candles(3, 2), 3)
    y = sg.forward(p, "Si", 15)
    t = p["begin"]
    near_clearing = (t >= pd.Timestamp("2024-01-02 13:45")) & (t < pd.Timestamp("2024-01-02 14:05"))
    assert np.isnan(y[near_clearing]).all()                         # exit at or after 14:00 is in another window
    assert np.isnan(y[t.hour < 7]).all() and np.isfinite(y).any()


def test_s5_gap_is_nan_across_contracts(monkeypatch):
    p = _panel(monkeypatch, _candles(6, 3, roll_day=3), 6)
    s = sg.s5_gap(p, "Si", "10:00")
    d = pd.Series(s, index=p["begin"]).dropna()
    assert pd.Timestamp("2024-01-04").normalize() not in set(d.index.normalize())   # first day of the new contract
    assert len(d) >= 3


def test_costs_per_leg_and_capital():
    costs, inst = ev.inputs(CFG)
    legs = [("RI", 1.0), ("MIX", -1.0), ("Si", 1.0)]
    assert ev.round_trip_bps(costs, legs, "b_finam0.45") == pytest.approx(
        sum(costs.loc[(n, "b_finam0.45"), "taker_taker"] for n, _ in legs))
    assert ev.capital_frac(inst, legs) == pytest.approx(2 * inst.loc[["RI", "MIX", "Si"], "margin_frac"].sum())


def test_maker_fill_needs_price_strictly_beyond_limit():
    n = 20
    begin = pd.date_range("2024-01-02 10:00", periods=n, freq="min")
    px = np.full(n, 100.0)
    low = np.full(n, 100.0)
    p = {"px": {"Si": px}, "low": {"Si": low.copy()}, "high": {"Si": px.copy()}, "seg": np.zeros(n, np.int64), "begin": begin}
    costs = pd.DataFrame({"half_spread_bps": [10.0], "broker_bps_side": [0.0], "taker_fee_bps": [0.0]},
                         index=pd.MultiIndex.from_tuples([("Si", "b")]))
    t = pd.DataFrame({"row": [0], "sign": [1.0]})
    cell = {"legs": [("Si", 1.0)], "h": 5}
    p["low"]["Si"][1:6] = 100.0 * (1 - 10 / 1e4)                     # touches the limit, never below
    assert ev.maker_fills(p, cell, t, costs, "b", 5)[0] == 0.0
    p["low"]["Si"][3] = 100.0 * (1 - 11 / 1e4)                       # strictly beyond
    assert ev.maker_fills(p, cell, t, costs, "b", 5)[0] == 1.0


def test_daily_ic_is_spearman():
    rng = np.random.default_rng(5)
    s, y = rng.normal(size=200), rng.normal(size=200)
    ic = ev.daily_ic(np.repeat(["d1", "d2"], 100), s, y)
    assert ic["d1"] == pytest.approx(st.spearmanr(s[:100], y[:100])[0])


def _runner():
    spec = importlib.util.spec_from_file_location("run_m2", ROOT / "scripts" / "run_m2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_control_and_reserve_locks(tmp_path, monkeypatch):
    m = _runner()
    with pytest.raises(HoldoutLocked):
        m.main(["open-reserve"])
    run = tmp_path / "runs"
    (run / "dev1").mkdir(parents=True)
    (run / "dev1" / "selected.json").write_text(json.dumps({"best_is_candidate": False}), encoding="utf-8")
    monkeypatch.setattr(m, "RUNS", run)
    monkeypatch.setattr(m, "HOLDOUT_LOG", tmp_path / "h.jsonl")
    monkeypatch.setattr(m, "check", lambda hashes: {"code_sha256": "x"})
    with pytest.raises(HoldoutLocked, match="NO-GO"):
        m.cmd_open_holdout(CFG, {"section_sha256": "s"}, "dev1")
    (tmp_path / "h.jsonl").write_text(json.dumps({"utc": "2026-10-28"}) + "\n", encoding="utf-8")
    with pytest.raises(HoldoutLocked, match="once"):
        m.cmd_open_holdout(CFG, {"section_sha256": "s"}, "dev1")


def test_periods_do_not_reach_the_reserve():
    assert pd.Timestamp(CFG["periods"]["control"][1]) < pd.Timestamp(CFG["periods"]["reserve_start"])
    assert pd.Timestamp(CFG["periods"]["dev"][1]) < pd.Timestamp(CFG["periods"]["control"][0])


def test_continuous_variant_pays_entry_and_forced_exit():
    n = 6
    p = {"px": {"Si": np.array([100.0, 100.0, 101.0, 102.0, 103.0, 103.0])}, "seg": np.array([1, 1, 1, 1, 2, 2]),
         "date": pd.DatetimeIndex(["2024-01-02"] * n), "close": {"Si": np.full(n, 100.0)}}
    sig = np.array([2.0, 2.0, 0.0, 0.0, 0.0, 0.0])            # long for rows 0-1, then flat
    row, s = ev.continuous(p, [("Si", 1.0)], sig, 1.0, 10.0, 1.0, ("2024-01-01", "2024-01-03"))
    # earns ln(101/100) + ln(102/101) - (entry + exit) x 5 bps
    assert row["entries"] == 1 and s.sum() == pytest.approx(np.log(1.02) - 10 / 1e4)
