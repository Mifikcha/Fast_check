import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import book, carry, ceiling, costs, iss, protocol, sessions  # noqa: E402
from src.common import REPO, HoldoutLocked, guard, load_config, stage_module  # noqa: E402

CFG = load_config()[0]


def _candles(stamps, closes, secid="SiZ4"):
    return pd.DataFrame({"begin": pd.to_datetime(stamps), "close": closes, "volume": 1.0, "secid": secid})


def test_no_move_across_clearing_night_or_contract():
    # 13:55-13:59 before the 14:00 clearing, 14:05-14:09 after; next day another contract
    day1 = [f"2024-10-01 13:5{m}" for m in range(5, 10)] + [f"2024-10-01 14:0{m}" for m in range(5, 10)]
    day2 = [f"2024-10-02 10:0{m}" for m in range(5)]
    c = pd.concat([_candles(day1, np.arange(100, 110.0)), _candles(day2, np.arange(200, 205.0), "SiH5")])
    g = sessions.minute_grid(c, CFG["sessions_msk"])
    sa = stage_module("microstructure_alpha_probe", "screening_analysis")
    pts = sa.move_points(g, 3, np.arange(3), start_ms=0, end_ms=2**62, split_ms=2**61, rv=np.full(len(g), np.nan), rv_edges=np.array([]))
    assert len(pts) > 0
    ms = g.set_index("start_ms")
    for t in pts["start_ms"]:
        a, b = ms.loc[t], ms.loc[t + 3 * 60_000]
        assert a["segment"] == b["segment"] and a["secid"] == b["secid"]
    r = sessions.segment_returns(g)
    first_after_clearing = g.index[g["begin"] == pd.Timestamp("2024-10-01 14:05")][0]
    assert np.isnan(r[first_after_clearing])
    assert np.nanmax(np.abs(r)) < 0.02          # the 109 -> 200 contract jump never becomes a return


def test_roll_five_trading_days_before_expiry():
    cal = pd.bdate_range("2024-09-01", "2024-12-31")
    chain = pd.DataFrame({"secid": ["SiZ4", "SiH5"], "expiration_date": pd.to_datetime(["2024-12-19", "2025-03-20"])})
    rolls = iss.roll_dates(chain, cal, 5)
    assert rolls["SiZ4"] == cal[cal.searchsorted(pd.Timestamp("2024-12-19")) - 5]
    w = iss.active_windows(chain, rolls, "2024-10-01", "2025-01-31")
    assert w.loc[0, "till"] == rolls["SiZ4"] - pd.Timedelta(days=1) and w.loc[1, "from"] == rolls["SiZ4"]


def test_p_star_is_stage3_function():
    mc = stage_module("microstructure_alpha_probe", "move_ceiling")
    summary = pd.DataFrame({"symbol": ["Si"] * 2, "abs_move_mean_median": [4.0, 0.5]})
    cost = pd.DataFrame({"instrument": ["Si"], "broker": ["b0"], "taker_taker": [2.0], "maker_taker": [1.0], "maker_maker": [0.0]})
    t = ceiling.p_star_table(summary, cost)
    mt = t[t["scenario"] == "maker_taker"]["p_star"].to_numpy()
    assert np.allclose(mt, mc.required_accuracy([4.0, 0.5], [0, 0], 1.0)) and np.allclose(mt, [0.625, 1.5])
    assert t[t["scenario"] == "maker_taker"]["unreachable"].tolist() == [False, True]


@pytest.mark.parametrize("d, expected", [(0.05, 0.0), (-0.1, -0.013), (0.15, 0.063), (-0.25, -0.1305), (0.4, 0.1305)])
def test_funding_formula_guide_examples(d, expected):
    # MOEX guide, USDRUBF: K1 = 0.1%, K2 = 0.15%, underlying 87 RUB
    assert carry.funding_rule(d, 0.001 * 87, 0.0015 * 87) == pytest.approx(expected)


def test_costs_maker_zero_taker_by_group_broker_by_scenario():
    c = CFG["costs"]
    rt = costs.round_trips(c, "Валюта", 100_000.0, 0.05, {"rub": 1.0})
    assert costs.side_bps(c, "Валюта", 100_000.0, {"rub": 0.0}, taker=False) == 0.0
    assert rt["maker_maker"] == pytest.approx(2 * 0.1)                     # 1 RUB on 100 000 = 0.1 bps per side
    assert rt["maker_taker"] == pytest.approx(0.462 + 0.05 + 2 * 0.1)
    assert rt["taker_taker"] == pytest.approx(2 * (0.462 + 0.05 + 0.1))
    assert costs.broker_bps({"pct": 0.025}, 1.0) == pytest.approx(2.5)
    assert costs.fee_group("Акции", True) == "perp_stock" and c["taker_fee_pct"]["perp_stock"] == 0.03


def test_volatility_regime_edges_are_causal():
    begin = pd.Series(pd.date_range("2024-01-01", periods=60 * 24 * 90, freq="min"))
    rv = np.random.default_rng(1).random(len(begin))
    e1 = ceiling.monthly_edges(begin, rv, [0.333, 0.667])
    rv2 = rv.copy()
    rv2[begin >= "2024-03-01"] *= 100                                       # change the last month only
    e2 = ceiling.monthly_edges(begin, rv2, [0.333, 0.667])
    assert np.isnan(e1.loc[0, "lo"])
    pd.testing.assert_frame_equal(e1, e2)                                   # edges of month m never see month m


def test_holdout_is_never_read():
    with pytest.raises(HoldoutLocked):
        guard("2026-08-01", CFG)
    guard("2026-07-31", CFG)
    with pytest.raises(HoldoutLocked):
        iss.candles(None, "SiU6", pd.Timestamp("2026-07-01"), pd.Timestamp("2026-08-03"), CFG)
    with pytest.raises(HoldoutLocked):
        protocol.open_holdout()


def test_freeze_detects_changes(tmp_path):
    log, h = tmp_path / "f.jsonl", {"config_file_sha256": "a", "section_sha256": "s1"}
    with pytest.raises(HoldoutLocked):
        protocol.check_frozen(h, log=log, code="c")
    protocol.freeze(h, log=log, code="c")
    protocol.check_frozen(h, log=log, code="c")
    with pytest.raises(HoldoutLocked):
        protocol.check_frozen({**h, "section_sha256": "s2"}, log=log, code="c")
    with pytest.raises(HoldoutLocked):
        protocol.check_frozen(h, log=log, code="c2")


def test_bbo_skips_aggressive_orders():
    t = pd.DataFrame({"TYPE": ["B", "S", "B", "S", "B", "S"], "PRICE": [99.0, 101.0, 101.0, 101.0, 100.0, 102.0],
                      "VOLUME": [5.0, 3.0, 1.0, 1.0, 2.0, 4.0], "ms": [1, 1, 2, 2, 3, 4],
                      "deal": [False, False, False, True, False, False]})
    q, d = book.bbo(t)
    last = q.iloc[-1]
    assert (last["bid"], last["bid_sz"], last["ask"], last["ask_sz"]) == (100.0, 2.0, 102.0, 4.0)
    assert d.iloc[0]["price"] == 101.0 and d.iloc[0]["ask"] == 101.0      # the deal happened at the ask


def test_other_stages_unchanged():
    snap = json.loads((ROOT / "tests" / "data" / "other_stage_snapshot.json").read_text(encoding="utf-8"))
    changed = [f for f, d in snap["tracked"].items()
               if not (REPO / f).exists() or hashlib.sha256((REPO / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != d]
    assert not changed, changed[:10]
    tracked = set(snap["tracked"])
    for d, want in snap["digests"].items():
        items = []
        for dp, dn, fn in os.walk(REPO / d):
            dn[:] = [x for x in dn if x not in {"__pycache__", ".pytest_cache"}]
            for f in fn:
                rel = Path(dp, f).relative_to(REPO).as_posix()
                if rel not in tracked:
                    st = os.stat(REPO / rel)
                    items.append((rel, st.st_size, st.st_mtime_ns))
        items.sort()
        assert len(items) == want["n"], (d, len(items), want["n"])
        assert hashlib.sha256(json.dumps(items).encode()).hexdigest() == want["sha256"], d


def test_dividend_adjustment_moves_to_previous_trading_day(monkeypatch):
    days = pd.DatetimeIndex(["2025-07-17", "2025-07-18", "2025-07-21"])
    d = pd.DataFrame({"date": pd.to_datetime(["2025-07-18", "2025-07-19", "2025-07-20"]), "value": [34.84, 1.0, 2.0]})
    monkeypatch.setattr(carry, "load", lambda name: d)
    adj = carry.dividend_adjustment("SBERF", days)
    assert adj.tolist() == [0.0, 34.84 + 3.0, 0.0]      # Saturday/Sunday record dates count on Friday


def test_costs_finam_base_broker():
    c = CFG["costs"]
    assert c["base_broker"] == "b_finam0.45" and c["broker_scenarios"]["b_finam0.45"] == {"rub": 0.45}
    assert CFG["ceiling"]["criterion"]["broker"] == c["base_broker"] == CFG["book"]["criterion"]["broker"]
