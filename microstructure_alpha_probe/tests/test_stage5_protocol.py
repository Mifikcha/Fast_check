import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import stage5_protocol as protocol
from src.stage5_flow import add_signals, evaluate
from src.stage5_hypotheses import hayashi_yoshida, holm, simulate_orders


PROJECT = Path(__file__).resolve().parents[1]


def test_open_holdout_requires_unchanged_frozen_config(tmp_path):
    freeze_log, global_log, run = tmp_path / "freeze.jsonl", tmp_path / "holdout.jsonl", tmp_path / "run"
    hashes = {"config_file_sha256": "aaa", "section_sha256": "s1"}
    with pytest.raises(protocol.HoldoutLocked):
        protocol.open_holdout(run, hashes, freeze_log=freeze_log, global_log=global_log, code="c")
    protocol.freeze(hashes, log=freeze_log, code="c")
    with pytest.raises(protocol.HoldoutLocked):
        protocol.open_holdout(run, {**hashes, "section_sha256": "s2"}, freeze_log=freeze_log, global_log=global_log, code="c")
    assert not global_log.exists()
    first = protocol.open_holdout(run, hashes, freeze_log=freeze_log, global_log=global_log, code="c")
    assert first["opening_number"] == 1 and not first["protocol_violation"] and not first["code_changed_since_freeze"]
    second = protocol.open_holdout(run, hashes, freeze_log=freeze_log, global_log=global_log, code="d")
    assert second["protocol_violation"] and second["code_changed_since_freeze"]
    assert len(protocol.read_log(run / "holdout_log.jsonl")) == 2
    assert {"utc", "config_file_sha256", "code_sha256"} <= set(first)


def test_stage1_4_files_unchanged():
    recorded = json.loads((PROJECT / "tests" / "data" / "stage1_4_hashes.json").read_text(encoding="utf-8"))["files"]
    changed = [name for name, digest in recorded.items()
               if hashlib.sha256((PROJECT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest]
    assert not changed, changed


def test_conservative_maker_fill_rule():
    section = {"rules": {"h6": {"order_lifetime_s": 60, "markouts_s": [1], "pnl_markout_s": 1}},
               "base_latency_buffer_ms": 0, "fees_bps_per_side": {"maker": 2.0, "taker": 5.5}}
    book = {"ts": np.array([0, 10_000]), "valid": np.array([True, True]), "mid": np.array([100.05, 100.05]),
            "bp1": np.array([100.0, 100.0]), "ap1": np.array([100.1, 100.1]), "bs1": np.array([5.0, 5.0]), "as1": np.array([5.0, 5.0])}
    trades = {"ts": np.array([1000, 2000, 2500, 3000]), "side": np.array([-1, -1, -1, -1]), "size": np.array([1.0, 1.0, 10.0, 1.0]),
              "price": np.array([100.0, 99.9, 100.0, 99.9]), "rpi": np.array([0, 1, 0, 0])}
    (row,) = simulate_orders(book, trades, np.array([0]), np.array([1]), section)
    assert row["fill_ms_cons"] == 3000            # RPI print at 2 s ignored; first non-RPI sell strictly below the bid
    assert row["fill_ms_soft"] == 2500            # at-price volume 1 + 10 exceeds the 5 queued ahead
    (row,) = simulate_orders(book, {**trades, "side": -trades["side"]}, np.array([0]), np.array([1]), section)
    assert not row["filled_cons"] and not row["filled_soft"]     # buys never fill our bid


def test_hayashi_yoshida_detects_lead():
    rng = np.random.default_rng(0)
    tx = np.sort(rng.choice(np.arange(10**6, 10**9, 1000), 5000, replace=False))   # leader times (us)
    dx = rng.standard_normal(len(tx))
    ty, dy = tx + 50_000, dx.copy()                                               # follower 50 ms later
    assert hayashi_yoshida(tx, dx, ty - 50_000, dy) > 0.9
    assert hayashi_yoshida(tx, dx, ty, dy) < hayashi_yoshida(tx, dx, ty - 50_000, dy)


def test_holm_adjustment():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": np.nan})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    assert np.isnan(adj["d"])


def _panel(seed=0, n_sym=25, n_t=120):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sym):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n_t)))
        rows.append(pd.DataFrame({"time": np.arange(n_t) * 3_600_000, "symbol": f"S{s}", "buy": rng.uniform(1, 2, n_t),
                                  "sell": rng.uniform(1, 2, n_t), "close": close}))
    return pd.concat(rows, ignore_index=True)


def test_h7_standardisation_and_sort_do_not_look_ahead():
    section = {"h7": {"min_symbols_per_period": 20, "quintiles": 5}, "evaluation": {"newey_west_lags": 5},
               "fees_bps_per_side": {"taker": 5.5, "maker": 2.0}}
    panel = _panel()
    cut = 80 * 3_600_000
    changed = panel.copy()
    late = changed["time"] > cut
    changed.loc[late, "buy"] *= 50
    changed.loc[late, "close"] *= 1.5
    a, b = add_signals(panel, "1h", 30), add_signals(changed, "1h", 30)
    past = a["time"] <= cut
    cols = ["flow_z", "flow_orth"]
    pd.testing.assert_frame_equal(a.loc[past, cols].reset_index(drop=True), b.loc[past, cols].reset_index(drop=True))
    ra, sa = evaluate(a, "flow_z", 0, cut, "1h", section)
    rb, sb = evaluate(b, "flow_z", 0, cut, "1h", section)
    pd.testing.assert_series_equal(sa["long_short"], sb["long_short"])   # targets end at or before the cut
    assert sa["time"].max() + 2 * 3_600_000 <= cut
