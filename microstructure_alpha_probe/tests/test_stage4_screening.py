from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import PROJECT_ROOT
from src.move_ceiling import required_accuracy
from src.screening_analysis import (
    causal_rv, cost_table, move_points, phase_table, protected_hashes, rank_metric, required_accuracy_table,
    run_screening, select_finalists,
)
from src.screening_data import (
    MINUTE_MS, ApiError, BybitRest, EventLog, apply_ticker_message, assemble_klines, book_impact, fetch_symbol_klines,
    kline_windows, load_screening_config, select_universe, to_ms, write_immutable_parquet,
)


SECTION, _ = load_screening_config()


def _section(**period) -> dict:
    section = copy.deepcopy(SECTION)
    section["period"].update(period)
    return section


class FakeKlineApi:
    """Serves synthetic 1-minute klines newest -> oldest, like Bybit; can drop minutes."""

    def __init__(self, missing: set[int] | None = None, fail_first: int = 0, status: int = 429) -> None:
        self.calls: list[str] = []
        self.missing = missing or set()
        self.fail_first = fail_first
        self.status = status

    def __call__(self, url: str, timeout: float) -> tuple[int, str]:
        self.calls.append(url)
        if self.fail_first:
            self.fail_first -= 1
            return self.status, "rate limited"
        query = dict(pair.split("=") for pair in url.split("?", 1)[1].split("&"))
        start, end = int(query["start"]), int(query["end"])
        rows = []
        for ms in range(end, start - MINUTE_MS, -MINUTE_MS):   # newest first, inclusive bounds
            if ms in self.missing:
                continue
            price = 100 + (ms // MINUTE_MS) % 7
            rows.append([str(ms), str(price), str(price + 1), str(price - 1), str(price), "1", str(price)])
        return 200, json.dumps({"retCode": 0, "retMsg": "OK", "result": {"list": rows}})


def _client(tmp_path: Path, opener, sleeps: list[float] | None = None) -> BybitRest:
    sleeps = sleeps if sleeps is not None else []
    return BybitRest(SECTION["api"], EventLog(tmp_path / "events.jsonl"), opener=opener, sleep=sleeps.append,
                     clock=lambda: 0.0)


def test_kline_pagination_joins_windows_without_duplicates_or_gaps(tmp_path) -> None:
    section = _section(start_utc="2026-01-01T00:00:00Z", end_utc="2026-01-03T00:00:00Z", halves_split_utc="2026-01-02T00:00:00Z")
    api = FakeKlineApi()
    stats = fetch_symbol_klines(_client(tmp_path, api), section, "AAAUSDT", root=tmp_path)
    start, end = to_ms(section["period"]["start_utc"]), to_ms(section["period"]["end_utc"])
    assert stats["fetched"] == len(kline_windows(start, end, 1000)) == 3
    frame = assemble_klines("AAAUSDT", start, end, root=tmp_path)
    assert len(frame) == 2880 and not frame["missing"].any()
    assert frame["start_ms"].is_monotonic_increasing and frame["start_ms"].is_unique
    first = pd.read_parquet(sorted((tmp_path / "raw" / "klines" / "AAAUSDT").glob("*.parquet"))[0])
    assert first["start_ms"].iloc[0] > first["start_ms"].iloc[-1]   # stored as received: newest first


def test_resume_downloads_only_missing_parts_and_never_rewrites(tmp_path) -> None:
    section = _section(start_utc="2026-01-01T00:00:00Z", end_utc="2026-01-03T00:00:00Z", halves_split_utc="2026-01-02T00:00:00Z")
    api = FakeKlineApi()
    fetch_symbol_klines(_client(tmp_path, api), section, "AAAUSDT", root=tmp_path)
    parts = sorted((tmp_path / "raw" / "klines" / "AAAUSDT").glob("*.parquet"))
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in parts}
    parts[1].unlink()
    calls = len(api.calls)
    stats = fetch_symbol_klines(_client(tmp_path, api), section, "AAAUSDT", root=tmp_path)
    assert stats["fetched"] == 1 and stats["skipped"] == 2 and len(api.calls) == calls + 1
    for p in (parts[0], parts[2]):
        assert (p.read_bytes(), p.stat().st_mtime_ns) == before[p.name]
    with pytest.raises(FileExistsError):
        write_immutable_parquet(pd.DataFrame({"x": [1]}), parts[0], {})
    meta = json.loads(__import__("pyarrow.parquet", fromlist=["x"]).read_schema(parts[0]).metadata[b"stage4"])
    assert meta["request"]["params"]["symbol"] == "AAAUSDT" and "received_utc" in meta and meta["raw_response"]


def test_429_uses_exponential_backoff_and_logs(tmp_path) -> None:
    sleeps: list[float] = []
    api = FakeKlineApi(fail_first=3)
    client = _client(tmp_path, api, sleeps)
    reply = client.get("/v5/market/kline", {"category": "linear", "symbol": "A", "interval": "1",
                                            "start": 0, "end": 0, "limit": 1000})
    assert reply["response"]["retCode"] == 0
    events = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    retries = [e["sleep_s"] for e in events if e["event"] == "retry"]
    assert len(retries) == 3 and retries[0] < retries[1] < retries[2]
    assert all(e["status"] == 429 for e in events if e["event"] == "retry")
    assert all(any(abs(s - r) < 1e-3 for s in sleeps) for r in retries)   # the client really slept
    failing = _client(tmp_path, FakeKlineApi(fail_first=100, status=503), [])
    with pytest.raises(ApiError):
        failing.get("/v5/market/kline", {"start": 0, "end": 0})


def test_book_impact_on_manual_book_and_insufficient_depth() -> None:
    asks = [["100", "1"], ["101", "1"]]
    result = book_impact(asks, 150, 99.5)
    qty = 1 + 50 / 101
    assert result["vwap"] == pytest.approx(150 / qty)
    assert result["impact_vs_mid_bps"] == pytest.approx(1e4 * (150 / qty / 99.5 - 1))
    assert result["impact_beyond_touch_bps"] == pytest.approx(1e4 * (150 / qty / 100 - 1))
    bids = [["99", "1"], ["98", "2"]]
    sell = book_impact(bids, 50, 99.5)
    assert sell["impact_vs_mid_bps"] == pytest.approx(1e4 * (1 - 99 / 99.5)) and sell["impact_beyond_touch_bps"] == pytest.approx(0)
    assert book_impact(asks, 500, 99.5)["insufficient"]


def test_full_costs_by_scenario_charge_spread_and_impact_only_on_taker_sides() -> None:
    sd = pd.DataFrame({"symbol": ["A"], "median_spread_bps": [2.0],
                       **{f"impact_beyond_touch_median_bps_{n}": [v] for n, v in (("1000", 0.5), ("10000", 1.0), ("50000", 3.0))}})
    costs = cost_table(sd, ["A"], SECTION).set_index(["scenario", "notional_usd"])
    assert costs.at[("taker_taker", 10000.0), "total_cost_bps"] == pytest.approx(11 + 2 * (1.0 + 1.0))
    assert costs.at[("maker_taker", 10000.0), "total_cost_bps"] == pytest.approx(7.5 + 1 * (1.0 + 1.0))
    assert costs.at[("maker_maker", 50000.0), "total_cost_bps"] == pytest.approx(4.0)
    assert costs.at[("taker_taker", 50000.0), "total_cost_bps"] == pytest.approx(11 + 2 * (1.0 + 3.0))


def test_p_star_matches_stage3_function() -> None:
    phases = pd.DataFrame({"symbol": "A", "horizon_min": 60, "scope": "full", "regime": "all",
                           "phase": [0, 1, 2], "n": [200, 200, 200], "abs_move_mean": [20.0, 25.0, 30.0]})
    sd = pd.DataFrame({"symbol": ["A"], "median_spread_bps": [2.0],
                       **{f"impact_beyond_touch_median_bps_{n}": [1.0] for n in ("1000", "10000", "50000")}})
    table = required_accuracy_table(phases, cost_table(sd, ["A"], SECTION), SECTION)
    row = table.loc[(table["scenario"] == "taker_taker") & (table["notional_usd"] == 10000.0)].iloc[0]
    expected = np.median([required_accuracy(m, 4.0, 11.0) for m in (20.0, 25.0, 30.0)])
    assert row["p_star_median"] == pytest.approx(expected) == pytest.approx(0.5 + 15 / 50)
    tiny = phases.assign(abs_move_mean=1.0)
    unreachable = required_accuracy_table(tiny, cost_table(sd, ["A"], SECTION), SECTION)
    assert (unreachable.loc[unreachable["scenario"] == "taker_taker", "accuracy_class"] == "unreachable").all()


def _frame(n: int, missing: list[int] | None = None, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = to_ms("2026-01-01T00:00:00Z")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    frame = pd.DataFrame({"start_ms": start + np.arange(n) * MINUTE_MS, "close": close, "volume": 1.0})
    frame["missing"] = False
    if missing:
        frame.loc[missing, ["close", "volume"]] = np.nan
        frame.loc[missing, "missing"] = True
    return frame


def test_missing_minute_inside_interval_excludes_point() -> None:
    frame = _frame(200, missing=[50])
    start, end = int(frame["start_ms"].iloc[0]), int(frame["start_ms"].iloc[-1]) + MINUTE_MS
    points = move_points(frame, 15, np.arange(15), start_ms=start, end_ms=end, split_ms=end,
                         rv=np.full(200, np.nan), rv_edges=np.array([]))
    entries = (points["start_ms"] - start) // MINUTE_MS
    assert not entries.between(35, 50).any()      # [t, t+15] touches minute 50
    assert {34, 51} <= set(entries)
    phases = points["start_ms"] // MINUTE_MS % 15
    assert (phases == points["phase"]).all()
    for _, part in points.groupby("phase"):
        assert (np.diff(np.sort(part["start_ms"])) >= 15 * MINUTE_MS).all()


def test_volatility_regime_is_causal() -> None:
    frame = _frame(500, seed=3)
    rv = causal_rv(frame["close"].to_numpy(), 60)
    changed = frame["close"].to_numpy().copy()
    changed[301:] *= 1.2
    after = causal_rv(changed, 60)
    np.testing.assert_array_equal(rv[:301], after[:301])
    assert np.isnan(rv[59]) and np.isfinite(rv[60])


def _finalist_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbols = ["BTCUSDT", "ETHUSDT"] + [f"C{i}USDT" for i in range(10)]
    rows = []
    for i, s in enumerate(symbols):
        for scope, shift in (("full", 0.0), ("H1", 0.0), ("H2", 0.01 * (i % 3))):
            rows.append({"symbol": s, "scope": scope, "metric": 0.62 + 0.01 * i + shift, "best_horizon_min": 60})
    metrics = pd.DataFrame(rows)
    quality = pd.DataFrame({"symbol": symbols, "excluded_quality": [s == "C0USDT" for s in symbols]})
    sd = pd.DataFrame({"symbol": symbols, "missing_l1": False, "insufficient_depth_10000": [s == "C1USDT" for s in symbols],
                       "median_spread_bps": [5.0 if s == "C2USDT" else 1.0 for s in symbols],
                       "impact_vs_mid_median_bps_10000": [4.0 if s == "C3USDT" else 1.0 for s in symbols]})
    return metrics, quality, sd


def test_finalist_selection_is_deterministic_and_applies_rule() -> None:
    metrics, quality, sd = _finalist_inputs()
    table, payload = select_finalists(metrics, quality, sd, SECTION)
    again, payload2 = select_finalists(metrics.sample(frac=1, random_state=1), quality, sd, SECTION)
    assert payload == payload2
    names = [f["symbol"] for f in payload["finalists"]]
    assert names == ["C4USDT", "C5USDT", "C6USDT", "C7USDT", "C8USDT", "C9USDT"]
    assert [b["symbol"] for b in payload["benchmarks"]] == ["BTCUSDT", "ETHUSDT"]
    reasons = table.set_index("symbol")["rejection_reasons"]
    assert "excluded_quality" in reasons["C0USDT"] and "insufficient_depth" in reasons["C1USDT"]
    assert "median_spread_above_limit" in reasons["C2USDT"] and "impact_above_limit" in reasons["C3USDT"]
    # a symbol missing one half, or shifting rank too much, is not a finalist
    shifted = metrics.copy()
    shifted.loc[(shifted["symbol"] == "C4USDT") & (shifted["scope"] == "H2"), "metric"] = np.nan
    shifted.loc[(shifted["symbol"] == "C5USDT") & (shifted["scope"] == "H2"), "metric"] = 5.0
    section = copy.deepcopy(SECTION)
    section["finalists"]["max_rank_shift_between_halves"] = 2
    _, payload3 = select_finalists(shifted, quality, sd, section)
    assert {"C4USDT", "C5USDT"}.isdisjoint(f["symbol"] for f in payload3["finalists"])


def test_rank_metric_uses_high_vol_taker_base_notional_and_rank_horizons() -> None:
    rows = []
    for h, p in ((15, 0.50), (30, 0.70), (60, 0.65), (120, 0.68)):
        rows.append({"symbol": "A", "horizon_min": h, "scope": "full", "regime": "high", "scenario": "taker_taker",
                     "notional_usd": 10000.0, "p_star_median": p, "insufficient": False})
    rows.append({"symbol": "A", "horizon_min": 60, "scope": "full", "regime": "high", "scenario": "taker_taker",
                 "notional_usd": 1000.0, "p_star_median": 0.40, "insufficient": False})
    metric = rank_metric(pd.DataFrame(rows), SECTION)
    assert metric.iloc[0]["metric"] == pytest.approx(0.65) and metric.iloc[0]["best_horizon_min"] == 60


def test_universe_filters_listing_contract_and_ranks_by_turnover() -> None:
    def inst(symbol, launch, quote="USDT", ctype="LinearPerpetual", status="Trading"):
        return {"symbol": symbol, "contractType": ctype, "status": status, "quoteCoin": quote,
                "launchTime": str(to_ms(launch)), "priceFilter": {"tickSize": "0.1"}, "lotSizeFilter": {"qtyStep": "0.001"}}
    instruments = [inst("BTCUSDT", "2020-01-01"), inst("NEWUSDT", "2026-07-01"), inst("OLDUSDT", "2021-01-01"),
                   inst("BTCPERP", "2020-01-01", quote="USDC"), inst("DEADUSDT", "2021-01-01", status="Closed")]
    tickers = [{"symbol": "BTCUSDT", "turnover24h": "10"}, {"symbol": "NEWUSDT", "turnover24h": "100"},
               {"symbol": "OLDUSDT", "turnover24h": "50"}]
    section = copy.deepcopy(SECTION)
    section["universe"]["top_n"] = 1
    section["universe"]["always_include"] = ["BTCUSDT"]
    universe = select_universe(instruments, tickers, section)
    assert universe["symbol"].tolist() == ["OLDUSDT", "BTCUSDT"]
    assert universe["selected_by"].tolist() == ["top_n", "always_include"]


def test_ticker_delta_merges_onto_snapshot() -> None:
    state: dict = {}
    apply_ticker_message(state, {"topic": "tickers.BTCUSDT", "type": "snapshot", "ts": 1,
                                 "data": {"symbol": "BTCUSDT", "bid1Price": "100", "ask1Price": "100.1",
                                          "bid1Size": "1", "ask1Size": "2"}}, 10)
    apply_ticker_message(state, {"topic": "tickers.BTCUSDT", "type": "delta", "ts": 2,
                                 "data": {"symbol": "BTCUSDT", "ask1Price": "100.2"}}, 20)
    assert state["BTCUSDT"]["bid"] == 100 and state["BTCUSDT"]["ask"] == 100.2 and state["BTCUSDT"]["recv_ns"] == 20


def _synthetic_root(tmp_path: Path, section: dict) -> tuple[Path, Path]:
    root = tmp_path / "screening"
    symbols = ["BTCUSDT", "ETHUSDT", "AAAUSDT"]
    universe = pd.DataFrame({"symbol": symbols, "tick_size": [0.1, 0.01, 0.001], "turnover24h": [3, 2, 1]})
    (root / "universe" / "x").mkdir(parents=True)
    universe.to_csv(root / "universe" / "x" / "universe.csv", index=False)
    start, end = to_ms(section["period"]["start_utc"]), to_ms(section["period"]["end_utc"])
    rng = np.random.default_rng(7)
    for i, symbol in enumerate(symbols):
        ms = np.arange(start, end, MINUTE_MS)
        price = (100 + 10 * i) * np.exp(np.cumsum(rng.normal(0, 8e-4 * (i + 1), len(ms))))
        frame = pd.DataFrame({"start_ms": ms, "open": price, "high": price, "low": price, "close": price,
                              "volume": 1.0, "turnover": price})
        write_immutable_parquet(frame, root / "raw" / "klines" / symbol / f"w-{start}-{end}.parquet", {})
    rec = root / "l1" / "r1"
    (rec / "ticker_samples").mkdir(parents=True)
    (rec / "orderbook").mkdir()
    (rec / "recording_manifest.json").write_text(json.dumps({"planned_hours": 48, "smoke": False}), encoding="utf-8")
    seconds = np.arange(3600) * 1000 + start
    ticks = []
    for symbol, mid, tick in zip(symbols, (100.0, 110.0, 120.0), (0.1, 0.01, 0.001)):
        ticks.append(pd.DataFrame({"second_utc_ms": seconds, "symbol": symbol, "bid": mid - tick / 2, "ask": mid + tick / 2}))
    pd.concat(ticks).to_parquet(rec / "ticker_samples" / "part-000000.parquet")
    books = []
    for symbol, mid, tick in zip(symbols, (100.0, 110.0, 120.0), (0.1, 0.01, 0.001)):
        levels = lambda sign: [[str(mid + sign * (tick / 2 + k * tick)), "1000"] for k in range(50)]
        raw = json.dumps({"retCode": 0, "result": {"s": symbol, "b": levels(-1), "a": levels(1), "ts": start}})
        books += [{"symbol": symbol, "raw": raw, "received_utc_ms": start + k} for k in range(3)]
    pd.DataFrame(books).to_parquet(rec / "orderbook" / "part-000000.parquet")
    return root, rec


def test_end_to_end_run_leaves_stage1_3_files_untouched(tmp_path) -> None:
    section = _section(start_utc="2026-01-01T00:00:00Z", end_utc="2026-01-21T00:00:00Z", halves_split_utc="2026-01-11T00:00:00Z")
    section["horizons_min"] = [5, 15, 30, 60]
    section["finalists"]["rank_horizons_min"] = [30, 60]
    section["finalists"]["count"] = 1
    section["quality"]["min_nonoverlap_points"] = 20
    config = tmp_path / "stage4.yaml"
    config.write_text(yaml.safe_dump({"stage4_screening": section}), encoding="utf-8")
    root, rec = _synthetic_root(tmp_path, section)
    before = protected_hashes(PROJECT_ROOT)
    output = run_screening(config_path=config, root=root, runs_root=tmp_path / "runs", universe_path=root / "universe" / "x" / "universe.csv",
                           recording=rec)
    assert protected_hashes(PROJECT_ROOT) == before
    for name in ("universe.csv", "kline_quality.csv", "spread_depth.csv", "move_by_symbol.csv",
                 "required_accuracy_by_symbol.csv", "halves_stability.csv", "finalists.json", "sanity_checks.json",
                 "screening_manifest.json", "screening_report.md"):
        assert (output / name).exists(), name
    assert len(list((output / "plots").glob("*.png"))) == 5
    sanity = json.loads((output / "sanity_checks.json").read_text(encoding="utf-8"))
    assert sanity["stage1_3_hashes"]["passed"] and sanity["impact_monotone"]["passed"] and sanity["spread_at_least_one_tick"]["passed"]
    params = json.loads((output / "screening_params.json").read_text(encoding="utf-8"))
    assert params["section_sha256"] == load_screening_config(config)[1]["section_sha256"]
    finalists = json.loads((output / "finalists.json").read_text(encoding="utf-8"))
    assert [b["symbol"] for b in finalists["benchmarks"]] == ["BTCUSDT", "ETHUSDT"]
    report = (output / "screening_report.md").read_text(encoding="utf-8")
    assert "не найденная стратегия" in report and "Survivorship" in report


def _fake_recording(tmp_path: Path, seconds: np.ndarray) -> Path:
    from src.screening_data import PartWriter
    rec = tmp_path / "l1" / "rec"
    rec.mkdir(parents=True)
    (rec / "recording_manifest.json").write_text(json.dumps({"planned_hours": 1.0, "symbols": ["BTCUSDT"], "smoke": False}),
                                                 encoding="utf-8")
    (rec / "segments").mkdir()
    (rec / "segments" / "segment_00.json").write_text("{}", encoding="utf-8")
    writer = PartWriter(rec / "ticker_samples", 900)
    for ms in seconds:
        writer.append({"second_utc_ms": int(ms), "symbol": "BTCUSDT", "bid": 100.0, "ask": 100.1})
    writer.flush()
    (rec / "status.json").write_text(json.dumps({"status": "recording", "updated_utc": "x"}), encoding="utf-8")
    return rec


def test_coverage_counts_recorded_seconds_and_lists_gaps() -> None:
    from src.screening_data import coverage_from_seconds
    start = to_ms("2026-01-01T00:00:00Z")
    seconds = np.r_[start + np.arange(1800) * 1000, start + 7200_000 + np.arange(900) * 1000]
    coverage = coverage_from_seconds(np.r_[seconds, seconds[:10]])   # duplicates do not add coverage
    assert coverage["covered_h"] == pytest.approx(0.75)
    assert coverage["span_h"] == pytest.approx((7200 + 899) / 3600)
    assert len(coverage["gaps"]) == 1 and coverage["gaps"][0]["duration_h"] == pytest.approx((7200 - 1799) / 3600)


def test_resume_plans_remaining_coverage_and_appends_without_rewriting(tmp_path) -> None:
    from src.screening_data import PartWriter, plan_resume, write_checkpoint
    start = to_ms("2026-01-01T00:00:00Z")
    rec = _fake_recording(tmp_path, start + np.arange(1800) * 1000)
    plan = plan_resume(rec)
    assert plan["segment"] == 1 and plan["covered_h"] == pytest.approx(0.5) and plan["remaining_h"] == pytest.approx(0.5)
    assert plan["previous_status"] == "recording"
    original = {p.name: p.read_bytes() for p in (rec / "ticker_samples").glob("*.parquet")}
    writer = PartWriter(rec / "ticker_samples", 900, prefix="part-s01", allow_existing=True)
    for ms in start + 3600_000 + np.arange(900) * 1000:
        writer.append({"second_utc_ms": int(ms), "symbol": "BTCUSDT", "bid": 100.0, "ask": 100.1})
    write_checkpoint(rec, [writer], {"segment": 1})   # hourly checkpoint publishes buffered rows
    assert not writer.rows and (rec / "checkpoint.json").exists()
    assert {p.name: p.read_bytes() for p in (rec / "ticker_samples").glob("*.parquet") if p.name in original} == original
    assert any(p.name.startswith("part-s01-") for p in (rec / "ticker_samples").glob("*.parquet"))
    assert plan_resume(rec)["covered_h"] == pytest.approx(0.75)


def test_l1_duration_is_covered_time_not_span(tmp_path) -> None:
    from src.screening_data import l1_metrics
    start = to_ms("2026-01-01T00:00:00Z")
    rec = _fake_recording(tmp_path, np.r_[start + np.arange(1800) * 1000, start + 7200_000 + np.arange(1800) * 1000])
    (rec / "orderbook").mkdir()
    universe = pd.DataFrame({"symbol": ["BTCUSDT"], "tick_size": [0.1]})
    _, _, info = l1_metrics(rec, universe, SECTION)
    assert info["ticker_duration_h"] == pytest.approx(1.0) and info["ticker_span_h"] > 2
    assert len(info["ticker_gaps"]) == 1


def test_resume_numbers_segments_after_the_highest_existing_one(tmp_path) -> None:
    from src.screening_data import plan_resume
    rec = _fake_recording(tmp_path, to_ms("2026-01-01T00:00:00Z") + np.arange(60) * 1000)
    (rec / "segments" / "segment_00.json").unlink()            # recording created before segment files existed
    (rec / "segments" / "segment_01.json").write_text("{}", encoding="utf-8")
    assert plan_resume(rec)["segment"] == 2
