from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import PROJECT_ROOT, load_config
from src.long_collection import create_experiment
from src.move_ceiling import (
    accuracy_class, continuous_grid, empirical_required_accuracy, fit_regime_edges, horizon_points,
    load_ceiling_config, oracle_taker_bps, phase_offsets, prepare_grid, regime_variables,
    render_ceiling_report, required_accuracy, run_ceiling,
)


SECTION, _ = load_ceiling_config()


def _section(**overrides) -> dict:
    section = copy.deepcopy(SECTION)
    section.update(overrides)
    return section


def _frame(start: str, seconds: int, *, seed: int = 0, session: str = "s") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=seconds, freq="1s", tz="UTC")
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 2e-4, seconds)))
    return pd.DataFrame({
        "timestamp": times, "session_id": session, "mid": mid, "best_bid": mid - 0.005, "best_ask": mid + 0.005,
        "spread_bps": 1e4 * 0.01 / mid, "realized_vol_60s": np.nan, "obi_5": rng.uniform(-1, 1, seconds),
        "book_valid": True, "usable": True, "gap_or_resync_interval": False,
        "source_missing": False, "source_overlap": False,
    })


def test_phase_offsets_cover_all_short_and_cap_long_horizons() -> None:
    assert phase_offsets(30, 60).tolist() == list(range(30))
    long = phase_offsets(3600, 60)
    assert len(long) == 60 and long[0] == 0 and np.all(np.diff(long) == 60)
    assert len(phase_offsets(120, 60)) == 60


def test_points_are_non_overlapping_within_each_phase() -> None:
    section = _section(horizons_s=[30, 120])
    grid = continuous_grid([_frame("2026-01-01", 3 * 3600)])
    prepared, _ = prepare_grid(grid, section)
    mask = np.ones(len(prepared), dtype=bool)
    edges = fit_regime_edges(prepared, mask, section)
    for h in (30, 120):
        offsets = phase_offsets(h, 60)
        points = horizon_points(prepared, h, offsets, mask, edges, section)
        epoch = pd.DatetimeIndex(points["timestamp"]).asi8 // 1_000_000_000
        assert set(np.unique(points["phase"])) == set(offsets.tolist())
        assert np.all(epoch % h == points["phase"].to_numpy())
        for _, part in points.groupby("phase"):
            gaps = np.diff(np.sort(pd.DatetimeIndex(part["timestamp"]).asi8 // 1_000_000_000))
            assert np.all(gaps >= h) and np.all(gaps % h == 0)


def test_oracle_gross_formula_and_sign() -> None:
    right, wrong = oracle_taker_bps(99, 101, 104, 106)
    assert right == pytest.approx(1e4 * np.log(104 / 101))
    assert wrong == pytest.approx(1e4 * np.log(99 / 106))
    right, wrong = oracle_taker_bps(99, 101, 94, 96)  # price fell: short is right
    assert right == pytest.approx(1e4 * np.log(99 / 96)) and right > 0
    right, _ = oracle_taker_bps(99, 101, 99, 101)  # no move: lose the full spread
    assert right == pytest.approx(1e4 * np.log(99 / 101))
    assert right >= -(1e4 * 2 / 100 + 1e4 * 2 / 100)


def test_required_accuracy_hand_examples_and_unreachable() -> None:
    bands = SECTION["required_accuracy_bands"]
    assert required_accuracy(120, 1, 11) == pytest.approx(0.55)
    assert accuracy_class(0.55, bands) == "realistic"
    assert required_accuracy(40, 1, 11) == pytest.approx(0.65)
    assert accuracy_class(0.65, bands) == "practically_unreachable"
    assert accuracy_class(0.58, bands) == "hard"
    p = required_accuracy(10, 1, 11)
    assert p == pytest.approx(1.1) and accuracy_class(p, bands) == "unreachable"
    assert np.isinf(required_accuracy(0.0, 1, 0)) and accuracy_class(np.inf, bands) == "unreachable"
    assert empirical_required_accuracy(9, -11, 0) == pytest.approx(0.55)
    assert empirical_required_accuracy(9, -11, 11) == pytest.approx(1.1)


def test_target_crosses_midnight_and_next_day_gap_excludes_point() -> None:
    section = _section(horizons_s=[3600])
    day1 = _frame("2026-01-01T21:00:00Z", 3 * 3600, seed=1)
    day2 = _frame("2026-01-02T00:00:00Z", 3 * 3600, seed=2)
    grid = continuous_grid([day1, day2])
    prepared, _ = prepare_grid(grid, section)
    entry = pd.Timestamp("2026-01-01T23:30:00Z")
    row = prepared.loc[prepared["timestamp"] == entry].iloc[0]
    expected = day2.loc[day2["timestamp"] == entry + pd.Timedelta(hours=1), "mid"].iloc[0]
    assert row["future_mid_3600s"] == pytest.approx(expected)
    assert bool(row["eligible_3600s"])
    mask = np.ones(len(prepared), dtype=bool)
    edges = fit_regime_edges(prepared, mask, section)
    points = horizon_points(prepared, 3600, np.arange(3600), mask, edges, section)
    assert points.loc[points["timestamp"] == entry, "day"].iloc[0] == "2026-01-01"  # day of entry

    gap = day2.loc[~day2["timestamp"].between("2026-01-02T00:10:00Z", "2026-01-02T00:10:05Z")]
    prepared, _ = prepare_grid(continuous_grid([day1, gap]), section)
    row = prepared.loc[prepared["timestamp"] == entry].iloc[0]
    assert bool(row["source_missing"]) is False and not bool(row["eligible_3600s"])
    missing = prepared.loc[prepared["timestamp"] == pd.Timestamp("2026-01-02T00:10:02Z")].iloc[0]
    assert bool(missing["source_missing"])
    touching = prepared.loc[prepared["timestamp"] == pd.Timestamp("2026-01-01T23:09:00Z")].iloc[0]
    assert not bool(touching["eligible_3600s"])  # endpoint 00:09 = start of the -60 s buffer of 00:10
    clear = prepared.loc[prepared["timestamp"] == pd.Timestamp("2026-01-01T23:08:59Z")].iloc[0]
    assert bool(clear["eligible_3600s"])
    before = prepared.loc[prepared["timestamp"] == pd.Timestamp("2026-01-01T22:00:00Z")].iloc[0]
    assert bool(before["eligible_3600s"])


def test_regime_variables_do_not_look_ahead() -> None:
    section = _section()
    grid = continuous_grid([_frame("2026-01-01", 4000, seed=3)])
    grid["realized_vol_60s"] = 0.001
    original = regime_variables(grid, section)
    changed = grid.copy()
    cut = 2500
    changed.loc[cut + 1:, "mid"] *= 1.05
    changed.loc[cut + 1:, "obi_5"] = -changed.loc[cut + 1:, "obi_5"]
    changed.loc[cut + 1:, "realized_vol_60s"] = 0.5
    after = regime_variables(changed, section)
    pd.testing.assert_frame_equal(original.iloc[: cut + 1], after.iloc[: cut + 1])
    assert np.isfinite(original.loc[cut, "rv_900s"])
    assert not np.allclose(original["rv_900s"].iloc[cut + 2:cut + 900], after["rv_900s"].iloc[cut + 2:cut + 900])


def test_buffers_cover_whole_interval_t_to_t_plus_h() -> None:
    section = _section(horizons_s=[100], exclusion_before_s=60, exclusion_after_s=60)
    frame = _frame("2026-01-01", 1200, seed=4)
    frame.loc[500, "book_valid"] = False
    prepared, intervals = prepare_grid(continuous_grid([frame]), section)
    eligible = prepared["eligible_100s"].to_numpy(bool)
    assert not eligible[340:561].any()  # [t, t+100] touches the buffered [440, 560]
    assert eligible[339] and eligible[561]
    assert intervals.loc[intervals["reason"] == "book_invalid", "duration_s"].sum() == 1


def _make_experiment(tmp_path: Path) -> tuple[dict, Path]:
    now = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    manifest = create_experiment(tmp_path / "data", days=7, symbol="BTCUSDT", now=now)
    raw, processed = tmp_path / "data" / "raw", tmp_path / "data" / "processed"
    session = "s1"
    start, end = pd.Timestamp("2026-01-01T12:00:00Z"), pd.Timestamp("2026-01-03T01:00:00Z")
    (manifest.parent / "sessions" / f"{session}.json").write_text(json.dumps({"session_id": session}), encoding="utf-8")
    directory = raw / "sessions" / session
    directory.mkdir(parents=True)
    (directory / "session_start.json").write_text(json.dumps({"start_utc_ns": start.value}), encoding="utf-8")
    (directory / "session_end.json").write_text(json.dumps({"end_utc_ns": end.value, "status": "complete"}), encoding="utf-8")
    table = _frame(str(start), int((end - start).total_seconds()) + 1, seed=5, session=session)
    table["realized_vol_60s"] = np.sqrt((np.log(table["mid"]).diff() ** 2).rolling(60, min_periods=60).sum())
    table.loc[50_000:50_010, "book_valid"] = False  # 2026-01-02 01:53
    (processed / session).mkdir(parents=True)
    table.drop(columns=["source_missing", "source_overlap"]).to_parquet(processed / session / "research_table.parquet")
    config = load_config()
    config["paths"] = {"raw_dir": str(raw), "processed_dir": str(processed), "runs_dir": str(tmp_path / "runs")}
    return config, manifest


def _tree_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_run_writes_new_folder_and_leaves_existing_files_untouched(tmp_path) -> None:
    config, manifest = _make_experiment(tmp_path)
    old = tmp_path / "runs" / f"long_{manifest.parent.name}" / "analyses" / "old"
    old.mkdir(parents=True)
    pd.DataFrame({"day": ["2026-01-02"], "model": ["frozen_ridge30_signal"], "horizon_s": [30],
                  "sign_accuracy": [0.48], "absolute_expected_move_bps": [2.0]}).to_csv(old / "horizon_comparison.csv", index=False)
    pd.DataFrame({"day": ["2026-01-02"], "invalid_duration_s": [11], "excluded_buffered_duration_s": [131]}).to_csv(
        old / "data_quality_by_day.csv", index=False)
    section = _section(horizons_s=[30, 60, 300], minimum_cell_n=10)
    ceiling = tmp_path / "ceiling.yaml"
    ceiling.write_text(yaml.safe_dump({"stage3_ceiling": section}), encoding="utf-8")
    frozen = PROJECT_ROOT / "configs" / "confirmatory_ridge30.yaml"
    pilot = PROJECT_ROOT / "configs" / "pilot.yaml"
    before = {"frozen": hashlib.sha256(frozen.read_bytes()).hexdigest(), "pilot": hashlib.sha256(pilot.read_bytes()).hexdigest(),
              "runs": _tree_hashes(tmp_path / "runs"), "data": _tree_hashes(tmp_path / "data")}
    output = run_ceiling(config, manifest, ceiling_config=ceiling)
    after = {"frozen": hashlib.sha256(frozen.read_bytes()).hexdigest(), "pilot": hashlib.sha256(pilot.read_bytes()).hexdigest(),
             "runs": {k: v for k, v in _tree_hashes(tmp_path / "runs").items() if "ceiling" not in k},
             "data": _tree_hashes(tmp_path / "data")}
    assert before == after
    assert output.parent.name == "ceiling"
    for name in ("move_distribution.csv", "oracle_ceiling.csv", "required_accuracy.csv", "regime_volatility.csv",
                 "regime_hour.csv", "regime_obi_tails.csv", "regime_edges.json", "excluded_intervals.csv",
                 "sanity_checks.json", "ceiling_manifest.json", "ceiling_report.md"):
        assert (output / name).exists(), name
    assert len(list((output / "plots").glob("*.png"))) == 6
    manifest_data = json.loads((output / "ceiling_manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["section_sha256"] == load_ceiling_config(ceiling)[1]["section_sha256"]
    assert [d["day"] for d in manifest_data["days"]] == ["2026-01-02"]
    sanity = json.loads((output / "sanity_checks.json").read_text(encoding="utf-8"))
    assert sanity["oracle_lower_bound"]["violations"] == 0
    exclusion = pd.read_csv(output / "exclusion_by_day.csv")
    assert exclusion.loc[0, "source_invalid_s"] == 11
    moves = pd.read_csv(output / "move_distribution.csv")
    assert set(moves["scope"]) == {"week", "day"}
    report = (output / "ceiling_report.md").read_text(encoding="utf-8")
    before_render = report
    render_ceiling_report(output)
    assert (output / "ceiling_report.md").read_text(encoding="utf-8") == before_render
    assert "не найденная стратегия" in report
