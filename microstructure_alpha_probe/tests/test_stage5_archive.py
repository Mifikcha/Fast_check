import json

import numpy as np
import pandas as pd

from src import stage5_archive as archive


def msg(kind, u, ts, bids, asks):
    return json.dumps({"topic": "orderbook.200.X", "type": kind, "ts": ts, "cts": ts - 1,
                       "data": {"s": "X", "b": bids, "a": asks, "u": u, "seq": u * 10}})


def test_replay_snapshot_delta_gap_and_crossed():
    lines = [
        msg("snapshot", 1, 1000, [["100.0", "1"], ["99.9", "2"]], [["100.1", "3"], ["100.2", "4"]]),
        msg("delta", 2, 1100, [["100.0", "0"], ["99.8", "5"]], []),          # remove best bid
        msg("delta", 4, 1200, [["99.9", "7"]], []),                             # u jumps 2 -> 4: gap
        msg("delta", 5, 1300, [], [["100.3", "1"]]),                            # still unsynced
        msg("snapshot", 1, 1400, [["100.0", "1"]], [["100.1", "1"]]),           # resync
        msg("delta", 2, 1500, [["100.1", "2"]], []),                            # bid 100.1 >= ask 100.1: crossed
    ]
    frame, q = archive.replay_orderbook(lines)
    assert frame["bp1"].tolist()[:2] == [100.0, 99.9]
    assert frame.loc[1, "bs1"] == 2 and frame.loc[1, "bp2"] == 99.8
    assert frame["valid"].tolist() == [True, True, False, False, True, False]
    assert q["seq_gaps"] == 1 and q["crossed"] == 1 and q["snapshots"] == 2
    assert np.isnan(frame.loc[4, "bp2"])                                        # snapshot cleared old levels
    assert q["update_ms_median"] == 100


def test_coverage_counts_only_valid_fresh_book():
    ts = np.array([0, 1000, 5000])
    valid = np.array([True, False, True])
    covered = archive.covered_seconds(ts, valid, np.arange(0, 10), max_age_s=3)
    assert covered.tolist() == [True, False, False, False, False, True, True, True, True, False]


def test_quality_rule_excludes(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ARCHIVE", tmp_path)
    section = {"quality": {"max_seq_gap_pct": 0.1, "max_crossed_book_pct": 0.01, "min_coverage_pct": 98.0}}
    for day, q in (("d1", {"seq_gap_pct": 0.0, "crossed_book_pct": 0.0, "coverage_pct": 99.0}),
                   ("d2", {"seq_gap_pct": 0.0, "crossed_book_pct": 0.0, "coverage_pct": 90.0})):
        path = archive.compact_path("ob10", "X", day).with_suffix(".quality.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"symbol": "X", "day": day, **q}))
    table = archive.quality_table(section, ["X"], ["d1", "d2", "d3"])
    assert table["excluded"].tolist() == [False, True, True]
    assert table["exclusion_reason"].tolist() == ["", "coverage", "missing"]


def test_fetch_never_overwrites(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"first")
    dest = tmp_path / "raw" / "a.bin"
    assert archive.fetch(src.as_uri(), dest, source="test") == dest
    src.write_bytes(b"second")
    archive.fetch(src.as_uri(), dest, source="test")
    assert dest.read_bytes() == b"first"
    meta = json.loads(dest.with_name("a.bin.json").read_text())
    assert meta["url"] == src.as_uri() and meta["bytes"] == 5


def test_period_days_sample_weekdays():
    section = {"periods": {"dev": {"start": "2026-06-01", "end": "2026-06-08"},
                           "pilot_calibration": {"start": "2026-10-06", "end": "2026-10-08"}},
               "day_sample": {"weekdays": [1, 3, 5]}}
    assert archive.period_days(section, "dev") == ["2026-06-02", "2026-06-04", "2026-06-06"]
    assert archive.period_days(section, "pilot_calibration") == ["2026-10-06", "2026-10-07"]
