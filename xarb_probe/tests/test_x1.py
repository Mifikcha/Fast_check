"""Stage X1 tests: synthetic gap and lag, causality, inventory never negative, HY lag, holdout lock, other stages intact.

Run from xarb_probe/: python -m pytest tests -q
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xarb import common as C  # noqa: E402
from xarb.core import hy_corr, runs, seg_reduce, simulate  # noqa: E402
from xarb.day import process_coin  # noqa: E402

D0 = pd.Timestamp("2024-01-01", tz="UTC").value / 1e6
CFG = {
    "venues": {"A": {"fee_bp": 10, "latency_ms": 100}, "B": {"fee_bp": 10, "latency_ms": 100}},
    "grid": {"dt_ms": 10, "chunk_steps": 360_000, "tail_steps": 1500, "stale_ms": 60_000},
    "ha": {"thetas": [0, 2, 5, 10], "L_ms": [0, 20, 50, 100, 200, 500]},
    "hb": {"coins": [], "leaders": [], "grid_lags_ms": [0], "hy_lags_ms": [0]}, "model": {"capital": [10_000]},
}


def quotes(t, bid, ask, sz=1.0):
    t = np.asarray(t, float)
    return {"t": t, "bid": np.asarray(bid, float), "ask": np.asarray(ask, float), "bsz": np.full(len(t), sz), "asz": np.full(len(t), sz)}


def synthetic(tmp: Path, jump_at: float = 3_600_000.0 + 5_000, dur: float = 300.0, after: float = 100.0):
    """A: 99.99/100 all day. B: 99.99/100, bid 100.5 on [jump_at, jump_at + dur), then back; one more B quote `after` later."""
    ta = D0 + np.arange(0, 86_400_000, 10_000.0)
    a = quotes(ta, np.full(len(ta), 99.99), np.full(len(ta), 100.0))
    tb = np.r_[ta[ta < D0 + jump_at], D0 + jump_at, D0 + jump_at + dur, D0 + jump_at + dur + after]
    n = len(tb) - 3
    b = quotes(tb, np.r_[np.full(n, 99.99), 100.5, 99.99, 99.99], np.r_[np.full(n, 100.0), 100.6, 100.0, 100.0])
    process_coin(CFG, "2024-01-01", "X", {"A": a, "B": b}, D0, tmp)
    return pd.read_csv(tmp / "episodes_X.csv.gz"), pd.read_csv(tmp / "decisions_X.csv.gz")


def test_runs_sparse_rows():
    rows = np.array([3, 4, 5, 9, 10])
    m = np.array([[1, 0], [1, 1], [1, 1], [1, 1], [0, 1]], bool)
    cs, js, je = runs(rows, m)
    assert list(zip(cs, js, je)) == [(0, 0, 3), (0, 3, 4), (1, 1, 3), (1, 3, 5)]
    v = np.arange(10.0).reshape(5, 2)
    assert list(seg_reduce(v, cs, js, je)) == [4.0, 6.0, 5.0, 9.0]


def test_synthetic_gap_found_with_exact_duration(tmp_path):
    ep, dec = synthetic(tmp_path)
    assert len(ep) == 1                                   # also crosses no chunk boundary: one episode
    e = ep.iloc[0]
    assert (e.a, e.b) == ("A", "B") and (e.k1 - e.k0) * 10 == 300
    mid = (100.0 + 99.99) / 2 / 2 + (100.5 + 100.6) / 2 / 2
    assert e.gmax == pytest.approx((100.5 - 100.0) / mid * 1e4 - 20, rel=1e-9)
    d0 = dec[dec.theta == 0].iloc[0]
    assert d0.bidB_L200 == 100.5 and np.isclose(d0.bidB_L500, 99.99)      # alive at 200 ms, gone at 500 ms
    assert set(dec.theta) == {0, 2, 5, 10}


def test_episode_split_across_chunk_is_stitched(tmp_path):
    ep, dec = synthetic(tmp_path, jump_at=3_600_000.0 - 100, dur=300)
    assert len(ep) == 1 and (ep.k1 - ep.k0).iloc[0] * 10 == 300
    assert (dec.theta == 0).sum() == 1


def test_causality_future_quotes_do_not_change_decision(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    _, d1 = synthetic(tmp_path / "x", after=100.0)
    _, d2 = synthetic(tmp_path / "y", after=50_000.0)    # only quotes after the episode differ
    cols = ["theta", "k0", "g0", "ask0", "bid0", "bidB_L0", "bidB_L200"]
    pd.testing.assert_frame_equal(d1[cols], d2[cols])


def test_inventory_never_negative():
    rng = np.random.default_rng(1)
    n = 5000
    tr = {"t": np.sort(rng.uniform(0, 8.64e7, n)), "side": rng.integers(0, 2, n), "qmax": rng.uniform(0, 5000, n),
          "bp": rng.uniform(0, 20, n), "fill": rng.choice([1.0, 0.5], n), "leg_bp": rng.uniform(-30, 0, n)}
    tf = {"usdt_cost": 1, "usdt_ms": 3e5, "coin_cost_frac": 2e-4, "coin_min": 1, "coin_ms": 1.8e6, "trigger": 0.2}
    for kinds, t in ((("spot", "spot"), tf), (("spot", "spot"), None), (("spot", "perp"), None)):
        r = simulate(tr, 10_000, kinds, 1, t)
        assert r["min_inv"] >= -1e-9 and r["n"] > 0


def test_hy_finds_lag():
    rng = np.random.default_rng(2)
    tx = np.sort(rng.uniform(0, 1e6, 4000))
    x = np.cumsum(rng.normal(size=len(tx)))
    ty = np.sort(np.r_[tx + 50.0, rng.uniform(0, 1e6, 2000)])          # y repeats x 50 ms later plus extra ticks
    y = x[np.maximum(np.searchsorted(tx, ty - 50.0, side="right") - 1, 0)]     # step function, like a quoted mid
    c = {lag: hy_corr(tx, x, ty, y, lag) for lag in (0, 10, 50, 100, -50)}
    assert max(c, key=c.get) == 50 and 0.99 < c[50] <= 1 + 1e-9 and c[-50] < c[50] - 0.2


def test_holdout_lock():
    if C.holdout_open():
        pytest.skip("holdout already opened (logged)")
    with pytest.raises(PermissionError):
        C.days({"days": {"holdout": ["2025-07-01"]}}, "holdout")


def test_other_stages_unchanged():
    """Tracked files outside xarb_probe (and outside funding_carry_probe, where the parallel F3 session works) are unchanged."""
    ref = json.loads((ROOT / "tests" / "data" / "other_stage_hashes.json").read_text(encoding="utf-8"))
    for f, h in ref.items():
        p = ROOT.parent / f
        assert p.exists(), f
        assert hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h, f


def snapshot_other_stages() -> dict:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT.parent, capture_output=True, text=True, check=True).stdout.splitlines()
    keep = [f for f in out if not f.startswith(("xarb_probe/", "funding_carry_probe/"))]
    return {f: hashlib.sha256((ROOT.parent / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in keep if (ROOT.parent / f).is_file()}


if __name__ == "__main__":                                # python tests/test_x1.py snapshot -> writes the reference
    (ROOT / "tests" / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "tests" / "data" / "other_stage_hashes.json").write_text(json.dumps(snapshot_other_stages(), indent=0), encoding="utf-8")


def test_variant_a_cell_never_ran_is_not_a_zero_return():
    from xarb.analyze import variant_annual
    c = pd.DataFrame({"coin": ["A", "A", "B"], "x": ["p"] * 3, "y": ["q"] * 3, "v1": [-1.0, -1.0, np.nan], "v2": [np.nan, np.nan, 1.0]})
    a = variant_annual(c, ["v1", "v2"], 100.0)
    assert a.loc[("A", "p", "q"), "v1"] == -3.65 and np.isnan(a.loc[("A", "p", "q"), "v2"]) and a.max(axis=1)["A", "p", "q"] < 0


def test_holdout_c3_needs_two_positive_pairs():
    from xarb.analyze import holdout_c3
    cfg = {"criteria": {"c3_return": 0.08}, "model": {"capital": [10_000], "cap_ref": 10_000}}
    base = {"re_10000": 10.0, "re15": 5.0, "rex": 5.0, "trades": 1, "leg_usd": 0.0}
    res = pd.DataFrame([{"day": f"d{i}", "coin": "A", "x": "p", "y": "q", **base} for i in range(6)])
    ch = pd.DataFrame({"group": ["H"], "scope": ["all"], "coin": ["A"], "x": ["p"], "y": ["q"]})
    r = holdout_c3(cfg, res, ch).iloc[0]
    assert r.ret > 0.08 and not r.c3
    res2 = pd.concat([res, res.assign(y="r")], ignore_index=True)
    ch2 = pd.concat([ch, ch.assign(y="r")], ignore_index=True)
    assert holdout_c3(cfg, res2, ch2).iloc[0]["pass"]
