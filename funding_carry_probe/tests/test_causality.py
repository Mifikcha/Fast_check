"""Causality (no look-ahead) on random points, oracle DP vs brute force, cost arithmetic."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ceiling import oracle_holdings, round_trip_cost_bp, rolling_signal, signal_holdings  # noqa: E402
from src.common import load_config  # noqa: E402
from src.reconstruct import weighted_premium  # noqa: E402

rng = np.random.default_rng(7)


def fake(n=400, interval=480):
    rate = rng.normal(1e-4, 2e-4, n)
    f = pd.DataFrame({"rate": rate, "rate_per_h": rate / (interval / 60), "interval_min": interval})
    return {"f": f, "bar": np.arange(1, n + 1) * interval}


def test_rules_do_not_look_ahead():
    for _ in range(50):
        d = fake()
        k = int(rng.integers(30, 370))
        d2 = {"f": d["f"].copy(), "bar": d["bar"]}
        noise = rng.normal(0, 1e-3, len(d2["f"]) - k - 1)
        d2["f"].loc[k + 1:, "rate"] = noise
        d2["f"].loc[k + 1:, "rate_per_h"] = noise / 8
        for kk, th in ((1, 0.0), (9, 0.2)):
            s1, s2 = (rolling_signal(x, kk) if kk > 1 else x["f"].rate.to_numpy() * 1e4 for x in (d, d2))
            assert np.allclose(s1[:k + 1], s2[:k + 1], equal_nan=True)
            h1 = [h for h in signal_holdings(d, s1, th) if h[2] <= d["bar"][k] + 1]
            h2 = [h for h in signal_holdings(d2, s2, th) if h[2] <= d["bar"][k] + 1]
            # entries decided by k are identical; exits decided by k are identical too
            assert [h[:1] + h[2:3] for h in h1] == [h[:1] + h[2:3] for h in h2]
            assert [h for h in h1 if h[3] <= d["bar"][k] + 1] == [h for h in h2 if h[3] <= d["bar"][k] + 1]


def test_execution_after_decision():
    d = fake()
    for a, b, e, x in signal_holdings(d, d["f"].rate.to_numpy(), 0.0):
        assert e == d["bar"][a - 1] + 1           # decided at settlement a-1, executed one minute later
        assert e < d["bar"][a] and x == d["bar"][b] + 1


def test_weighted_premium_ignores_future_minutes():
    for _ in range(50):
        prem = rng.normal(0, 1e-4, 2000)
        end, n = 1500, 480
        upto = int(rng.integers(1, n))
        a = weighted_premium(prem, end, n, "linear", upto)
        prem[end - n + upto:] = 1.0                 # everything not yet closed at tau
        assert a == weighted_premium(prem, end, n, "linear", upto)


def test_oracle_matches_brute_force():
    for _ in range(30):
        d = fake(n=9)
        cost = 2e-4
        r = d["f"].rate.to_numpy()
        best = 0.0
        for cuts in itertools.product([0, 1, 2], repeat=9):   # 0 out, 1 continue run, 2 start new run
            if any(c == 1 and (i == 0 or cuts[i - 1] == 0) for i, c in enumerate(cuts)):
                continue
            best = max(best, sum(r[i] for i, c in enumerate(cuts) if c) - cost * sum(c == 2 for c in cuts))
        got = sum(r[a:b + 1].sum() - cost for a, b, _, _ in oracle_holdings(d, cost))
        assert abs(got - best) < 1e-12


def test_costs():
    cfg, _ = load_config()
    assert round_trip_cost_bp("S1", cfg, 10, 1) == 2 * 5.5 + 2 * 10 + 4 * 1
    assert round_trip_cost_bp("S2", cfg, 10, 1) == 2.0 + 5.5 + 2 * 10 + 3 * 1
    assert round_trip_cost_bp("S3", cfg, 10, 1) == 2 * 2.0 + 2 * 10
    assert round_trip_cost_bp("S0", cfg, 10, 1) == 0
