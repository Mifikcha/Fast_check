"""Independent synthetic contracts; never loads historical market data."""
from __future__ import annotations

import numpy as np
import pandas as pd

import research as model


def fixture(side=1):
    ts = pd.date_range('2024-01-02', periods=121, freq='min').to_numpy()
    x = np.column_stack([np.full((121, 4), 100.), np.ones(121)])
    x[29, 3] = 102 if side == 1 else 98
    x[31, 0] = 101 if side == 1 else 99
    x[:, 1] = np.max(x[:, [0, 3]], axis=1)
    x[:, 2] = np.min(x[:, [0, 3]], axis=1)
    d = dict(date='2024-01-02', x=x, ts=ts, mean=np.full(120, .01),
             q80=np.full(120, .01), prevclose=100., rv=.01,
             vwap=np.full(120, 100.), rvol=np.ones(120))
    return d


def execute(d, ft, fr):
    bars = pd.DataFrame({'ts': pd.to_datetime(d['ts'], utc=True), 'close': d['x'][:, 3]})
    return model.backtest([d], np.asarray(ft, dtype='datetime64[ns]'), np.asarray(fr), bars)[0]


def fractional_settlement_uses_completed_candle():
    d = fixture()
    d['x'][39, 3] = 104.
    d['x'][40, 3] = 900.  # This close becomes known after the settlement.
    event = d['ts'][40] + np.timedelta64(2, 'ms')
    t = execute(d, [event], [.001])
    assert len(t) == 1
    assert np.isclose(t.funding_bp.iloc[0], -(.001 * 104 / 101) * 10000), t.funding_bp.tolist()


def fixed_quantity_long_cashflows():
    d = fixture()
    t = execute(d, [d['ts'][31], d['ts'][61]], [.001, .9])
    assert len(t) == 1
    r = t.iloc[0]
    # One account unit buys 1/101 units; no fee on profits masquerading as turnover.
    assert np.isclose(r.gross_bp, (100 - 101) / 101 * 10000)
    assert np.isclose(r.turnover, (101 + 100) / 101)
    assert np.isclose(r.funding_bp, -.001 * 100 / 101 * 10000)
    assert pd.Timestamp(r.entry) == pd.Timestamp(d['ts'][31])
    assert pd.Timestamp(r.exit) == pd.Timestamp(d['ts'][61])


def fixed_quantity_short_cashflows():
    d = fixture(-1)
    t = execute(d, [d['ts'][40]], [.001])
    assert len(t) == 1 and t.side.iloc[0] == -1
    r = t.iloc[0]
    assert np.isclose(r.gross_bp, (99 - 100) / 99 * 10000)
    assert np.isclose(r.turnover, (99 + 100) / 99)
    assert np.isclose(r.funding_bp, .001 * 100 / 99 * 10000)


def future_day_cannot_change_prior_features():
    ts = pd.date_range('2024-01-01', periods=18*1440+1, freq='min', tz='UTC')
    p = 100 + np.arange(len(ts)) / 1e5
    bars = pd.DataFrame({'ts': ts, 'open': p, 'high': p, 'low': p,
                         'close': p, 'volume': np.ones(len(ts))})
    before, _ = model.sessions(bars, 'UTC')
    bars.loc[bars.ts.ge('2024-01-18'), ['open', 'high', 'low', 'close']] *= 7
    after, _ = model.sessions(bars, 'UTC')
    a, b = before[0], after[0]
    assert a['date'] == b['date'] == '2024-01-15'
    for field in ['mean', 'q80', 'vwap', 'rvol']:
        np.testing.assert_array_equal(a[field], b[field])
    assert a['prevclose'] == b['prevclose']


def matched_random_signals_use_signal_denominator():
    # All future returns are +10 bp; every active random long must also earn +10,
    # irrespective of the number of no-position observations in the sample.
    dates = pd.date_range('2023-01-01', periods=28).strftime('%Y-%m-%d')
    side = np.tile([1, 0], 14)
    events = pd.DataFrame({'date': dates, 'slot': 30, 'h': 60, 'side': side,
        'drift': 1, 'return_bp': 10., 'signed_bp': side*10., 'drift_bp': 10.,
        'executable_bp': side*10., 'rvol': 1., 'rv': .01})
    result = model.diagnose(events, 'synthetic', 'SYN', 'UTC')
    val = next(x for x in result if x['period'] == 'validation')
    assert np.isclose(val['random_mean_bp'], 10.), val['random_mean_bp']


def bootstrap_preserves_series_values():
    dates=pd.Index(['2023-01-01','2023-01-02','2023-01-03'])
    result=model.bootstrap_mean(dates,pd.Series([10.,20.,30.],index=dates),pd.Series([1,2,3],index=dates))
    assert result['mean']==10 and result['lo']==10 and result['hi']==10, result


if __name__ == '__main__':
    failures = []
    for test in [fractional_settlement_uses_completed_candle, fixed_quantity_long_cashflows,
                 fixed_quantity_short_cashflows, future_day_cannot_change_prior_features,
                 matched_random_signals_use_signal_denominator, bootstrap_preserves_series_values]:
        try:
            test()
            print('PASS', test.__name__)
        except Exception as exc:
            failures.append(test.__name__)
            print('FAIL', test.__name__, repr(exc))
    print(f'{6-len(failures)}/6 independent synthetic checks passed')
    raise SystemExit(bool(failures))
