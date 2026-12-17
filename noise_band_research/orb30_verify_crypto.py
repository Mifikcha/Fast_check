"""Independent arithmetic and invariant checks for frozen ORB30 crypto outputs."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def verify(symbol, calendar):
    path = HERE / f'orb30_{symbol}_{calendar}_trades.csv'
    x = pd.read_csv(path, parse_dates=['signal_time', 'entry_time', 'exit_time'])
    qty = 10_000 / x.entry
    gross = x.side * (x.exit - x.entry) * qty
    fees = .0005 * qty * (x.entry + x.exit)
    slip = .0001 * qty * (x.entry + x.exit)
    assert np.allclose(x.qty, qty) and np.allclose(x.gross_usd, gross)
    assert np.allclose(x.fees_usd, fees) and np.allclose(x.slippage_usd, slip)
    assert np.allclose(x.net_usd, gross - fees + x.funding_usd - slip)
    assert np.allclose(x.net_stress_usd, gross - fees + x.funding_usd - 3 * slip)
    assert (x.signal_time == x.entry_time).all()  # signal known at minute boundary = next bar open
    assert (x.entry_time < x.exit_time).all()
    assert x.groupby('date').size().max() == 1
    assert set(x.reason) <= {'stop', 'eod'} and set(x.side) == {-1, 1}
    summary = pd.read_csv(HERE / f'orb30_{symbol}_{calendar}_summary.csv').iloc[0]
    for field in ['gross_usd', 'fees_usd', 'funding_usd', 'slippage_usd', 'net_usd', 'net_stress_usd']:
        assert np.isclose(summary[field], x[field].sum())
    return dict(symbol=symbol, calendar=calendar, trades=len(x), gross=x.gross_usd.sum(),
                fees=x.fees_usd.sum(), funding=x.funding_usd.sum(), slippage=x.slippage_usd.sum(),
                net=x.net_usd.sum(), funding_boundary_max=x.funding_boundary_abs_usd.max(),
                max_trades_day=int(x.groupby('date').size().max()))


if __name__ == '__main__':
    rows = [verify(s, c) for s in ['BTCUSDT', 'ETHUSDT'] for c in ['NYSE', 'ALL_DAYS']]
    out = pd.DataFrame(rows)
    out.to_csv(HERE / 'orb30_crypto_verification.csv', index=False)
    print(out.to_string(index=False))
