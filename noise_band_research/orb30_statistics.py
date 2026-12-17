"""Deterministic daily Newey-West and weekly-block uncertainty summaries."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(20261120)


def nw_t(x, lag=5):
    x = np.asarray(x, float)
    u = x - x.mean()
    n = len(x)
    long_var = np.dot(u, u) / n
    for j in range(1, min(lag, n - 1) + 1):
        gamma = np.dot(u[j:], u[:-j]) / n
        long_var += 2 * (1 - j / (lag + 1)) * gamma
    return float(x.mean() / np.sqrt(long_var / n)) if long_var > 0 else np.nan


def stats(symbol, calendar, field='net_usd'):
    sessions = pd.read_csv(HERE / f'orb30_{symbol}_{calendar}_sessions.csv')
    trades = pd.read_csv(HERE / f'orb30_{symbol}_{calendar}_trades.csv')
    daily = sessions[['date']].merge(trades[['date', field]], how='left').fillna({field: 0})
    daily['date'] = pd.to_datetime(daily.date)
    weekly = daily.groupby(daily.date.dt.to_period('W'))[field].sum().to_numpy()
    totals = np.array([RNG.choice(weekly, len(weekly), replace=True).sum() for _ in range(10_000)])
    return dict(symbol=symbol, calendar=calendar, field=field, sessions=len(daily), trades=len(trades),
                total=float(daily[field].sum()), daily_nw_t_lag5=nw_t(daily[field]),
                weekly_bootstrap_total_p025=float(np.quantile(totals, .025)),
                weekly_bootstrap_total_p975=float(np.quantile(totals, .975)))


if __name__ == '__main__':
    rows=[]
    for s in ['NQ_BARS', 'NQ_ABACUS', 'BTCUSDT', 'ETHUSDT']:
        calendars = ['NYSE'] if s.startswith('NQ') else ['NYSE', 'ALL_DAYS']
        for c in calendars:
            for f in ['gross_usd', 'net_usd']:
                rows.append(stats(s, c, f))
    out=pd.DataFrame(rows)
    out.to_csv(HERE / 'orb30_statistics.csv', index=False)
    print(out.to_string(index=False))
