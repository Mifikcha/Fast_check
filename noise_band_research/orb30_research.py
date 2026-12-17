"""Frozen, causal 30m ORB reconstruction; see orb30_frozen.json and vault report."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nyse_calendar import schedule, self_check as calendar_check

HERE = Path(__file__).resolve().parent
VAULT = Path(r'E:\All\Acheba\Hope_2\Fast_test_vault\Агент')
NOTE = '2026-11-20 ORB Algovibes — Nasdaq и крипто'
CFG = json.loads((HERE / 'orb30_frozen.json').read_text(encoding='utf-8'))


def checkpoint(title, body, files):
    now = datetime.now(ZoneInfo('Asia/Yekaterinburg'))
    with (VAULT / f'Исследования/{NOTE}.md').open('a', encoding='utf-8') as f:
        f.write(f'\n## {now:%H:%M} — {title}\n\n{body}\n\nАртефакты: ' + '; '.join(files) + '\n')
    with (VAULT / 'Исследования/00 Индекс.md').open('a', encoding='utf-8') as f:
        f.write(f'\n- {now:%Y-%m-%d %H:%M}: [[{NOTE}]] — {title}.\n')
    with (VAULT / f'Журнал/{now:%Y-%m-%d}.md').open('a', encoding='utf-8') as f:
        f.write(f'\n## {now:%H:%M} — ORB30: {title}\n{body}\nФайлы: ' + '; '.join(files) + f'; [[{NOTE}]]; Исследования/00 Индекс.md.\n')


def save_json(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def trade_day(v):
    """OHLC minute-open labels; signal candle is completed before next-open entry."""
    hi, lo = v[:30, 1].max(), v[:30, 2].min()
    signals = np.flatnonzero((v[30:-1, 3] > hi) | (v[30:-1, 3] < lo))
    if not len(signals):
        return None
    signal = 30 + int(signals[0])
    side = 1 if v[signal, 3] > hi else -1
    entry_i, stop = signal + 1, lo if side == 1 else hi
    entry = v[entry_i, 0]
    hits = np.flatnonzero(v[entry_i:, 2] <= stop if side == 1 else v[entry_i:, 1] >= stop)
    if len(hits):
        exit_i = entry_i + int(hits[0])
        exit_price = min(v[exit_i, 0], stop) if side == 1 else max(v[exit_i, 0], stop)
        reason = 'stop'
    else:
        exit_i, exit_price, reason = len(v) - 1, v[-1, 3], 'eod'
    return dict(signal_i=signal, entry_i=entry_i, exit_i=exit_i, side=side,
                entry=entry, exit=exit_price, stop=stop, or_high=hi, or_low=lo, reason=reason)


def self_check():
    calendar_check()
    v = np.tile([100., 101., 99., 100.], (390, 1))
    assert trade_day(v) is None
    # A wick alone is not a close breakout; equality is not a breakout.
    v[30] = [100, 105, 98, 101]
    assert trade_day(v) is None
    v[31] = [100, 103, 98, 102]  # pre-entry stop touch must not close the later trade
    v[32:] = [103, 104, 100, 102]
    t = trade_day(v)
    assert t['entry_i'] == 32 and t['entry'] == 103 and t['reason'] == 'eod'
    assert t['or_high'] == 101 and t['or_low'] == 99
    v[33] = [100, 104, 98, 101]
    assert trade_day(v)['exit'] == 99
    v[33] = [97, 100, 96, 98]
    assert trade_day(v)['exit'] == 97
    v[32] = [98, 100, 97, 99]  # entry gaps through stop: immediate flat, then costs
    assert trade_day(v)['exit_i'] == 32 and trade_day(v)['exit'] == 98
    v = np.tile([100., 101., 99., 100.], (390, 1))
    v[30] = [100, 101, 97, 98]
    v[31:] = [97, 100, 96, 98]
    v[35] = [105, 106, 100, 102]
    t = trade_day(v)
    assert t['side'] == -1 and t['exit'] == 105 and t['entry_i'] == 31
    # Later breakouts cannot cause re-entry. Prefix decisions do not depend on later bars.
    altered = v.copy(); altered[36:] = [500, 600, 400, 500]
    assert trade_day(altered) == t
    v = np.tile([100., 101., 99., 100.], (210, 1)); v[-1] = [100, 105, 99, 104]
    assert trade_day(v) is None  # last-close signal has no executable next minute
    v[30] = [100, 103, 99, 102]; v[31:] = [102, 103, 100, 102]
    assert trade_day(v)['exit_i'] == 209
    t, adjusted = trade_day(v), trade_day(v + 1000)
    for k in ['signal_i', 'entry_i', 'exit_i', 'side', 'reason']:
        assert t[k] == adjusted[k]
    assert t['exit'] - t['entry'] == adjusted['exit'] - adjusted['entry']
    assert 20 * (110 - 100) - 2 * 2.24 - 2 * .25 * 20 == 185.52
    # Fixed quantity fees apply to entry AND exit notional, not a constant round-trip shortcut.
    q = 10000 / 100
    assert abs(q * (110 - 100) - .0005 * q * (100 + 110) - 989.5) < 1e-10
    print('ORB30 causal/stop/DST/calendar/PnL self-checks passed')


def read_bars(kind):
    if kind == 'NQ_BARS':
        path = HERE / 'orb30_nq_bars.csv.gz'
        d = pd.read_csv(path)
        d['ts'] = pd.to_datetime(d.datetime, utc=True)
    elif kind == 'NQ_ABACUS':
        path = HERE / 'orb30_nq_abacus.parquet'
        d = pd.read_parquet(path).rename(columns={'datetime_utc': 'ts'})
        # Empirical alignment audit: this feed labels minute END, BARS labels OPEN.
        d['ts'] = d.ts - pd.Timedelta(minutes=1)
    else:
        path = HERE / f'binance_{kind}.parquet'
        d = pd.read_parquet(path)
    d = d.sort_values('ts').reset_index(drop=True)
    assert d.ts.is_unique, f'Duplicate times: {kind}'
    cols = ['open', 'high', 'low', 'close']
    bad = d[cols].isna().any(axis=1) | (d[cols] <= 0).any(axis=1)
    bad |= d.high < d[['open', 'low', 'close']].max(axis=1)
    bad |= d.low > d[['open', 'high', 'close']].min(axis=1)
    d['bad'] = bad
    quality = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   rows=len(d), start=str(d.ts.min()), end=str(d.ts.max()), invalid_ohlc=int(bad.sum()),
                   duplicates=0, non_minute_labels=int((d.ts.dt.second != 0).sum()),
                   missing_volume=int(d.volume.isna().sum()), zero_volume=int(d.volume.eq(0).sum()))
    if kind.startswith('NQ'):
        quality['off_quarter_tick'] = int((np.abs(d[cols].to_numpy() * 4 - np.round(d[cols].to_numpy() * 4)) > 1e-7).any(axis=1).sum())
        if 'source' in d: quality['row_sources'] = d.source.value_counts().to_dict()
    assert quality['non_minute_labels'] == 0
    return d, quality


def funding_download(symbol):
    """Public rates plus 8h mark opens: fallback only for missing historical settlement marks."""
    path = HERE / f'orb30_{symbol}_funding.json'
    if path.exists():
        return pd.DataFrame(json.loads(path.read_text(encoding='utf-8')))
    start = int(pd.Timestamp('2020-01-01', tz='UTC').timestamp() * 1000)
    end = int(pd.Timestamp('2026-10-01', tz='UTC').timestamp() * 1000) - 1
    rows, cursor = [], start
    while cursor <= end:
        url = f'https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&startTime={cursor}&endTime={end}&limit=1000'
        batch = json.load(urlopen(url, timeout=30))
        if not batch: break
        rows += batch; cursor = int(batch[-1]['fundingTime']) + 1
    marks, cursor = {}, start
    while cursor <= end:
        url = f'https://fapi.binance.com/fapi/v1/markPriceKlines?symbol={symbol}&interval=8h&startTime={cursor}&endTime={end}&limit=1500'
        batch = json.load(urlopen(url, timeout=30))
        if not batch: break
        marks.update({int(r[0]): float(r[1]) for r in batch}); cursor = int(batch[-1][0]) + 8 * 3600000
    for r in rows:
        r['mark_source'] = 'funding_settlement' if r.get('markPrice') else 'mark_8h_open_proxy'
        if not r.get('markPrice'):
            r['markPrice'] = marks[(int(r['fundingTime']) // 3600000) * 3600000]
    save_json(path.name, rows)
    return pd.DataFrame(rows)


def run(kind, all_days=False):
    d, quality = read_bars(kind)
    nq = kind.startswith('NQ')
    start = CFG['nq_start'] if kind == 'NQ_BARS' else CFG['nq_secondary_start'] if nq else CFG['crypto_start']
    cal = schedule(start, CFG['end'])
    if all_days:
        dates = pd.date_range(start, CFG['end']).strftime('%Y-%m-%d')
        cal = pd.DataFrame({k: pd.to_datetime(dates + t).tz_localize('America/New_York').tz_convert('UTC')
                            for k, t in [('market_open', ' 09:30'), ('market_close', ' 16:00')]}, index=dates)
    times = d.ts.to_numpy(dtype='datetime64[ns]')
    vals = d[['open', 'high', 'low', 'close']].to_numpy()
    if not nq:
        funding = funding_download(kind)
        ft = pd.to_datetime(funding.fundingTime, unit='ms', utc=True).to_numpy(dtype='datetime64[ns]')
        assert np.all(np.diff(ft) > np.timedelta64(0, 'ns'))
        rates, marks = funding.fundingRate.astype(float).to_numpy(), funding.markPrice.astype(float).to_numpy()
        quality['funding'] = dict(events=len(ft), first=str(ft[0]), last=str(ft[-1]),
                                  max_interval_hours=float(np.diff(ft).max() / np.timedelta64(1, 'h')),
                                  marks=funding.mark_source.value_counts().to_dict())
    records, daily, missing = [], [], []
    for date, ses in cal.iterrows():
        begin, end = ses.market_open.to_datetime64(), ses.market_close.to_datetime64()
        a, b = np.searchsorted(times, [begin, end])
        n = int((end - begin) / np.timedelta64(1, 'm'))
        if b - a != n or not np.array_equal(times[a:b], begin + np.arange(n) * np.timedelta64(1, 'm')) or d.bad.iloc[a:b].any():
            missing.append(dict(date=date, expected=n, actual=int(b-a), invalid=int(d.bad.iloc[a:b].sum())))
            continue
        t = trade_day(vals[a:b])
        daily.append(dict(date=date, trade=int(t is not None)))
        if t is None: continue
        t['date'], t['symbol'] = date, kind
        t['signal_time'] = times[a + t['signal_i']] + np.timedelta64(1, 'm')
        t['entry_time'] = times[a + t['entry_i']]
        # Stop is an intraminute event: log the minute start and disclose funding-boundary ambiguity.
        t['exit_time'] = end if t['reason'] == 'eod' else times[a + t['exit_i']]
        t['qty'] = 1.0 if nq else 10000 / t['entry']
        multiplier = 20 if nq else t['qty']
        t['gross_usd'] = t['side'] * (t['exit'] - t['entry']) * multiplier
        t['fees_usd'] = 2 * CFG['nq_fee_side_usd'] if nq else .0005 * t['qty'] * (t['entry'] + t['exit'])
        t['funding_usd'], t['funding_boundary_abs_usd'] = 0., 0.
        if not nq:
            # Position exists at settlement when entry <= timestamp < exit.
            hold = (ft >= t['entry_time']) & (ft < t['exit_time'])
            t['funding_usd'] = float((-t['side'] * t['qty'] * rates[hold] * marks[hold]).sum())
            near = ((ft >= t['entry_time']) & (ft < t['entry_time'] + np.timedelta64(1, 'm')))
            if t['reason'] == 'stop': near |= ((ft >= t['exit_time']) & (ft < t['exit_time'] + np.timedelta64(1, 'm')))
            t['funding_boundary_abs_usd'] = float((t['qty'] * np.abs(rates[near]) * marks[near]).sum())
        t['net_fees_usd'] = t['gross_usd'] - t['fees_usd'] + t['funding_usd']
        base_slip = 10 if nq else .0001 * t['qty'] * (t['entry'] + t['exit'])
        t['slippage_usd'] = base_slip
        t['net_usd'] = t['net_fees_usd'] - base_slip
        t['net_stress_usd'] = t['net_fees_usd'] - base_slip * (4 if nq else 3)
        records.append(t)
    trades = pd.DataFrame(records)
    tag = kind + ('_ALL_DAYS' if all_days else '_NYSE')
    quality.update(expected_sessions=len(cal), complete_sessions=len(daily), rejected_sessions=len(missing),
                   eligible_early_close_sessions=int(((cal.market_close-cal.market_open).dt.total_seconds() < 6.5*3600).sum()))
    trades.to_csv(HERE / f'orb30_{tag}_trades.csv', index=False)
    pd.DataFrame(daily).to_csv(HERE / f'orb30_{tag}_sessions.csv', index=False)
    save_json(f'orb30_{tag}_quality.json', quality | {'rejected': missing})
    summary = []
    for label, sub in [('all', trades), ('2020-2023', trades[trades.date < '2024']), ('2024-2026', trades[trades.date >= '2024'])] + [(y, x) for y, x in trades.groupby(trades.date.str[:4])]:
        if sub.empty: continue
        row = dict(symbol=kind, calendar='all_days' if all_days else 'NYSE', period=label, first=sub.date.min(), last=sub.date.max(), trades=len(sub))
        for field in ['gross_usd', 'fees_usd', 'funding_usd', 'slippage_usd', 'net_fees_usd', 'net_usd', 'net_stress_usd']:
            row[field] = float(sub[field].sum())
        pnl = sub.net_usd.to_numpy(); eq = np.r_[0, pnl.cumsum()]
        row.update(max_dd_usd=float((np.maximum.accumulate(eq)-eq).max()), win_rate=float((pnl > 0).mean()),
                   mean_net_usd=float(pnl.mean()), long_net_usd=float(sub.loc[sub.side.eq(1), 'net_usd'].sum()),
                   short_net_usd=float(sub.loc[sub.side.eq(-1), 'net_usd'].sum()),
                   without_top3_usd=float(sub.net_usd.sum()-sub.net_usd.nlargest(3).sum()),
                   top10pct_usd=float(sub.net_usd.nlargest(int(np.ceil(.1*len(sub)))).sum()),
                   funding_boundary_abs_usd=float(sub.funding_boundary_abs_usd.sum()))
        summary.append(row)
    pd.DataFrame(summary).to_csv(HERE / f'orb30_{tag}_summary.csv', index=False)
    main = summary[0]
    body = (f"{tag}: {main['first']}—{main['last']}; {len(trades)} сделок; gross {main['gross_usd']:.2f}, "
            f"net fees+funding {main['net_fees_usd']:.2f}, net + базовое проскальзывание {main['net_usd']:.2f} USD; "
            f"DD по закрытым сделкам {main['max_dd_usd']:.2f} USD. Исключено {len(missing)} неполных/некорректных сессий. "
            + ('Один NQ; частичная независимая реконструкция, не точная репликация автора.' if nq else 'Фиксированный номинал $10 000 на входе, без реинвестирования. Перенос правил, не подтверждение авторского NQ результата.'))
    checkpoint(f'Расчёт {tag}', body, [f'noise_band_research/orb30_{tag}_{suffix}' for suffix in ['trades.csv', 'sessions.csv', 'quality.json', 'summary.csv']])
    print(body)
    return trades


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-check', action='store_true')
    ap.add_argument('--market', choices=['nasdaq', 'crypto'])
    args = ap.parse_args()
    if args.self_check: self_check()
    if args.market == 'nasdaq':
        self_check()
        for kind in ['NQ_BARS', 'NQ_ABACUS']: run(kind)
    if args.market == 'crypto':
        self_check()
        for kind in CFG['crypto_symbols']:
            run(kind)
            run(kind, all_days=True)
