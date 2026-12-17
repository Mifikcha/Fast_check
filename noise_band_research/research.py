"""Causal, preregistered Noise Area study. Old projects are read-only inputs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from nyse_calendar import schedule, self_check as calendar_check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VAULT = ROOT.parent / 'Fast_test_vault/Агент'
CFG = json.loads((HERE / 'preregister.json').read_text(encoding='utf-8'))
REVISION = 'v2'
sys.path.insert(0, str(ROOT / 'funding_carry_probe/scripts'))
from noise_band_binance import read_funding

spec = importlib.util.spec_from_file_location('existing_stats', ROOT / '.worktrees/stageF2/target_choice_probe/src/stats.py')
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def save_json(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def checkpoint(message, files):
    now = pd.Timestamp.now(tz='Asia/Yekaterinburg')
    note = VAULT / 'Исследования/2026-11-19 Noise band EXPERIMENTS.md'
    with note.open('a', encoding='utf-8') as f:
        f.write(f'\n\n### {now:%H:%M} — результат этапа\n\n{message}\n\nАртефакты: ' + '; '.join(files) + '\n')
    with (VAULT / 'Журнал/2026-11-19.md').open('a', encoding='utf-8') as f:
        f.write(f'\n## {now:%H:%M} — Noise band: промежуточный результат\n{message}\nФайлы: ' + '; '.join(files) + '; [[2026-11-19 Noise band EXPERIMENTS]].\n')
    with (VAULT / 'Исследования/00 Индекс.md').open('a', encoding='utf-8') as f:
        f.write(f'\n- 2026-11-19 {now:%H:%M}: [[2026-11-19 Noise band EXPERIMENTS]] — {message}\n')


def load(venue, symbol):
    cache = HERE / f'{venue}_{symbol}.parquet'
    manifest = []
    if cache.exists():
        bars = pd.read_parquet(cache)
    elif venue == 'bybit':
        path = ROOT / f'funding_carry_probe/data/clean/kline/last/{symbol}.parquet'
        bars = pd.read_parquet(path)
        bars['volume'] = bars.turnover / ((bars.high + bars.low + bars.close) / 3)
        manifest.append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        bars.to_parquet(cache, index=False)
    else:
        frames = []
        for path in sorted((ROOT / 'funding_carry_probe/data/raw').glob(f'binance_um_1m_{symbol}_*.zip')):
            with zipfile.ZipFile(path) as z:
                d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0,1,2,3,4,5,7],
                                names=['ts','open','high','low','close','volume','turnover'], dtype=str)
            d['ts'] = pd.to_numeric(d.ts, errors='coerce')
            d = d.dropna(subset=['ts']).copy()
            ts = d.ts.astype('int64')
            d['ts'] = pd.to_datetime(ts, unit='us' if ts.iloc[0] > 10**14 else 'ms', utc=True)
            for col in d.columns[1:]:
                d[col] = pd.to_numeric(d[col], errors='raise')
            frames.append(d)
            manifest.append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'rows': len(d)})
        bars = pd.concat(frames, ignore_index=True).sort_values('ts').reset_index(drop=True)
        bars.to_parquet(cache, index=False)
    ceiling = pd.Timestamp('2026-10-01',tz='UTC') if venue=='binance' else pd.Timestamp('2026-10-24',tz='UTC')
    assert bars.ts.max() < ceiling, 'Unexpected later data: protect unopened control'
    assert bars.ts.is_unique and bars.ts.is_monotonic_increasing
    assert bars.notna().all().all() and (bars[['open','high','low','close']] > 0).all().all()
    assert (bars.high >= bars[['open','close','low']].max(axis=1)).all()
    assert (bars.low <= bars[['open','close','high']].min(axis=1)).all()
    if venue == 'binance':
        ft, fr = read_funding(symbol)
    else:
        f = pd.read_parquet(ROOT / 'funding_carry_probe/data/clean/funding.parquet')
        f = f[f.symbol.eq(symbol)].sort_values('ts')
        ft, fr = f.ts.to_numpy(dtype='datetime64[ns]'), f.rate.to_numpy()
    assert len(ft) and np.all(np.diff(ft) > np.timedelta64(0, 'ns'))
    quality = {'venue': venue, 'symbol': symbol, 'rows': len(bars), 'start': str(bars.ts.iloc[0]),
               'end': str(bars.ts.iloc[-1]), 'gaps': int((bars.ts.diff().dropna() != pd.Timedelta(minutes=1)).sum()),
               'zero_volume': int(bars.volume.eq(0).sum()), 'funding_events': len(ft), 'volume_proxy': venue == 'bybit'}
    save_json(f'{venue}_{symbol}_quality.json', quality)
    if manifest:
        save_json(f'{venue}_{symbol}_manifest.json', manifest)
    return bars, ft, fr


def sessions(bars, kind):
    start, end = bars.ts.iloc[0].date(), bars.ts.iloc[-1].date()
    if kind == 'US':
        cal = schedule(start, end)
    else:
        d = pd.date_range(start, end, tz='UTC')
        cal = pd.DataFrame({'market_open': d, 'market_close': d + pd.Timedelta(days=1)}, index=d.strftime('%Y-%m-%d'))
    ts = bars.ts.to_numpy(dtype='datetime64[ns]')
    values = bars[['open','high','low','close','volume']].to_numpy()
    result, missing = [], []
    for date, row in cal.iterrows():
        a, b = np.searchsorted(ts, [row.market_open.to_datetime64(), row.market_close.to_datetime64()])
        n = int((row.market_close - row.market_open).total_seconds() / 60)
        # Endpoint execution requires a real bar at close. Do not forward-fill holes.
        if b >= len(ts) or b-a != n or ts[a] != row.market_open.to_datetime64() or ts[b] != row.market_close.to_datetime64() or not np.all(np.diff(ts[a:b+1]) == np.timedelta64(1,'m')):
            missing.append(str(date))
            result.append(None)
            continue
        result.append({'date': str(date), 'a': int(a), 'b': int(b), 'x': values[a:b+1], 'ts': ts[a:b+1]})
    maxlen = 390 if kind == 'US' else 1440
    moves, logs, volumes, closes = [], [], [], []
    valid = []
    for d in result:
        move, lg, vol = np.full(maxlen, np.nan), np.full(maxlen, np.nan), np.full(maxlen, np.nan)
        if d is not None:
            x = d['x'][:-1]
            n = len(x)
            move[:n] = np.abs(x[:,3] / x[0,0] - 1)
            lg[:n] = np.abs(np.log(x[:,3] / x[0,0]))
            # Same 30-min slot volume, not future full-session volume.
            vol[:n] = pd.Series(x[:,4]).rolling(30, min_periods=1).sum().to_numpy()
            if len(moves) >= 14:
                hist = np.stack(moves[-14:])
                # Early closes have no invented late-day values: require all 14 observations.
                d['mean'] = np.mean(hist, axis=0)[:n]
                d['q80'] = np.quantile(np.stack(logs[-14:]), 0.8, axis=0)[:n]
                priorvol = np.mean(np.stack(volumes[-14:]), axis=0)[:n]
                d['rvol'] = np.divide(vol[:n], priorvol, out=np.full(n, np.nan), where=priorvol > 0)
                d['prevclose'] = closes[-1]
                prior = np.array(closes[-15:])
                d['rv'] = float(np.std(np.diff(np.log(prior)), ddof=1)) if len(prior) == 15 and np.isfinite(prior).all() else np.nan
                d['vwap'] = np.divide(np.cumsum(x[:,4] * x[:,1:4].mean(axis=1)), np.cumsum(x[:,4]), out=np.full(n,np.nan), where=np.cumsum(x[:,4])>0)
                if kind != 'TOKYO_MON' or pd.Timestamp(d['date']).dayofweek == 0:
                    valid.append(d)
        moves.append(move); logs.append(lg); volumes.append(vol)
        closes.append(float(d['x'][-2,3]) if d is not None else np.nan)
    return valid, missing


def bounds(d, variant):
    o = d['x'][0,0]
    if variant == 'q80':
        return o*np.exp(d['q80']), o*np.exp(-d['q80'])
    hi, lo = (max(o,d['prevclose']), min(o,d['prevclose'])) if variant == 'gap' else (o,o)
    return hi*(1+d['mean']), lo*(1-d['mean'])


def conditional(days):
    rows = []
    for d in days:
        upper, lower = bounds(d,'base')
        x, n = d['x'], len(d['x'])-1
        for elapsed in range(30,n,30):
            j = elapsed-1
            if not np.isfinite(upper[j]):
                continue
            p = x[j,3]
            side = int(p > upper[j])-int(p < lower[j])
            drift = np.sign(p/x[0,0]-1)
            for h in CFG['horizons_minutes']:
                if elapsed+h > n:
                    continue
                ret = np.log(x[j+h,3]/p)*1e4
                exec_ret = np.log(x[elapsed+h,0]/x[elapsed+1,0])*1e4
                rows.append((d['date'],elapsed,h,side,drift,ret,side*ret,drift*ret,side*exec_ret,d['rvol'][j],d['rv']))
    return pd.DataFrame(rows,columns=['date','slot','h','side','drift','return_bp','signed_bp','drift_bp','executable_bp','rvol','rv'])


def bootstrap_mean(dates, sums, counts=None, reps=4000):
    """Ratio-of-sums bootstrap on complete calendar days, preserving overlapping events."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    all_dates = pd.date_range(dates.min(),dates.max(),freq='D')
    if counts is None:
        counts = np.ones(len(sums))
    frame = pd.DataFrame({'s':np.asarray(sums,float),'n':np.asarray(counts,float)},index=dates).groupby(level=0).sum().reindex(all_dates,fill_value=0)
    assert np.isfinite(frame.to_numpy()).all() and (frame.n>=0).all()
    s,n = frame.s.to_numpy(), frame.n.to_numpy()
    if n.sum() == 0:
        return {'mean':np.nan,'lo':np.nan,'hi':np.nan,'p':1.0}
    idx = stats.block_boot_days(len(s),14,reps,np.random.default_rng(4824172))
    denom = n[idx].sum(axis=1)
    means = s[idx].sum(axis=1)/np.maximum(denom,1)
    mean = s.sum()/n.sum()
    # Centered-null, one-sided bootstrap. Not simply fraction of uncentered draws < 0.
    p = (1+np.count_nonzero((means-mean) >= mean))/(reps+1)
    return {'mean':float(mean),'lo':float(np.quantile(means,.025)), 'hi':float(np.quantile(means,.975)), 'p':float(p)}


def diagnose(events, venue, symbol, kind):
    records=[]
    for period, start, end in [('dev','2020','2022'),('validation','2022','2025'),('seen_confirmation','2025','2027')]:
        e=events[events.date.ge(start)&events.date.lt(end)].copy()
        if e.empty: continue
        rng=np.random.default_rng(4824172)
        # Matched-slot signs shuffled across session dates, preserving directional imbalance.
        e['random_bp']=0.0
        e['random_side']=0
        for _, ix in e.groupby(['h','slot']).groups.items():
            shuffled=rng.permutation(e.loc[ix,'side'].to_numpy())
            e.loc[ix,'random_side']=shuffled
            e.loc[ix,'random_bp']=shuffled*e.loc[ix,'return_bp'].to_numpy()
        for h,g in e.groupby('h'):
            b=g[g.side.ne(0)]; nb=g[g.side.eq(0)]
            full_dates=sorted(g.date.unique())
            daily=b.groupby('date').signed_bp.agg(['sum','count']).reindex(full_dates,fill_value=0)
            ci=bootstrap_mean(daily.index,daily['sum'],daily['count'])
            yr=b.assign(year=b.date.str[:4]).groupby('year').signed_bp.mean()
            records.append(dict(venue=venue,symbol=symbol,session=kind,period=period,h=int(h),observations=len(g),breakouts=len(b),
                breakout_rate=len(b)/len(g),nonbreak_mean_bp=nb.drift_bp.mean(),random_mean_bp=g.loc[g.random_side.ne(0),'random_bp'].mean(),opposite_mean_bp=-b.signed_bp.mean(),
                executable_bp=b.executable_bp.mean(),positive_years=int(yr.gt(0).sum()),years=json.dumps(yr.to_dict()),
                q05=b.signed_bp.quantile(.05),median=b.signed_bp.median(),q95=b.signed_bp.quantile(.95),**ci))
    return records


def backtest(days, ft, fr, bars, variant='base', latency=1):
    records, daily = [], []
    globalts=bars.ts.to_numpy(dtype='datetime64[ns]')
    # Funding valuation uses most recent completed trade candle, not future settlement candle.
    completed = np.searchsorted(globalts+np.timedelta64(1,'m'),ft,side='right')-1
    funding_px=bars.close.to_numpy()[np.clip(completed,0,len(bars)-1)]
    funding_px[completed<0]=np.nan
    for d in days:
        x,ts=d['x'],d['ts']; n=len(x)-1
        up,lo=bounds(d,variant)
        side=0; entry=0; trades=[]
        lev=min(2.0,.02/d['rv']) if variant=='voltarget' and np.isfinite(d['rv']) and d['rv']>0 else 1.0
        for elapsed in range(30,n,30):
            j=elapsed-1; fill=elapsed+latency
            if fill>=n: continue
            if not np.isfinite(up[j]):
                signal=0
            else:
                hi=max(up[j],d['vwap'][j]) if variant!='no_vwap' else up[j]
                low=min(lo[j],d['vwap'][j]) if variant!='no_vwap' else lo[j]
                signal=int(x[j,3]>hi)-int(x[j,3]<low)
            if variant=='rvol' and signal!=side and not d['rvol'][j]>1.5:
                signal=0  # filter entries only; exits remain enabled
            if signal==side: continue
            if side: trades.append((entry,fill,side))
            side=signal
            if side: entry=fill
        if side: trades.append((entry,n,side))
        day_records=[]
        cumulative=0.0
        for a,b,s in trades:
            buy,sell=x[a,0],x[b,0]
            left,right=np.searchsorted(ft,[ts[a],ts[b]],side='left')
            assert np.isfinite(funding_px[left:right]).all(), 'No completed price for held funding event'
            fund=-s*np.sum(fr[left:right]*funding_px[left:right]/buy)*1e4*lev
            gross=s*(sell/buy-1)*1e4*lev
            turnover=(1+sell/buy)*lev
            adverse=(np.min(x[a:b,2])/buy-1) if s==1 else (1-np.max(x[a:b,1])/buy)
            min_equity=1+cumulative/1e4+lev*adverse
            margin_breach=min_equity<=.01*lev
            rec=dict(date=d['date'],entry=str(ts[a]),exit=str(ts[b]),side=s,entry_price=buy,exit_price=sell,
                     gross_bp=gross,funding_bp=fund,turnover=turnover,leverage=lev,hold_minutes=b-a,
                     half_spread_bp=.5*turnover,slippage_bp=turnover,margin_breach=margin_breach,
                     rv=d['rv'],rvol=d['rvol'][max(0,a-latency-1)],last_known_funding=np.nan)
            known = np.searchsorted(ft,ts[a-latency],side='right')
            if known: rec['last_known_funding']=float(fr[known-1])
            day_records.append(rec)
            cumulative+=gross+fund-7*turnover
        records.extend(day_records)
        daily.append(dict(date=d['date'],trades=len(day_records),gross_bp=sum(r['gross_bp'] for r in day_records),
                          funding_bp=sum(r['funding_bp'] for r in day_records),turnover=sum(r['turnover'] for r in day_records),
                          margin_breach=any(r['margin_breach'] for r in day_records),leverage=lev))
    return pd.DataFrame(records),pd.DataFrame(daily)


def summarize(daily,trades,venue,symbol,session,variant,latency):
    records=[]
    fee=5.5 if venue=='bybit' else 5.0
    d=daily.copy()
    for period,start,end in [('all','2020','2027'),('validation','2022','2025'),('seen_confirmation','2025','2027')]+[(str(y),str(y),str(y+1)) for y in range(2020,2027)]:
        x=d[d.date.ge(start)&d.date.lt(end)].copy()
        if x.empty: continue
        ts=trades[trades.date.ge(start)&trades.date.lt(end)] if not trades.empty else trades
        idx=pd.date_range(x.date.min(),x.date.max(),freq='D')
        for cost,costside in [('gross',0),('after_fee',fee),('all_cost',fee+1.5),('zero_fee',1.5),('stress',fee+3),('zero_fee_stress',3)]:
            pnl=x.gross_bp+(0 if cost in ('gross','after_fee') else x.funding_bp)-costside*x.turnover
            r=pd.Series(pnl.to_numpy()/1e4,index=pd.to_datetime(x.date)).reindex(idx,fill_value=0).to_numpy()
            eq=np.cumprod(1+r); peak=np.maximum.accumulate(np.r_[1,eq])[1:]
            ci=bootstrap_mean(idx,r*1e4) if period in ('validation','seen_confirmation','all') else {'lo':np.nan,'hi':np.nan,'p':np.nan}
            if not ts.empty:
                tr=ts.gross_bp+(0 if cost in ('gross','after_fee') else ts.funding_bp)-costside*ts.turnover
            else: tr=pd.Series(dtype=float)
            records.append(dict(venue=venue,symbol=symbol,session=session,variant=variant,latency=latency,period=period,cost=cost,
                days=len(r),sessions=len(x),trades=int(x.trades.sum()),valid=not bool(x.margin_breach.any()),total_pct=(eq[-1]-1)*100 if not x.margin_breach.any() else np.nan,cagr_pct=(eq[-1]**(365.25/len(r))-1)*100 if eq[-1]>0 and not x.margin_breach.any() else np.nan,
                sharpe=float(stats.sharpe(r)),maxdd_pct=float(np.max(1-eq/peak)*100),mean_trade_bp=float(tr.mean()),
                win_rate=float(tr.gt(0).mean()),avg_win_bp=float(tr[tr>0].mean()),avg_loss_bp=float(tr[tr<=0].mean()),
                gross_bp=float(x.gross_bp.sum()),funding_bp=float(x.funding_bp.sum()),fee_bp=float(fee*x.turnover.sum()),
                turnover=float(x.turnover.sum()),breakeven_allin_side_bp=float((x.gross_bp.sum()+x.funding_bp.sum())/x.turnover.sum()) if x.turnover.sum() else np.nan,
                mean_daily_bp=float(r.mean()*1e4),ci_lo=ci['lo'],ci_hi=ci['hi'],p=ci['p'],margin_breaches=int(x.margin_breach.sum()),
                avg_hold_minutes=float(ts.hold_minutes.mean()) if not ts.empty else np.nan))
    return records


def self_check():
    calendar_check()
    n=121; p=np.full(n,100.0); p[29:59]=102; p[31]=103
    x=np.column_stack([p,p,p,p,np.ones(n)])
    ts=pd.date_range('2024-01-02',periods=n,freq='min').to_numpy()
    d=dict(date='2024-01-02',x=x,ts=ts,mean=np.full(n-1,.01),q80=np.full(n-1,.01),prevclose=100,rv=.01,vwap=np.full(n-1,100.),rvol=np.ones(n-1))
    bars=pd.DataFrame({'ts':pd.to_datetime(ts,utc=True),'close':p})
    ft=np.array([ts[31],ts[61]],dtype='datetime64[ns]'); fr=np.array([.001,.002])
    tr,day=backtest([d],ft,fr,bars)
    assert len(tr)==1 and tr.entry.iloc[0]==str(ts[31]) and tr.exit.iloc[0]==str(ts[61])
    assert np.isclose(tr.gross_bp.iloc[0],(100/103-1)*1e4)
    assert np.isclose(tr.funding_bp.iloc[0],-.001*102/103*1e4)
    assert np.isclose(tr.turnover.iloc[0],1+100/103)
    # A future candle cannot change an already decided entry.
    d['x']=x.copy(); d['x'][45,3]=999
    tr2,_=backtest([d],ft,fr,bars)
    assert tr2.entry.iloc[0]==tr.entry.iloc[0]
    d['x']=x.copy(); d['vwap'][29]=104
    assert backtest([d],ft,fr,bars)[0].empty
    d['vwap'][29]=100; d['rvol'][29]=1
    assert backtest([d],ft,fr,bars,variant='rvol')[0].empty
    d['x']=x.copy(); d['x'][89:,0:4]=98
    tr3,_=backtest([d],ft,fr,bars)
    assert len(tr3)==2 and tr3.side.iloc[-1]==-1 and tr3.exit.iloc[-1]==str(ts[-1])
    print('self-check passed: signal clock, next-minute latency, funding boundaries, turnover, VWAP, volume, terminal exit, calendar')


def run(venue,symbol):
    prefix=f'{REVISION}_{venue}_{symbol}'
    if (HERE/f'{prefix}_COMPLETE.json').exists():
        raise RuntimeError('Completed results exist; use an explicitly new run name, do not overwrite')
    bars,ft,fr=load(venue,symbol)
    allsummary=[]; alldiagnostics=[]; gates=[]
    for kind in ['UTC','US','TOKYO_MON']:
        days,missing=sessions(bars,kind)
        ev=conditional(days)
        ev.to_parquet(HERE/f'{prefix}_{kind}_events.parquet',index=False)
        diag=diagnose(ev,venue,symbol,kind); alldiagnostics.extend(diag)
        stage=[r for r in diag if r['period']=='validation' and r['h']==60]
        allow=bool(stage and stage[0]['mean']>0 and stage[0]['p']<.05 and stage[0]['positive_years']>=2)
        # Bybit is a separate replication of rules frozen from Binance; do not select new variants here.
        if venue=='bybit':
            prior=HERE/f'{REVISION}_binance_{symbol}_COMPLETE.json'
            allow=prior.exists() and kind in json.loads(prior.read_text())['modification_sessions']
        gates.append({'session':kind,'modifications':allow,'missing_sessions':missing,'tested_sessions':len(days)})
        variants=['base','gap','no_vwap','voltarget']+(['q80','rvol'] if allow else [])
        for variant in variants:
            for latency in ([1,5] if variant=='base' or variant in ['q80','rvol'] else [1]):
                tr,day=backtest(days,ft,fr,bars,variant,latency)
                name=f'{prefix}_{kind}_{variant}_L{latency}'
                tr.to_csv(HERE/f'{name}_trades.csv',index=False)
                day.to_csv(HERE/f'{name}_daily.csv',index=False)
                summary=summarize(day,tr,venue,symbol,kind,variant,latency)
                allsummary.extend(summary)
                row=next(r for r in summary if r['period']=='all' and r['cost']=='all_cost')
                print(name, 'trades',row['trades'],'net',round(row['total_pct'],2),'bp/trade',round(row['mean_trade_bp'],3),flush=True)
        pd.DataFrame(allsummary).to_csv(HERE/f'{prefix}_summary.csv',index=False)
        pd.DataFrame(alldiagnostics).to_csv(HERE/f'{prefix}_diagnostics.csv',index=False)
        msg=f'{venue} {symbol}, {kind}: {len(days)} сессий; экран модификаций {allow}; baseline: '+str(next({k:r[k] for k in ['trades','total_pct','mean_trade_bp']} for r in allsummary if r['session']==kind and r['variant']=='base' and r['latency']==1 and r['period']=='all' and r['cost']=='all_cost'))
        checkpoint(msg,[str(HERE/f'{prefix}_summary.csv'),str(HERE/f'{prefix}_diagnostics.csv')])
    save_json(f'{prefix}_COMPLETE.json',{'modification_sessions':[g['session'] for g in gates if g['modifications']], 'sessions':gates,
        'config_sha256':hashlib.sha256((HERE/'preregister.json').read_bytes()).hexdigest(), 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--self-check',action='store_true'); ap.add_argument('--venue',choices=['binance','bybit']); ap.add_argument('--symbol',choices=CFG['symbols'])
    args=ap.parse_args()
    self_check()
    if not args.self_check:
        assert args.venue and args.symbol
        run(args.venue,args.symbol)
