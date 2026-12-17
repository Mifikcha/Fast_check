"""Retrospective matched-bar diagnostics, never a candidate-selection experiment."""
import gzip
import json
import zipfile

import numpy as np
import pandas as pd

import research as r


def diagnostic(bars, symbol, minutes, start, end, source, dividends=None):
    bars=bars.sort_values('ts').reset_index(drop=True)
    ts=bars.ts.to_numpy(dtype='datetime64[ns]')
    x=bars[['open','high','low','close','volume']].to_numpy()
    cal=r.schedule(start,end)
    history=[]; output=[]; season=[]; prev=np.nan
    for date,row in cal.iterrows():
        a,b=np.searchsorted(ts,[row.market_open.to_datetime64(),row.market_close.to_datetime64()])
        n=int((row.market_close-row.market_open).total_seconds()/60/minutes)
        if b-a!=n or a>=len(ts) or ts[a]!=row.market_open.to_datetime64() or not np.all(np.diff(ts[a:b])==np.timedelta64(minutes,'m')):
            history.append(np.full(390//minutes,np.nan)); continue
        day=x[a:b]; move=np.full(390//minutes,np.nan)
        move[:n]=abs(day[:,3]/day[0,0]-1)
        for j in range(1,n):
            season.append((symbol,date,j*minutes,float(np.log(day[j,3]/day[j-1,3])**2)))
        if len(history)>=14:
            band=np.mean(history[-14:],axis=0)[:n]
            vwap=np.cumsum(day[:,4]*day[:,1:4].mean(axis=1))/np.cumsum(day[:,4])
            for anchor in ['open','gap']:
                adjusted_prev=prev-(dividends or {}).get(str(date),0)
                hi,lo=(max(day[0,0],adjusted_prev),min(day[0,0],adjusted_prev)) if anchor=='gap' else (day[0,0],day[0,0])
                up,low=hi*(1+band),lo*(1-band)
                for elapsed in range(30,n*minutes,30):
                    j=elapsed//minutes-1
                    if not np.isfinite(up[j]):continue
                    side=int(day[j,3]>up[j])-int(day[j,3]<low[j])
                    confirmed=int(day[j,3]>max(up[j],vwap[j]))-int(day[j,3]<min(low[j],vwap[j]))
                    for h in [30,60,120]:
                        if j+h//minutes>=n:continue
                        ret=np.log(day[j+h//minutes,3]/day[j,3])*1e4
                        output.append((symbol,date,anchor,elapsed,h,side,confirmed,ret,side*ret))
        history.append(move);prev=day[-1,3]
    ev=pd.DataFrame(output,columns=['symbol','date','anchor','slot','h','side','confirmed','return_bp','signed_bp'])
    ev.to_parquet(r.HERE/f'comparison_v2_{symbol}_{start[:4]}_events.parquet',index=False)
    rows=[]
    for (anchor,h),g in ev.groupby(['anchor','h']):
        active=g[g.side.ne(0)]
        daily=active.groupby('date').signed_bp.agg(['sum','count']).reindex(sorted(g.date.unique()),fill_value=0)
        ci=r.bootstrap_mean(daily.index,daily['sum'],daily['count'])
        rows.append(dict(symbol=symbol,source=source,bar_minutes=minutes,start=start,end=end,anchor=anchor,h=h,
                         opportunities=len(g),breakouts=len(active),breakout_rate=len(active)/len(g),
                         false_breakout_share=float(active.signed_bp.le(0).mean()),**ci))
    vol=pd.DataFrame(season,columns=['symbol','date','elapsed','rv'])
    vol['third']=pd.cut(vol.elapsed,[0,130,260,390],labels=['first','middle','last'],include_lowest=True)
    totals=vol.groupby('third',observed=True).rv.sum();totals/=totals.sum()
    return rows,dict(symbol=symbol,source=source,bar_minutes=minutes,start=start,end=end,rv_shares=totals.to_dict())


def run():
    rows=[];vol=[]
    raw=r.ROOT/'funding_carry_probe/data/raw'
    # Legacy reproduction calls return data only, no old report overwrites.
    import noise_band_spy as oldspy
    tr,q=oldspy.run()
    old=pd.read_csv(r.ROOT/'funding_carry_probe/reports/noise_band_spy_2022H2_trades.csv')
    np.testing.assert_allclose(tr[['gross_bp','net_bp']],old[['gross_bp','net_bp']],rtol=1e-10,atol=1e-9)
    if not (r.HERE/'legacy_spy_reproduction.json').exists():
        r.save_json('legacy_spy_reproduction.json',dict(trades=len(tr),gross_bp=float(tr.gross_bp.sum()),net_bp=float(tr.net_bp.sum()),exact_saved_csv_match=True,quality=q))
    with zipfile.ZipFile(raw/'spy_stocks_sample_2022H2.zip') as z:
        spy=pd.read_csv(z.open('minute_by_symbol/SPY_minute.csv'),low_memory=False)
    spy['ts']=pd.to_datetime(spy.timestamp).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
    div=spy[spy.dividend.notna()].set_index(spy.loc[spy.dividend.notna(),'timestamp'].str[:10]).dividend.to_dict()
    rr,v=diagnostic(spy,'SPY',1,'2022-07-01','2022-12-30','HistoricalData public 2022H2 sample',div)
    rows+=rr;vol.append(v)
    # Same dates, resolution and session definition as SPY. This is descriptive, not new selection.
    for symbol in ['BTCUSDT','ETHUSDT']:
        bars=pd.read_parquet(r.HERE/f'binance_{symbol}.parquet')
        rr,v=diagnostic(bars[bars.ts.between('2022-07-01','2022-12-31')],symbol+'_SPY_MATCH',1,'2022-07-01','2022-12-30','Binance USD-M, matched SPY dates')
        rows+=rr;vol.append(v)
        del bars
    for symbol in ['SP500','NQ']:
        frames=[]
        for year in range(2020,2026):
            with gzip.open(raw/f'ev_{symbol}_M5_{year}.json.gz','rt') as f:frames.append(pd.DataFrame(json.load(f)))
        s=pd.concat(frames,ignore_index=True)
        bars=pd.DataFrame({'ts':pd.to_datetime(s.ts,unit='s',utc=True),'open':(s.o+s.ao)/2,'high':(s.h+s.ah)/2,
                           'low':(s.l+s.al)/2,'close':(s.c+s.ac)/2,'volume':s.v})
        rr,v=diagnostic(bars,symbol+'_CFD',5,'2020-01-01','2025-12-31','Dukascopy CFD midpoint via EV; proxy volume, not exchange futures')
        rows+=rr;vol.append(v)
    pd.DataFrame(rows).to_csv(r.HERE/'cross_market_diagnostics_v2.csv',index=False)
    r.save_json('cross_market_volatility_v2.json',vol)
    r.checkpoint('Сравнительная диагностика v2: добавлена ex-dividend коррекция предыдущего close SPY на двух датах; v1 артефакты сохранены. Прежний SPY снова точно совпал (104 сделки). Open-anchor и криптоварианты не изменялись. Финальный отчёт использует cross_market_diagnostics_v2.csv.', ['noise_band_research/compare_markets_v1.py','noise_band_research/cross_market_diagnostics_v2.csv','noise_band_research/cross_market_volatility_v2.json'])


if __name__=='__main__':run()
