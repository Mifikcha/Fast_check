"""Predeclared robustness axes; all outputs descriptive, no reselection."""
import numpy as np
import pandas as pd

import research as r


def run():
    rows=[];season=[]
    for venue in ['binance','bybit']:
        for symbol in r.CFG['symbols']:
            bars=pd.read_parquet(r.HERE/f'{venue}_{symbol}.parquet')
            local=bars.ts.dt.tz_convert('America/New_York')
            cal=r.schedule(max(local.iloc[0].date(),pd.Timestamp('2020-01-01').date()),local.iloc[-1].date())
            dates=local.dt.strftime('%Y-%m-%d')
            close=pd.Series(cal.market_close.to_numpy(),index=cal.index)
            opened=pd.Series(cal.market_open.to_numpy(),index=cal.index)
            begin=pd.to_datetime(dates.map(opened),utc=True)
            end=pd.to_datetime(dates.map(close),utc=True)
            us=bars.ts.ge(begin)&bars.ts.lt(end)
            v=np.log(bars.close).diff().pow(2)
            stat=pd.DataFrame({'year':local.dt.year,'rv':v,'us_rv':v.where(us,0),'us':us})
            for year,g in stat.groupby('year'):
                season.append(dict(venue=venue,symbol=symbol,year=int(year),us_variance_share=g.us_rv.sum()/g.rv.sum(),us_time_share=g.us.mean(),minutes=len(g)))
            for session in ['UTC','US','TOKYO_MON']:
                for variant in ['base','gap','voltarget','rvol','q80']:
                    path=r.HERE/f'v2_{venue}_{symbol}_{session}_{variant}_L1_daily.csv'
                    if not path.exists():continue
                    d=pd.read_csv(path)
                    for period,start,end in [('validation','2022','2025'),('seen','2025','2027')]:
                        x=d[d.date.ge(start)&d.date.lt(end)]
                        if x.empty:continue
                        for cost,costside in [('all_cost',7 if venue=='bybit' else 6.5),('zero_fee',1.5)]:
                            val=x.gross_bp+x.funding_bp-costside*x.turnover
                            arr=pd.Series(val.to_numpy(),index=pd.to_datetime(x.date)).reindex(pd.date_range(x.date.min(),x.date.max(),freq='D'),fill_value=0).to_numpy()
                            for block in [7,14,28]:
                                ix=r.stats.block_boot_days(len(arr),block,4000,np.random.default_rng(4824172))
                                b=arr[ix].mean(axis=1)
                                rows.append(dict(venue=venue,symbol=symbol,session=session,variant=variant,period=period,cost=cost,block=block,
                                    mean_daily_bp=arr.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),
                                    net_sum_bp=arr.sum(),without_top5_sum_bp=arr.sum()-np.sort(arr)[-5:].sum(),
                                    worst_day_bp=arr.min(),best_day_bp=arr.max()))
    pd.DataFrame(rows).to_csv(r.HERE/'robustness_blocks_and_tail.csv',index=False)
    pd.DataFrame(season).to_csv(r.HERE/'us_variance_share_by_year.csv',index=False)
    marks=pd.read_csv(r.HERE/'bybit_mark_funding_reconciliation.csv')
    print('max absolute mark funding mean difference bp:',marks.difference_mean_bp.abs().max())
    print('mark margin breaches:',marks.mark_single_trade_margin_breaches.sum())
    print(pd.read_csv(r.HERE/'cross_market_diagnostics.csv').query('h == 60')[['symbol','anchor','breakout_rate','false_breakout_share','mean','lo','hi']].to_string(index=False))
    r.checkpoint('Проверена чувствительность block bootstrap к 7/14/28 дням, зависимость от пяти лучших дней и годовая концентрация minute realized variance в официальных часах NYSE. Это проверки устойчивости без выбора новых параметров.', ['noise_band_research/robustness_blocks_and_tail.csv','noise_band_research/us_variance_share_by_year.csv'])


if __name__=='__main__':run()
