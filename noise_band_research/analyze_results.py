"""Deterministic preregistered gates and descriptive follow-up diagnostics."""
import json

import numpy as np
import pandas as pd

import research as r


def gates():
    summary=pd.concat([pd.read_csv(r.HERE/f'v2_{venue}_{symbol}_summary.csv') for venue in ['binance','bybit'] for symbol in r.CFG['symbols']],ignore_index=True)
    diag=pd.concat([pd.read_csv(r.HERE/f'v2_binance_{symbol}_diagnostics.csv') for symbol in r.CFG['symbols']],ignore_index=True)
    a=diag[diag.period.eq('validation')].copy()
    a['p_holm']=r.stats.holm(a.p.to_numpy())
    a['go_a']=(a.p_holm<.05)&(a.lo>0)&(a.positive_years>=2)
    a.to_csv(r.HERE/'primary_conditional_tests.csv',index=False)
    passing=set(zip(a.loc[a.go_a,'symbol'],a.loc[a.go_a,'session']))
    decisions=[]; tested=[]
    for cost in ['all_cost','zero_fee']:
        x=summary[(summary.venue=='binance')&(summary.period=='validation')&(summary.cost==cost)].copy()
        x['p_holm']=r.stats.holm(x.p.to_numpy())
        for ix,z in x.iterrows():
            years=summary[(summary.venue=='binance')&(summary.symbol==z.symbol)&(summary.session==z.session)&(summary.variant==z.variant)&(summary.latency==z.latency)&(summary.cost==cost)&(summary.period.isin(['2022','2023','2024']))]
            x.loc[ix,'positive_years']=int(years.mean_daily_bp.gt(0).sum())
            x.loc[ix,'go_a']=(z.symbol,z.session) in passing
        costside=6.5 if cost=='all_cost' else 1.5
        x['go_b']=x.breakeven_allin_side_bp>1.25*costside
        x['eligible']=x.go_a&x.go_b&x.valid&(x.ci_lo>0)&(x.p_holm<.05)&(x.positive_years>=2)
        tested.append(x)
        ok=x[x.eligible].sort_values('mean_daily_bp',ascending=False)
        if ok.empty:
            decisions.append(dict(cost=cost,candidate=None,reason='No candidate clears preregistered validation gates',control_opened=False))
            continue
        chosen=ok.iloc[0]
        key={k:chosen[k] for k in ['symbol','session','variant','latency']}
        seen=summary[(summary.venue=='binance')&(summary.period=='seen_confirmation')&(summary.cost==cost)]
        bybit=summary[(summary.venue=='bybit')&(summary.period=='all')&(summary.cost==cost)]
        for k,v in key.items():seen=seen[seen[k]==v];bybit=bybit[bybit[k]==v]
        s=seen.iloc[0];b=bybit.iloc[0]
        pass_seen=bool(s.valid and s.mean_daily_bp>0 and s.ci_lo>0)
        decisions.append(dict(cost=cost,candidate=key,validation=chosen.to_dict(),seen_confirmation=s.to_dict(),bybit_replication=b.to_dict(),
                              pass_seen=pass_seen,control_opened=False,reason='Seen confirmation failed; NO-GO, no reselection' if not pass_seen else 'Candidate requires genuinely untouched control'))
    tested=pd.concat(tested,ignore_index=True)
    tested['p_holm_all_cost_environments']=r.stats.holm(tested.p.to_numpy())
    tested.to_csv(r.HERE/'strategy_gate_tests.csv',index=False)
    summary.to_csv(r.HERE/'all_results.csv',index=False)
    r.save_json('candidate_decisions.json',dict(preregistration=r.CFG,decisions=decisions,
        limitation='All historical periods already used in earlier work. Preregistered deterministic selection rule; summaries were computed before formal gate file, so seen confirmation is not claimed untouched. No new independent control opened.'))
    return summary


def descriptive():
    records=[];timing=[];controls=[];regimes=[]
    for venue in ['binance','bybit']:
        for symbol in r.CFG['symbols']:
            for session in ['UTC','US','TOKYO_MON']:
                e=pd.read_parquet(r.HERE/f'v2_{venue}_{symbol}_{session}_events.parquet')
                for period,start,end in [('validation','2022','2025'),('seen','2025','2027')]:
                    d=e[e.date.ge(start)&e.date.lt(end)]
                    if d.empty:continue
                    for h,g in d.groupby('h'):
                        b=g[g.side.ne(0)]
                        # Same calendar resampling indices, distinct denominators per conditional group.
                        ix=pd.date_range(g.date.min(),g.date.max(),freq='D')
                        bs=b.groupby('date').signed_bp.agg(['sum','count']);ns=g[g.side.eq(0)].groupby('date').drift_bp.agg(['sum','count'])
                        bs.index=pd.to_datetime(bs.index);ns.index=pd.to_datetime(ns.index)
                        bs=bs.reindex(ix,fill_value=0);ns=ns.reindex(ix,fill_value=0)
                        ind=r.stats.block_boot_days(len(ix),14,4000,np.random.default_rng(4824172))
                        delta=bs['sum'].to_numpy()[ind].sum(1)/np.maximum(bs['count'].to_numpy()[ind].sum(1),1)-ns['sum'].to_numpy()[ind].sum(1)/np.maximum(ns['count'].to_numpy()[ind].sum(1),1)
                        controls.append(dict(venue=venue,symbol=symbol,session=session,period=period,h=h,
                                             breakout_minus_nonbreak_bp=b.signed_bp.mean()-g.loc[g.side.eq(0),'drift_bp'].mean(),lo=np.quantile(delta,.025),hi=np.quantile(delta,.975)))
                    b=d[(d.h==60)&d.side.ne(0)].copy()
                    b['slot_group']=pd.cut(b.slot,[0,120,240,390,1440],labels=['0-120m','120-240m','240-390m','390-1440m'])
                    for slot,g in b.groupby('slot_group',observed=True):
                        timing.append(dict(venue=venue,symbol=symbol,session=session,period=period,slot=str(slot),n=len(g),mean_bp=g.signed_bp.mean(),positive_share=g.signed_bp.gt(0).mean()))
                tr=pd.read_csv(r.HERE/f'v2_{venue}_{symbol}_{session}_base_L1_trades.csv')
                tr['net_bp']=tr.gross_bp+tr.funding_bp-(7 if venue=='bybit' else 6.5)*tr.turnover
                # Threshold uses development data only; no future sample median enters a signal.
                dev=e[(e.date<'2022')&e.rv.notna()].drop_duplicates('date').rv
                rv_cut=float(dev.median()) if len(dev) else .02
                for feature,groups in [('rv',np.where(tr.rv>rv_cut,'high','low')),('rvol',np.where(tr.rvol>1.5,'over1.5','at_most1.5')),('last_known_funding',np.where(tr.last_known_funding>0,'positive','nonpositive'))]:
                    tr['regime']=groups
                    for (year,group),g in tr.groupby([tr.date.str[:4],'regime']):
                        regimes.append(dict(venue=venue,symbol=symbol,session=session,year=year,feature=feature,regime=group,rv_threshold=rv_cut,
                                            trades=len(g),gross_bp=g.gross_bp.mean(),net_bp=g.net_bp.mean(),hold_minutes=g.hold_minutes.mean()))
    pd.DataFrame(controls).to_csv(r.HERE/'conditional_controls.csv',index=False)
    pd.DataFrame(timing).to_csv(r.HERE/'signal_time_groups.csv',index=False)
    pd.DataFrame(regimes).to_csv(r.HERE/'descriptive_regimes.csv',index=False)


def mark_reconciliation():
    rows=[]
    for symbol in r.CFG['symbols']:
        mark=pd.read_parquet(r.ROOT/f'funding_carry_probe/data/clean/kline/mark/{symbol}.parquet')
        mt=mark.ts.to_numpy(dtype='datetime64[ns]')
        funding=pd.read_parquet(r.ROOT/'funding_carry_probe/data/clean/funding.parquet')
        f=funding[funding.symbol.eq(symbol)].sort_values('ts');ft=f.ts.to_numpy(dtype='datetime64[ns]');fr=f.rate.to_numpy()
        for path in sorted(r.HERE.glob(f'v2_bybit_{symbol}_*_trades.csv')):
            tr=pd.read_csv(path);new=[];breaches=0
            for z in tr.itertuples():
                a,b=np.searchsorted(mt,[np.datetime64(z.entry),np.datetime64(z.exit)])
                left,right=np.searchsorted(ft,[np.datetime64(z.entry),np.datetime64(z.exit)])
                k=np.searchsorted(mt,ft[left:right],side='right')-1
                assert (k>=0).all() and (k<len(mark)).all()
                # Realized settlement valuation: mark open at event minute; fractional offsets remain approximation.
                new.append(-z.side*np.sum(fr[left:right]*mark.open.to_numpy()[k]/z.entry_price)*1e4*z.leverage)
                extreme=mark.low.iloc[a:b].min() if z.side==1 else mark.high.iloc[a:b].max()
                adverse=z.side*(extreme/z.entry_price-1)*z.leverage
                breaches+=int(1+adverse<=.01*z.leverage)
            delta=np.array(new)-tr.funding_bp.to_numpy()
            rows.append(dict(file=path.name,trades=len(tr),funding_tradeproxy_bp=float(tr.funding_bp.sum()),funding_markproxy_bp=float(np.sum(new)),
                             difference_sum_bp=float(delta.sum()),difference_mean_bp=float(delta.mean()),max_abs_trade_difference_bp=float(abs(delta).max()),mark_single_trade_margin_breaches=breaches))
    pd.DataFrame(rows).to_csv(r.HERE/'bybit_mark_funding_reconciliation.csv',index=False)


if __name__=='__main__':
    s=gates();descriptive();mark_reconciliation()
    print((r.HERE/'candidate_decisions.json').read_text(encoding='utf-8')[-3500:])
    r.checkpoint('Выполнены Holm-коррекция 18 primary conditional тестов, фиксированный отбор по 38 стратегиям в каждом тарифном сценарии, режимные/временные разрезы и сверка funding с доступными mark свечами Bybit. Решения сохранены без повторного отбора после confirmation.', ['noise_band_research/candidate_decisions.json','noise_band_research/primary_conditional_tests.csv','noise_band_research/strategy_gate_tests.csv','noise_band_research/conditional_controls.csv','noise_band_research/descriptive_regimes.csv','noise_band_research/bybit_mark_funding_reconciliation.csv'])
