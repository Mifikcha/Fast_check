"""E1: predeclared crisis episodes and actual-contract VIX curve-restoration trades.

Triggers (union): first inversion; z(log F1/F5)>2; trailing five-session
held-contract relative return > its strictly previous 60-session mean + 2 SD.
A cluster continues while trigger gaps are <=21 source sessions. No outcome
selects a cluster. 2023-25 is exploratory; 2026 is the newly opened period.
"""
from pathlib import Path
import hashlib,io,json,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import futures_curve_v2 as core

PREFIX='2026-12-08 v2_e1_'


def clean_pair(data,signal,hedge='ordinary',near=None,far=None,side=-1):
    row=data['f'].loc[signal]
    near=near or row.c1;far=far or row.c5
    if not isinstance(near,str) or not isinstance(far,str):return None
    if not all(data['v'].loc[signal,c]>=core.CFG['volume_min'] and data['oi'].loc[signal,c]>=core.CFG['oi_min'] for c in [near,far]):return None
    ps=data['p'].loc[signal,[near,far]].to_numpy(float)
    if not np.isfinite(ps).all() or min(ps)<=0:return None
    history=data['p'].loc[:signal,[near,far]].tail(61).diff().dropna()
    beta=history.iloc[:,0].cov(history.iloc[:,1])/history.iloc[:,1].var() if len(history)>=40 and history.iloc[:,1].var()>0 else np.nan
    if hedge=='ordinary':
        n=int(core.GROSS/(1000*sum(ps)));q=np.array([n,-n])*int(side)
    else:
        if not np.isfinite(beta) or beta<=0:return None
        q=core.lot_pair(ps,np.array([1.,-beta])*int(side))
    if not all(q) or np.sign(q[0])==np.sign(q[1]):return None
    return dict(near=near,far=far,q1=int(q[0]),q5=int(q[1]),signal_near_settle=float(ps[0]),signal_far_settle=float(ps[1]),history_first=history.index.min() if len(history) else pd.NaT,history_last=history.index.max() if len(history) else pd.NaT,history_n=len(history),beta=float(beta),beta_exposure=float(q[0]*beta+q[1]) if np.isfinite(beta) else np.nan,hedge_error=float(abs(q[0]*beta+q[1])/(abs(q[0]*beta)+abs(q[1]))) if np.isfinite(beta) else np.nan,signal_gross=float(np.dot(abs(q),ps)*1000))


def detect_events(data):
    f=data['f'];relative=f.rel5
    past=relative.shift(1).rolling(60,min_periods=60)
    relative_z=(relative-past.mean())/past.std()
    inversion=(f.s15<0)&(f.s15.shift(1)>=0)
    expanded=f.z_spread>core.CFG['event_z_threshold']
    abnormal=relative_z>core.CFG['event_z_threshold']
    triggers=pd.DataFrame(dict(inversion=inversion,expanded=expanded,relative_shock=abnormal,relative_z=relative_z,z_spread=f.z_spread,s15=f.s15),index=f.index)
    triggers=triggers.loc[triggers[['inversion','expanded','relative_shock']].any(axis=1)&(triggers.index>='2019-01-01')].copy()
    events=[];last=-1000;event=-1
    for date,row in triggers.iterrows():
        i=f.index.get_loc(date)
        if i-last>core.CFG['event_cluster_sessions']:
            event+=1
            events.append(dict(event_id=event,signal_date=date,signal_timestamp=core.timestamp(date),segment=core.segment(date),last_trigger=date,strong_signal_date=pd.NaT,trigger_count=0,inversion=False,expanded=False,relative_shock=False,c1=f.loc[date,'c1'],c5=f.loc[date,'c5']))
        events[-1]['last_trigger']=date;events[-1]['trigger_count']+=1
        if pd.isna(events[-1]['strong_signal_date']) and bool(row.expanded or row.relative_shock):events[-1]['strong_signal_date']=date
        for name in ['inversion','expanded','relative_shock']:events[-1][name]|=bool(row[name])
        triggers.loc[date,'event_id']=event
        last=i
    return pd.DataFrame(events),triggers


def study(data,events):
    f=data['f'];p=data['p'];rows=[];curves=[];summary=[]
    for ev in events.itertuples():
        i=p.index.get_loc(ev.signal_date);cs=[ev.c1,ev.c5]
        if not all(isinstance(c,str) for c in cs):continue
        segend=pd.Timestamp(core.SEGMENTS[ev.segment][1]);expiry=min(data['expiry'][c] for c in cs)
        basepos=max(0,i-5)
        baseline=p.iloc[basepos][cs[0]]-p.iloc[basepos][cs[1]]
        at=p.loc[ev.signal_date,cs[0]]-p.loc[ev.signal_date,cs[1]]
        recover=np.nan;adverse=0.;last_h=0
        for h in range(0,21):
            if i+h>=len(p):break
            date=p.index[i+h]
            if date>segend or date>=expiry:break
            near,far=p.loc[date,cs].to_numpy(float)
            if not np.isfinite(near+far):break
            spread=near-far;last_h=h
            adverse=max(adverse,spread-at)
            if h>0 and not np.isfinite(recover) and spread<=baseline:recover=h
            rows.append(dict(event_id=ev.event_id,segment=ev.segment,signal_date=ev.signal_date,date=date,horizon=h,signal_timestamp=core.timestamp(ev.signal_date),observation_timestamp=core.timestamp(date),near=cs[0],far=cs[1],near_price=near,far_price=far,spread=spread,spread_change=spread-at,return_near=near/p.loc[ev.signal_date,cs[0]]-1,return_far=far/p.loc[ev.signal_date,cs[1]]-1,baseline_spread=baseline,normalization_target=baseline))
        summary.append(dict(event_id=ev.event_id,segment=ev.segment,signal_date=ev.signal_date,near=cs[0],far=cs[1],pre_shock_spread=baseline,shock_spread=at,max_further_widening=adverse,recovery_sessions=recover,recovered_20=bool(np.isfinite(recover)),observed_sessions=last_h,censored=bool(last_h<20),censor_reason='expiry' if expiry<=segend and last_h<20 else ('sample_end' if last_h<20 else 'none')))
        for h in [-5,0,1,2,5,10,20]:
            j=i+h
            if j<0 or j>=len(p):continue
            date=p.index[j]
            if core.segment(date)!=ev.segment:continue
            for k in range(1,6):
                c=f.loc[date,f'c{k}']
                if isinstance(c,str):curves.append(dict(event_id=ev.event_id,segment=ev.segment,signal_date=ev.signal_date,date=date,horizon=h,rank=k,contract=c,days_to_expiry=(data['expiry'][c]-date).days,price=p.loc[date,c],kind='observed_current_curve'))
                c=f.loc[ev.signal_date,f'c{k}']
                if isinstance(c,str) and date<data['expiry'][c] and np.isfinite(p.loc[date,c]):curves.append(dict(event_id=ev.event_id,segment=ev.segment,signal_date=ev.signal_date,date=date,horizon=h,rank=k,contract=c,days_to_expiry=(data['expiry'][c]-date).days,price=p.loc[date,c],kind='signal_contracts'))
    return pd.DataFrame(summary),pd.DataFrame(rows),pd.DataFrame(curves)


def fixed_trades(data,events,rule='shock',exit_rule='fixed5',hedge='ordinary',delay=1):
    f=data['f'];p=data['p'];idx=p.index;trades=[];skips=[];last_exit={}
    for ev in events.itertuples():
        anchor_i=idx.get_loc(ev.signal_date)
        if ev.segment=='warmup':continue
        if pd.isna(ev.strong_signal_date):
            skips.append(dict(event_id=ev.event_id,rule=rule,reason='inversion_without_strong_expansion'));continue
        sd=ev.strong_signal_date;i=idx.get_loc(sd);signal_i=i
        if core.segment(sd)!=ev.segment:
            skips.append(dict(event_id=ev.event_id,rule=rule,reason='strong_trigger_across_segment'));continue
        near,far=f.loc[sd,['c1','c5']].tolist()
        if not isinstance(near,str) or not isinstance(far,str):continue
        if rule=='confirm':
            sd=None
            # Confirmation needs a price contraction for the SAME original legs, not rank replacement.
            for j in range(i+1,min(i+21,len(idx))):
                date=idx[j]
                if core.segment(date)!=ev.segment or date>=min(data['expiry'][near],data['expiry'][far]):break
                now=p.loc[date,near]-p.loc[date,far];previous=p.iloc[j-1][near]-p.iloc[j-1][far]
                if np.isfinite(now+previous) and now<previous:
                    sd=date;signal_i=j;break
            if sd is None:
                skips.append(dict(event_id=ev.event_id,rule=rule,reason='no_confirmation_before_expiry_or_boundary'));continue
        entry_i=signal_i+delay
        if entry_i>=len(idx):continue
        entry=idx[entry_i]
        if not core.bounded(sd,entry,entry):continue
        if ev.segment in last_exit and entry<=last_exit[ev.segment]:
            skips.append(dict(event_id=ev.event_id,rule=rule,reason='previous_crisis_position_still_open'));continue
        pair=clean_pair(data,sd,hedge,near,far,-1)
        if pair is None:
            skips.append(dict(event_id=ev.event_id,rule=rule,reason='liquidity_beta_or_integer_lots'));continue
        expiry=min(data['expiry'][near],data['expiry'][far])
        segend=pd.Timestamp(core.SEGMENTS[ev.segment][1])
        # Last source session before expiry is the final price we may use; no final SOQ.
        valid_exit=[j for j in range(entry_i+1,min(entry_i+21,len(idx))) if idx[j]<expiry and idx[j]<=segend]
        if not valid_exit:
            skips.append(dict(event_id=ev.event_id,rule=rule,reason='no_pre_expiry_exit'));continue
        limit=min(entry_i+(5 if exit_rule=='fixed5' else 20),valid_exit[-1])
        exit_i=limit;reason='fixed5' if exit_rule=='fixed5' and limit==entry_i+5 else 'expiry_or_sample_cap'
        if exit_rule=='normalize':
            # Exit decision after a settlement is executed at the NEXT settlement.
            for j in range(entry_i,limit):
                s=p.iloc[j][near]-p.iloc[j][far]
                if np.isfinite(s) and s<=0:
                    exit_i=j+1;reason='spread_nonpositive_next_settlement';break
            else:
                reason='max20' if limit==entry_i+20 else 'expiry_or_sample_cap'
        exit=idx[exit_i]
        if not core.bounded(sd,entry,exit):raise AssertionError(('cross_segment_trade',sd,entry,exit))
        if any(not np.isfinite(p.loc[date,[near,far]].to_numpy()).all() for date in idx[entry_i:exit_i+1]):
            skips.append(dict(event_id=ev.event_id,rule=rule,reason='missing_execution_or_held_price'));continue
        q=np.array([pair['q1'],pair['q5']]);pe=p.loc[entry,[near,far]].to_numpy();px=p.loc[exit,[near,far]].to_numpy()
        sides=int(2*abs(q).sum());gross=float(q@(px-pe)*1000)
        last_exit[ev.segment]=exit
        trades.append(dict(event_id=int(ev.event_id),segment=ev.segment,anchor_date=ev.signal_date,signal_date=sd,entry_date=entry,exit_date=exit,signal_timestamp=core.timestamp(sd),entry_timestamp=core.timestamp(entry),exit_timestamp=core.timestamp(exit),near=near,far=far,q1=int(q[0]),q5=int(q[1]),beta=pair['beta'],beta_exposure=pair['beta_exposure'],hedge_error=pair['hedge_error'],signal_gross=pair['signal_gross'],entry_gross=float(abs(q)@pe*1000),gross=gross,sides=sides,turnover=float(abs(q)@(pe+px)*1000),signal_near_settle=pair['signal_near_settle'],signal_far_settle=pair['signal_far_settle'],entry_near_settle=float(pe[0]),entry_far_settle=float(pe[1]),exit_near_settle=float(px[0]),exit_far_settle=float(px[1]),beta_history_first=pair['history_first'],beta_history_last=pair['history_last'],beta_history_n=pair['history_n'],strong_signal_date=ev.strong_signal_date,exit_signal_timestamp=core.timestamp(idx[exit_i-1]) if reason=='spread_nonpositive_next_settlement' else core.timestamp(sd),signal_rule='first_strong_expansion' if rule=='shock' else 'first_strong_expansion_then_same_ID_contraction',exit_reason=reason,held_sessions=exit_i-entry_i,net=gross-sides*15,rule=rule,exit_rule=exit_rule,hedge=hedge,delay=delay))
    return pd.DataFrame(trades),pd.DataFrame(skips)


def trades_account(data,trades,segment,cost=15):
    targets={}
    for tr in trades.itertuples():
        for date in data['p'].index[(data['p'].index>=tr.entry_date)&(data['p'].index<tr.exit_date)]:
            if date in targets:raise AssertionError('overlapping crisis trades')
            targets[date]={tr.near:int(tr.q1),tr.far:int(tr.q5)}
    d,fills=core.account(data,targets,*core.SEGMENTS[segment],cost=cost)
    ep=trades.copy()
    if len(ep):ep['net']=ep.gross-ep.sides*cost
    assert abs(d.net.sum()-(ep.net.sum() if len(ep) else 0))<1e-6
    if len(fills):
        annotated=[]
        for fill in fills.itertuples(index=False):
            active=ep[(ep.entry_date<=fill.date)&(ep.exit_date>=fill.date)]
            assert len(active)==1
            tr=active.iloc[0];r=fill._asdict()
            r.update(signal_timestamp=tr.signal_timestamp,entry_timestamp=tr.entry_timestamp,exit_timestamp=tr.exit_timestamp,event_id=int(tr.event_id),segment=segment,near=tr.near,far=tr.far)
            annotated.append(r)
        fills=pd.DataFrame(annotated)
    return d,fills,ep


def original_mr(data,hedge='ordinary',delay=1):
    f=data['f'];p=data['p'];idx=p.index;rows=[];targets={};active_signals=[]
    for i,sd in enumerate(idx):
        if core.segment(sd)=='warmup' or i+delay+1>=len(idx):continue
        entry=idx[i+delay];exit=idx[i+delay+1]
        if not core.bounded(sd,entry,exit):continue
        row=f.loc[sd]
        side=-np.sign(row.z_spread) if row.s15<0 and abs(row.z_spread)>1 else 0
        if not side:continue
        pair=clean_pair(data,sd,hedge,side=side)
        if pair is None:continue
        if min(data['expiry'][pair['near']],data['expiry'][pair['far']])<=entry:continue
        targets[entry]={pair['near']:pair['q1'],pair['far']:pair['q5']}
        active_signals.append(sd)
        rows.append(dict(signal_date=sd,entry_date=entry,exit_date=exit,signal_timestamp=core.timestamp(sd),entry_timestamp=core.timestamp(entry),exit_timestamp=core.timestamp(exit),segment=core.segment(sd),signal_rule='original_z60_abs_gt1_and_s15_lt0',signal_z_spread=row.z_spread,signal_s15=row.s15,**pair))
    # Group nearby nonzero signal dates into crisis-level episodes, not daily lot changes.
    records=pd.DataFrame(rows);last=-1000;episode=-1
    for j,row in records.iterrows():
        i=idx.get_loc(row.signal_date)
        if i-last>21 or (j and row.segment!=records.iloc[j-1].segment):episode+=1
        records.loc[j,'event_id']=episode;last=i
    stats=[];daily={};fills={};eps=[];loeo=[]
    for seg,(start,end) in core.SEGMENTS.items():
        for cost in core.CFG['costs_usd_contract_side']:
            d,fill=core.account(data,targets,start,end,cost)
            eprows=[]
            # Assign actual daily P&L/cost to non-overlapping crisis windows, extending one session for liquidation.
            rec=records.loc[records.segment==seg]
            used=set()
            for eid,g in rec.groupby('event_id'):
                begin=g.entry_date.min();lastentry=g.entry_date.max();lastpos=idx.get_loc(lastentry)
                finish=idx[min(lastpos+1,len(idx)-1)];finish=min(finish,pd.Timestamp(end))
                piece=d.loc[begin:finish]
                overlap=used.intersection(piece.index)
                if overlap:raise AssertionError('MR cluster overlap')
                used.update(piece.index)
                eprows.append(dict(event_id=int(eid),segment=seg,entry_date=begin,exit_date=finish,net=piece.net.sum(),gross=piece.gross.sum(),sides=int(piece.sides.sum())))
            ep=pd.DataFrame(eprows)
            assert abs((ep.net.sum() if len(ep) else 0)-d.net.sum())<1e-6
            m=core.metrics(d,ep);m['return_target_gross_pct']=m['net_usd']/core.GROSS*100;m.update(strategy='mr_backwardation',exit_rule='daily_original',hedge=hedge,delay=delay,cost=cost,segment=seg);m['verdict']=core.verdict(m,confirm=seg=='new');stats.append(m)
            if cost==15:
                daily[(seg,hedge,delay)]=d;fills[(seg,hedge,delay)]=fill
                if len(ep):
                    ep['hedge']=hedge;ep['delay']=delay;eps.append(ep)
                    for tr in ep.itertuples():loeo.append(dict(strategy='mr_backwardation',segment=seg,hedge=hedge,delay=delay,excluded_event=int(tr.event_id),net_without=d.net.sum()-tr.net))
    return pd.DataFrame(stats),records,daily,fills,pd.concat(eps,ignore_index=True) if eps else pd.DataFrame(),pd.DataFrame(loeo)


def plot_results(events,trajectories,curves,trades,stats):
    plots=[]
    if len(trajectories):
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for seg,g in trajectories.groupby('segment'):
            pivot=g.pivot(index='event_id',columns='horizon',values='spread_change')
            mean=pivot.mean();axes[0].plot(mean.index,mean.values,'o-',label=f'{seg}: n0={len(pivot)}')
            axes[1].hist(pivot[5].dropna(),bins=15,alpha=.5,label=seg)
        axes[0].axhline(0,color='gray',lw=.8);axes[0].set(xlabel='Source sessions after anchor',ylabel='F1–F5 change, VIX points',title='Fixed signal-date contracts; censored observations omitted')
        axes[1].set(xlabel='5-session spread change, points',ylabel='Crisis episodes',title='Distribution; each cluster contributes once')
        for ax in axes:ax.legend()
        name=PREFIX+'conditional_paths.png';fig.savefig(core.VAULT/name,dpi=150);plt.close(fig);plots.append(name)
    # Every detected anchor appears in an atlas, rather than selecting attractive crises.
    ids=events.event_id.to_list()
    for page,start in enumerate(range(0,len(ids),12),1):
        chosen=ids[start:start+12];fig,axes=plt.subplots(3,4,figsize=(16,11),layout='constrained')
        for ax,eid in zip(axes.ravel(),chosen):
            g=curves[(curves.event_id==eid)&(curves.kind=='observed_current_curve')]
            for h,hg in g.groupby('horizon'):ax.plot(hg.days_to_expiry,hg.price,'o-',ms=2,label=str(h))
            ev=events.loc[events.event_id==eid].iloc[0];ax.set_title(f'#{eid} {str(ev.signal_date.date())} ({ev.segment})',fontsize=9);ax.set_xlabel('Days to expiry');ax.set_ylabel('VX points');ax.legend(fontsize=6,ncol=4,title='Sessions',title_fontsize=6)
        for ax in axes.ravel()[len(chosen):]:ax.axis('off')
        name=PREFIX+f'episode_curves_{page:02}.png';fig.savefig(core.VAULT/name,dpi=130);plt.close(fig);plots.append(name)
    if len(trades):
        main=trades[(trades.hedge=='ordinary')&(trades.delay==1)]
        fig,ax=plt.subplots(figsize=(12,6),layout='constrained')
        for key,g in main.groupby(['rule','exit_rule']):
            g=g.sort_values('entry_date');ax.plot(g.exit_date,g.net.cumsum(),marker='.',label='/'.join(key))
        ax.set(xlabel='Exit date',ylabel='Cumulative net USD, $15/contract/side',title='Fixed-contract shock strategies, no reinvestment');ax.legend()
        name=PREFIX+'strategy_pnl.png';fig.savefig(core.VAULT/name,dpi=150);plt.close(fig);plots.append(name)
    return plots


def audit_cases(data,trades):
    """Rebuild representative decisions directly from original long-form source rows."""
    raw=data['raw'].set_index(['date','contract']);idx=data['p'].index
    ranks={}
    for date,g in data['raw'].groupby('date'):
        g=g.loc[(g.expiry>=date+pd.Timedelta(days=10))&g.Settle.gt(0)].sort_values('expiry')
        if len(g)>=5:ranks[date]=g.contract.iloc[[0,4]].tolist()
    def prices(date,cs):return np.array([raw.loc[(date,c),'Settle'] for c in cs],float)
    logs={date:np.log(prices(date,cs)[0]/prices(date,cs)[1]) for date,cs in ranks.items()}
    relative={}
    for j in range(1,len(idx)):
        date,prev=idx[j],idx[j-1]
        if prev not in ranks:continue
        cs=ranks[prev];r=prices(date,cs)/prices(prev,cs)-1
        relative[date]=r[0]-r[1]
    relative5=pd.Series(relative).reindex(idx).rolling(5).sum()
    rows=[]
    selected=trades[(trades.rule=='shock')&(trades.exit_rule=='fixed5')&(trades.hedge=='ordinary')&(trades.delay==1)]
    for seg,g in selected.groupby('segment'):
        tr=g.sort_values('signal_date').iloc[0];sd=pd.Timestamp(tr.signal_date);entry=pd.Timestamp(tr.entry_date);exit=pd.Timestamp(tr.exit_date);j=idx.get_loc(sd)
        cs=ranks[sd];ps=prices(sd,cs)
        history=pd.Series([logs.get(day,np.nan) for day in idx[j-60:j]])
        z=(logs[sd]-history.mean())/history.std()
        past=relative5.iloc[j-60:j];rz=(relative5.loc[sd]-past.mean())/past.std()
        assert z>2 or rz>2
        n=int(100000/(1000*sum(ps)));q=np.array([-n,n])
        assert list(cs)==[tr.near,tr.far] and list(q)==[tr.q1,tr.q5]
        assert idx[j+1]==entry and core.bounded(sd,entry,exit)
        assert all(raw.loc[(sd,c),'Total Volume']>=100 and raw.loc[(sd,c),'Open Interest']>=100 for c in cs)
        pe=prices(entry,cs);px=prices(exit,cs);gross=float(q@(px-pe)*1000);cost=int(2*abs(q).sum())*15
        assert abs(gross-tr.gross)<1e-7 and abs(gross-cost-tr.net)<1e-7
        assert core.timestamp(sd)<core.timestamp(entry)<core.timestamp(exit)
        rows.append(dict(segment=seg,event_id=int(tr.event_id),signal_date=sd,signal_timestamp=core.timestamp(sd),entry_timestamp=core.timestamp(entry),exit_timestamp=core.timestamp(exit),near=cs[0],far=cs[1],raw_signal_z_spread=z,raw_signal_relative_z=rz,raw_signal_near=ps[0],raw_signal_far=ps[1],q_near=int(q[0]),q_far=int(q[1]),entry_near=pe[0],entry_far=pe[1],exit_near=px[0],exit_far=px[1],gross_usd=gross,cost_usd=cost,net_usd=gross-cost,all_checks=True))
    return pd.DataFrame(rows)


def selfcheck():
    # Known beta recovers a two-for-one hedge from past observations only.
    dates=pd.bdate_range('2020-01-01',periods=75)
    x=np.arange(75,dtype=float);far=20+.01*x+.1*np.sin(x);near=10+2*(far-20)
    p=pd.DataFrame({'VX_2021-01-20':near,'VX_2021-05-19':far},index=dates)
    f=pd.DataFrame({'c1':'VX_2021-01-20','c5':'VX_2021-05-19'},index=dates)
    d=dict(p=p,f=f,v=p*1000,oi=p*1000)
    pair=clean_pair(d,dates[65],'beta')
    assert abs(pair['beta']-2)<1e-10
    modified={**d,'p':p.copy()};modified['p'].iloc[66:]*=3
    assert pair==clean_pair(modified,dates[65],'beta')
    assert not core.bounded('2022-12-30','2023-01-03','2023-01-04')
    q=core.lot_pair([20,25],[-1,2]);assert q[0]<0 and q[1]>0
    assert np.sum(abs(q)*[20,25])*1000<=core.GROSS
    print('E1 selfcheck: past-only fixed-ID beta, integer lots and sample boundary OK')


def run(data=None):
    selfcheck();data=data or core.load_data()
    events,triggers=detect_events(data);study_summary,paths,curves=study(data,events)
    allstats=[];alltrades=[];allskips=[];loeo=[];tables={'events.csv':events,'triggers.csv':triggers.reset_index(names='date'),'event_study.csv':study_summary,'trajectories.csv':paths,'curves.csv':curves}
    # A single delayed sensitivity, not an optimized latency grid.
    for delay in [1,2]:
        for hedge in ['ordinary','beta']:
            st,records,daily,fills,eps,l=original_mr(data,hedge,delay)
            allstats.append(st);loeo.append(l)
            tables[f'mr_decisions_{hedge}_d{delay}.csv']=records
            tables[f'mr_episodes_{hedge}_d{delay}.csv']=eps
            for key,d in daily.items():
                seg=key[0];tables[f'mr_daily_{seg}_{hedge}_d{delay}.csv']=d.reset_index()
                tables[f'mr_fills_{seg}_{hedge}_d{delay}.csv']=fills[key]
            for rule in ['shock','confirm']:
                for exit_rule in ['fixed5','normalize']:
                    tr,skip=fixed_trades(data,events,rule,exit_rule,hedge,delay)
                    if len(tr):alltrades.append(tr)
                    if len(skip):allskips.append(skip.assign(exit_rule=exit_rule,hedge=hedge,delay=delay))
                    for seg in core.SEGMENTS:
                        g=tr.loc[tr.segment==seg].copy() if len(tr) else tr
                        for cost in core.CFG['costs_usd_contract_side']:
                            d,fill,ep=trades_account(data,g,seg,cost)
                            m=core.metrics(d,ep);m['return_target_gross_pct']=m['net_usd']/core.GROSS*100;m.update(strategy=rule,exit_rule=exit_rule,hedge=hedge,delay=delay,cost=cost,segment=seg);m['verdict']=core.verdict(m,confirm=seg=='new');allstats.append(pd.DataFrame([m]))
                            if cost==15:
                                tables[f'{rule}_{exit_rule}_{hedge}_d{delay}_{seg}_daily.csv']=d.reset_index();tables[f'{rule}_{exit_rule}_{hedge}_d{delay}_{seg}_fills.csv']=fill
                                for row in ep.itertuples():loeo.append(pd.DataFrame([dict(strategy=rule,exit_rule=exit_rule,segment=seg,hedge=hedge,delay=delay,excluded_event=int(row.event_id),net_without=d.net.sum()-row.net)]))
    stats=pd.concat(allstats,ignore_index=True);trades=pd.concat(alltrades,ignore_index=True) if alltrades else pd.DataFrame()
    tables['strategy_metrics.csv']=stats;tables['shock_trades.csv']=trades;tables['raw_path_audit_cases.csv']=audit_cases(data,trades);tables['skipped.csv']=pd.concat(allskips,ignore_index=True) if allskips else pd.DataFrame();tables['leave_one_episode_out.csv']=pd.concat(loeo,ignore_index=True)
    plots=plot_results(events,paths,curves,trades,stats)
    metadata=dict(criteria=__doc__,config=core.CFG,core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),plots=plots,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),notes=['Official daily settlement is a price proxy, not guaranteed TAS fills.','Event clusters are selected without future outcomes; cross-boundary exits forbidden.','Maximum adverse widening and recovery are descriptive ex-post outcomes, never entry filters.','MR episodes grouped by <=21 source-session gaps; lot changes are not independent events.','Shock trades require the first causally observed z>2 or relative-return z>2 within a cluster; inversion alone is an event-study anchor, not sufficient trade entry.','A delayed confirmation is ignored while a previous fixed-contract crisis position remains open.'])
    out=core.ROOT/'futures_curve_v2_e1_results.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name,df in tables.items():z.writestr(name,df.to_csv(index=False))
        z.writestr('metadata.json',json.dumps(metadata,indent=2,default=str))
    print('E1 anchors',len(events),'segments',events.groupby('segment').size().to_dict(),flush=True)
    print(stats[(stats.cost==15)&(stats.delay==1)].to_string(index=False),flush=True)
    return dict(tables=tables,plots=plots,metadata=metadata)

if __name__=='__main__':run()
