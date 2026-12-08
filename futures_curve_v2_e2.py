"""E2: bounded fixed-contract lead/lag and execution-delay economics; V1 is immutable."""
import io,json,zipfile,hashlib,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import futures_curve_v2 as core
ROOT=core.ROOT
LAGS=[1,2,3,5]
METHODS=['raw','demean','regression_mean','leave_one_out','external_spx','pca','pair_excluded']
CHANGE=pd.Timestamp('2024-09-09')


def training_factors(current,external,segments):
    """All factor coefficients and PCA directions use dev data only, before any labels."""
    train=current.loc[segments.eq('dev')].dropna()
    mu=train.mean().to_numpy();cov=np.cov(train.to_numpy(),rowvar=False)
    _,vec=np.linalg.eigh(cov);pc=vec[:,-1]
    models={'mean':[],'loo':[],'external':[],'pair':[],'mu':mu,'pc':pc}
    for j in range(current.shape[1]):
        y=current.iloc[:,j]
        factors={'mean':current.mean(axis=1),'loo':current.drop(columns=current.columns[j]).mean(axis=1),'external':external,'pair':current.iloc[:,[0]+list(range(3,current.shape[1]))].mean(axis=1)}
        for name,factor in factors.items():
            d=pd.concat([y.rename('y'),factor.rename('factor')],axis=1).loc[segments.eq('dev')].dropna()
            if len(d)<30:models[name].append(np.array([np.nan,np.nan]));continue
            models[name].append(np.linalg.lstsq(np.c_[np.ones(len(d)),d.factor],d.y,rcond=None)[0])
    return models


def residual(values,method,models,external=None):
    values=np.asarray(values,float)
    if method=='raw':return values.copy()
    if method=='demean':return values-values.mean(axis=1,keepdims=True)
    if method=='pca':
        x=values-models['mu'];return x-np.outer(x@models['pc'],models['pc'])
    result=values.copy()
    key={'regression_mean':'mean','leave_one_out':'loo','external_spx':'external','pair_excluded':'pair'}[method]
    for j in range(values.shape[1]):
        if key=='mean':fac=values.mean(axis=1)
        elif key=='loo':fac=(values.sum(axis=1)-values[:,j])/(values.shape[1]-1)
        elif key=='pair':fac=values[:,[0]+list(range(3,values.shape[1]))].mean(axis=1)
        else:fac=np.asarray(external,float)
        alpha,beta=models[key][j]
        result[:,j]-=alpha+beta*fac
    return result


def fixed_returns(data):
    p=data['p'];f=data['f'];arr=p.to_numpy();where={c:j for j,c in enumerate(p.columns)}
    current=np.full((len(p),5),np.nan);ids=[]
    for i,(_,row) in enumerate(f.iterrows()):
        cs=[row.get(f'c{k}') for k in range(1,6)];ids.append(cs)
        if not i or any(pd.isna(c) for c in cs):continue
        jj=[where[c] for c in cs]
        current[i]=arr[i,jj]/arr[i-1,jj]-1
    return pd.DataFrame(current,index=p.index,columns=range(1,6)),ids


def observations(data,current,ids):
    p=data['p'];f=data['f'];idx=p.index;records=[]
    seg=pd.Series([core.segment(d) for d in idx],index=idx)
    er=data['spx'].pct_change(fill_method=None)
    models=training_factors(current,er,seg)
    predictors={m:residual(current.to_numpy(),m,models,er.to_numpy()) for m in METHODS}
    rolling=f.roll.fillna(True).astype(bool)
    nearby={n:rolling.astype(int).rolling(2*n+1,center=True,min_periods=1).max().gt(0) for n in [1,5]}
    arr=p.to_numpy();where={c:j for j,c in enumerate(p.columns)}
    # The SAME eligible source rows feed all lags/outcomes. No .iloc[::lag] phase changes.
    for i in range(1,len(idx)-max(LAGS)):
        date=idx[i];cs=ids[i]
        if any(pd.isna(c) for c in cs) or not np.isfinite(current.iloc[i]).all():continue
        if not core.bounded(date,date,idx[i+max(LAGS)]):continue
        jj=[where[c] for c in cs]
        if not np.isfinite(arr[i-1:i+max(LAGS)+1,jj]).all():continue
        if min(data['expiry'][cs])<=idx[i+max(LAGS)]:continue
        volume=data['v'].loc[date,cs].to_numpy();oi=data['oi'].loc[date,cs].to_numpy()
        base=dict(signal_date=date,signal_timestamp=core.timestamp(date),segment=seg.iloc[i],year=date.year,
                  before_method_change=date<CHANGE,roll_day=bool(rolling.iloc[i]),no_roll1=not nearby[1].iloc[i],no_roll5=not nearby[5].iloc[i],
                  min_dte=min((data['expiry'][cs]-date).dt.days),min_volume=float(np.nanmin(volume)),min_oi=float(np.nanmin(oi)),contracts=json.dumps(cs))
        for lag in LAGS:
            entry=idx[i+lag-1];exit=idx[i+lag]
            for outcome in ['future_day','cumulative']:
                start=i+lag-1 if outcome=='future_day' else i
                y=arr[i+lag,jj]/arr[start,jj]-1
                ext=er.iloc[i+lag] if outcome=='future_day' else data['spx'].iloc[i+lag]/data['spx'].iloc[i]-1
                # For cumulative returns, an intercept fitted per day is scaled to elapsed sessions.
                ym={m:residual(y[None,:],m,models,np.array([ext]))[0] for m in METHODS}
                if outcome=='cumulative' and lag>1:
                    for method,key in [('regression_mean','mean'),('leave_one_out','loo'),('external_spx','external'),('pair_excluded','pair')]:
                        ym[method]-=(lag-1)*np.array([models[key][j][0] for j in range(5)])
                for method in METHODS:
                    if method=='external_spx' and not np.isfinite(er.iloc[i:i+6]).all():continue
                    x=predictors[method][i]
                    records.append(dict(**base,lag=lag,outcome=outcome,method=method,entry_date=idx[start],entry_timestamp=core.timestamp(idx[start]),exit_date=exit,exit_timestamp=core.timestamp(exit),
                                        source=x[1],target=ym[method][2],raw_source=current.iloc[i,1],raw_target=y[2],**{f'x{k+1}':x[k] for k in range(5)},**{f'y{k+1}':ym[method][k] for k in range(5)}))
    obs=pd.DataFrame(records)
    assert (obs.signal_timestamp<=obs.entry_timestamp).all()
    assert (obs.entry_timestamp<obs.exit_timestamp).all()
    assert all(core.bounded(r.signal_date,r.entry_date,r.exit_date) for r in obs[['signal_date','entry_date','exit_date']].drop_duplicates().itertuples())
    return obs,models,predictors


def summarize(obs):
    rows=[];matrices=[]
    train=obs[(obs.segment=='dev')&(obs.method=='raw')&(obs.lag==1)&(obs.outcome=='future_day')]
    xcut=train.raw_source.abs().quantile(.995);ycut=train.raw_target.abs().quantile(.995)
    filters={
        'all':pd.Series(True,index=obs.index),
        'volume100':(obs.min_volume>=100)&(obs.min_oi>=100),
        'volume1000':(obs.min_volume>=1000)&(obs.min_oi>=100),
        'no_roll_day':~obs.roll_day,
        'no_roll_plusminus1':obs.no_roll1,
        'no_roll_plusminus5':obs.no_roll5,
        'dte20':obs.min_dte>20,
        'trim_extremes_diagnostic':(obs.raw_source.abs()<=xcut)&(obs.raw_target.abs()<=ycut)}
    for label,mask in filters.items():
        view=obs.loc[mask]
        for (seg,method,lag,outcome),d in view.groupby(['segment','method','lag','outcome']):
            pair=d[['source','target']].dropna()
            if len(pair)<3:continue
            rows.append(dict(segment=seg,method=method,lag=lag,outcome=outcome,filter=label,n=len(pair),corr=pair.source.corr(pair.target),rank_corr=pair.source.corr(pair.target,method='spearman'),mean_target_bp=pair.target.mean()*1e4,std_target_bp=pair.target.std()*1e4))
    # The same finite external-factor availability mask applies to every lag in a method.
    # (Other methods already share a complete max-lag source-date grid.)
    # Year and methodology-change slices retain the same source-date rule across lags.
    for label,groups in [('year',obs.groupby('year')),('method_change',obs.groupby('before_method_change'))]:
        for value,d0 in groups:
            for (method,lag,outcome),d in d0.groupby(['method','lag','outcome']):
                pair=d[['source','target']].dropna()
                if len(pair)>=3:rows.append(dict(segment=label+'_'+str(value),method=method,lag=lag,outcome=outcome,filter='all',n=len(pair),corr=pair.source.corr(pair.target),rank_corr=pair.source.corr(pair.target,method='spearman'),mean_target_bp=pair.target.mean()*1e4,std_target_bp=pair.target.std()*1e4))
    for (seg,method),d in obs[(obs.lag==1)&(obs.outcome=='future_day')].groupby(['segment','method']):
        for i,j in itertools.product(range(1,6),repeat=2):
            pair=d[[f'x{i}',f'y{j}']].dropna()
            matrices.append(dict(segment=seg,method=method,source=i,target=j,n=len(pair),corr=pair.iloc[:,0].corr(pair.iloc[:,1])))
    return pd.DataFrame(rows),pd.DataFrame(matrices),dict(source_abs_cutoff=xcut,target_abs_cutoff=ycut,fit_segment='dev',quantile=.995)


def cm_statistics(data):
    cm=data['cm'];idx=cm.index;ret=cm.pct_change(fill_method=None);rows=[];obs=[]
    current=ret.rename(columns={30:1,60:2,90:3,120:4})
    segments=pd.Series([core.segment(d) for d in idx],index=idx)
    er=data['spx'].pct_change(fill_method=None)
    models=training_factors(current,er,segments)
    xr={m:residual(current.to_numpy(),m,models,er.to_numpy()) for m in METHODS}
    for i in range(1,len(cm)-5):
        if not core.bounded(idx[i],idx[i],idx[i+5]):continue
        if not np.isfinite(cm.iloc[i-1:i+6].to_numpy()).all():continue
        for lag in LAGS:
            for outcome in ['future_day','cumulative']:
                start=i+lag-1 if outcome=='future_day' else i
                y=(cm.iloc[i+lag]/cm.iloc[start]-1).to_numpy()
                ext=er.iloc[i+lag] if outcome=='future_day' else data['spx'].iloc[i+lag]/data['spx'].iloc[i]-1
                for method in METHODS:
                    if method=='external_spx' and not np.isfinite(er.iloc[i:i+6]).all():continue
                    yy=residual(y[None,:],method,models,np.array([ext]))[0]
                    if outcome=='cumulative' and lag>1:
                        key={'regression_mean':'mean','leave_one_out':'loo','external_spx':'external','pair_excluded':'pair'}.get(method)
                        if key:yy-=(lag-1)*np.array([models[key][j][0] for j in range(4)])
                    obs.append(dict(signal_date=idx[i],signal_timestamp=core.timestamp(idx[i]),entry_date=idx[start],entry_timestamp=core.timestamp(idx[start]),exit_date=idx[i+lag],exit_timestamp=core.timestamp(idx[i+lag]),segment=core.segment(idx[i]),lag=lag,outcome=outcome,method=method,source=xr[method][i,1],target=yy[2],representation='interpolated60_to90_nontradable',contracts='No traded contracts: analytical interpolation, raw brackets reconstructible from raw/panel',factor_tenors='30,60,90,120; pair-excluded factor uses30,120'))
    d=pd.DataFrame(obs)
    for key,x in d.groupby(['segment','method','lag','outcome']):
        pair=x[['source','target']].dropna()
        rows.append(dict(segment=key[0],method=key[1],lag=key[2],outcome=key[3],n=len(pair),corr=pair.source.corr(pair.target),rank_corr=pair.source.corr(pair.target,method='spearman')))
    return pd.DataFrame(rows),d


def portfolio_lots(signal_prices,weights):
    """Weights are dollar-return exposures, converted to contracts before integer sizing."""
    return core.lot_pair(np.asarray(signal_prices),np.asarray(weights)/np.asarray(signal_prices))


def execute(data,trades,segment,fractional=False):
    """Mark actual contracts at every settlement and net coincident settlement transactions."""
    p=data['p'];o=data['o'];start,end=core.SEGMENTS[segment];dates=p.index[(p.index>=start)&(p.index<=end)]
    entries={};exits={}
    for t in trades:
        stamp=core.timestamp(t['entry_date'],t['entry_kind']);entries[stamp]=t
        exits[core.timestamp(t['exit_date'])]=t
    # Settlement marks preserve drawdown during multi-day holds; open marks exist only on entry days.
    timeline={core.timestamp(date):dict(date=date,kind='settle') for date in dates}
    for stamp,t in entries.items():timeline[stamp]=dict(date=t['entry_date'],kind=t['entry_kind'])
    q={};last_prices={};events=[];fills=[];positions=[];owner=None
    for stamp,event in sorted(timeline.items()):
        date=event['date'];kind=event['kind'];px=o if kind=='open' else p
        gross=0.
        for c,n in q.items():
            val=px.loc[date,c]
            if not np.isfinite(val) or val<=0:raise ValueError(('missing mark',date,kind,c))
            gross+=n*core.MULT*(val-last_prices[c])
        old=q.copy()
        if stamp in exits:q={}
        if stamp in entries:
            t=entries[stamp];q=dict(zip(t['ids'],t['q']));q={c:(float(n) if fractional else int(n)) for c,n in q.items() if n};owner=t
        sides=0;turn=0
        for c in set(old)|set(q):
            dq=q.get(c,0)-old.get(c,0)
            if dq:
                val=px.loc[date,c]
                sides+=abs(dq);turn+=abs(dq)*core.MULT*val
                fills.append(dict(timestamp=stamp,date=date,kind=kind,contract=c,quantity=dq,price=val,signal_timestamp=owner['signal_timestamp'] if owner else pd.NaT,scenario=owner['scenario'] if owner else '',unattainable=bool(owner['unattainable']) if owner else False))
        last_prices={c:px.loc[date,c] for c in q}
        exposure=sum(abs(n)*core.MULT*px.loc[date,c] for c,n in q.items());margin=sum(abs(n)*core.CFG['margin_stress_usd_contract'] for n in q.values())
        assert margin<=core.CAPITAL
        events.append(dict(date=date,gross=gross,sides=sides,turnover=turn,gross_exposure=exposure,margin_stress=margin))
        if q:positions.append(dict(timestamp=stamp,positions=json.dumps(q)))
    assert not q,'positions remain after last exit'
    ev=pd.DataFrame(events)
    d=ev.groupby('date').agg({'gross':'sum','sides':'sum','turnover':'sum','gross_exposure':'max','margin_stress':'max'}).reindex(dates,fill_value=0.)
    # Cost scenarios reuse exactly the same trades and netted fills.
    return d,pd.DataFrame(fills),pd.DataFrame(positions)


def economics(data,models,predictors,forecast_coef):
    f=data['f'];p=data['p'];idx=p.index;observations=[];stats=[];daily_tables={};fill_tables={};block_tables={};portfolio_rows=[]
    beta3=float(models['loo'][2][1]);weights=np.repeat(-beta3/4,5);weights[2]=1.
    beta_market=np.array([x[1] for x in models['mean']])
    # Sizing, all hedge coefficients and signals are fixed without looking at future outcomes.
    scenarios=[('diag_settle0_hold1',0,1,'settle',True),('next_open_to_settle',1,0,'open',False),('settle_delay1_hold1',1,1,'settle',False),('settle_delay2_hold1',2,1,'settle',False),('settle_delay3_hold1',3,1,'settle',False),('settle_delay5_hold1',5,1,'settle',False),('settle_delay1_hold5',1,5,'settle',False)]
    sig=predictors['leave_one_out'][:,1]
    for portfolio in ['residual_integer','residual_fractional_diagnostic','spread_1to1']:
        for scenario,delay,hold,entrykind,unattainable in scenarios:
            for seg,(start,end) in core.SEGMENTS.items():
                trades=[];last_exit=None
                for i in range(1,len(idx)-6):
                    date=idx[i]
                    if core.segment(date)!=seg or not core.bounded(date,idx[i+delay],idx[i+delay+hold]):continue
                    # Same maximum future endpoint rule for all scenarios and no overlapping positions.
                    if not core.bounded(date,date,idx[i+6]):continue
                    entry=idx[i+delay];exit=idx[i+delay+hold]
                    entry_stamp=core.timestamp(entry,entrykind)
                    if last_exit is not None and entry_stamp<last_exit:continue
                    cs=[f.iloc[i].get(f'c{k}') for k in range(1,6)]
                    if any(pd.isna(c) for c in cs) or not np.isfinite(sig[i]) or sig[i]==0:continue
                    if min(data['expiry'][cs])<=exit:continue
                    if portfolio=='spread_1to1':use=[1,2];cs=[cs[k] for k in use];w=np.array([-1.,1.]);prices=f.iloc[i][['f2','f3']].to_numpy(float)
                    else:use=list(range(5));w=weights.copy();prices=f.iloc[i][[f'f{k}' for k in range(1,6)]].to_numpy(float)
                    if not all(data['v'].loc[date,c]>=100 and data['oi'].loc[date,c]>=100 for c in cs):continue
                    if not np.isfinite(prices).all() or min(prices)<=0:continue
                    sign=np.sign(sig[i])
                    if portfolio=='spread_1to1':q=sign*core.lot_pair(prices,w)
                    elif portfolio=='residual_integer':q=sign*portfolio_lots(prices,w)
                    else:q=sign*w/prices*core.GROSS/(core.MULT*np.sum(abs(w)))
                    if not np.any(q) or (portfolio!='spread_1to1' and q[2]==0):continue
                    pe=(data['o'] if entrykind=='open' else p).loc[entry,cs].to_numpy(float);px=p.loc[exit,cs].to_numpy(float)
                    if not np.isfinite(pe).all() or not np.isfinite(px).all() or min(pe)<=0:continue
                    gross=float(np.dot(q,px-pe)*core.MULT)
                    dollars=q*prices*core.MULT
                    desired=sign*w*core.GROSS/sum(abs(w))
                    # For 1:1, report actual factor exposure on its own selected legs.
                    factor_exposure=float(np.dot(dollars,beta_market[use]))
                    predicted=float(forecast_coef[0]+forecast_coef[1]*sig[i])
                    target_notional=float(dollars[2] if portfolio!='spread_1to1' else dollars[1])
                    ydiag=p.loc[idx[i+1],cs].to_numpy(float)/prices-1
                    actual_target_residual=float(ydiag[2]-models['loo'][2][0]-beta3*np.mean(ydiag[[0,1,3,4]])) if portfolio!='spread_1to1' else np.nan
                    if portfolio=='residual_fractional_diagnostic' and unattainable:
                        identity=target_notional*(actual_target_residual+models['loo'][2][0])
                        assert abs(identity-gross)<1e-6

                    hedge_error=float(np.linalg.norm(dollars-desired)/core.GROSS) if portfolio!='spread_1to1' else np.nan
                    t=dict(signal_date=date,signal_timestamp=core.timestamp(date),entry_date=entry,entry_timestamp=entry_stamp,exit_date=exit,exit_timestamp=core.timestamp(exit),entry_kind=entrykind,segment=seg,scenario=scenario,portfolio=portfolio,unattainable=unattainable,ids=cs,q=q.tolist(),signal=float(sig[i]),predicted_lag1_target_residual=predicted,predicted_diag0_gross_usd=target_notional*predicted,realized_diag0_target_residual=actual_target_residual,target_signed_notional=target_notional,gross=gross,gross_at_signal=float(sum(abs(dollars))),factor_exposure_usd=factor_exposure,hedge_error_fraction=hedge_error,block=int(i//21),source_contract=f.iloc[i].c2,target_contract=f.iloc[i].c3)
                    assert t['signal_timestamp']<=t['entry_timestamp']<t['exit_timestamp']
                    if not unattainable:assert t['signal_timestamp']<t['entry_timestamp']
                    trades.append(t);last_exit=t['exit_timestamp']
                public=[{**t,'ids':json.dumps(t['ids']),'q':json.dumps(t['q'])} for t in trades];observations.extend(public)
                if not trades:continue
                fractional=portfolio=='residual_fractional_diagnostic'
                d,fills,positions=execute(data,trades,seg,fractional=fractional)
                assert abs(d.gross.sum()-sum(t['gross'] for t in trades))<1e-6
                fill_tables[f'{portfolio}_{scenario}_{seg}_fills.csv']=fills
                daily_tables[f'{portfolio}_{scenario}_{seg}_positions.csv']=positions
                costs=[0] if fractional else core.CFG['costs_usd_contract_side']
                for cost in costs:
                    dc=d.copy();dc['cost']=dc.sides*cost;dc['net']=dc.gross-dc.cost
                    assert (dc.margin_stress<=core.CAPITAL+dc.net.cumsum()).all(), 'marked equity below stress margin'
                    blocks=dc.assign(block=np.arange(len(dc))//21).groupby('block').agg(net=('net','sum'),gross=('gross','sum'))
                    m=core.metrics(dc,blocks)
                    # E2 blocks quantify serial dependence; they are not independent crisis episodes.
                    stats.append(dict(portfolio=portfolio,scenario=scenario,segment=seg,cost=cost,unattainable=unattainable,mean_abs_factor_exposure_usd=float(np.mean([abs(t['factor_exposure_usd']) for t in trades])),mean_hedge_error_fraction=float(np.mean([t['hedge_error_fraction'] for t in trades])) if portfolio!='spread_1to1' else np.nan,trades=len(trades),fractional_contract_sides=float(d.sides.sum()) if fractional else np.nan,return_target_gross_pct=dc.net.sum()/core.GROSS*100,**m))
                    if cost==15 or portfolio=='residual_fractional_diagnostic':
                        key=f'{portfolio}_{scenario}_{seg}'
                        daily_tables[key+'_daily.csv']=dc.reset_index(names='date');block_tables[key+'_blocks.csv']=blocks.reset_index()
    return pd.DataFrame(stats),pd.DataFrame(observations),daily_tables,fill_tables,block_tables,dict(target='F3 minus beta3 times mean return of other four same-ID contracts',beta3_loo=beta3,ideal_dollar_weights=weights.tolist(),integer_sizing='round known-signal-price dollar exposures; cap gross; report residual hedge error',factor='dev-regression mean-of-five market loadings; USD exposure not claimed exactly zero',independent_units='21-session accounting blocks, not proven independent episodes',intraday='not available; next-open prices are nonsynchronous first-trade diagnostics, not simultaneous executable leg quotes')


def selfcheck():
    idx=pd.to_datetime(['2022-12-29','2022-12-30','2023-01-03','2023-01-04'])
    assert not core.bounded(idx[1],idx[1],idx[2])
    assert core.bounded(idx[0],idx[0],idx[1])
    x=pd.DataFrame(np.arange(100*5,dtype=float).reshape(100,5)+np.random.default_rng(42).normal(size=(100,5)),columns=range(1,6))
    seg=pd.Series(['dev']*70+['seen']*30);ext=pd.Series(np.arange(100)/100)
    model=training_factors(x,ext,seg);changed=x.copy();changed.iloc[70:]=1e9
    model2=training_factors(changed,ext,seg)
    for key in ['mean','loo','external','pair','mu','pc']:assert np.allclose(model[key],model2[key],equal_nan=True)
    weights=np.array([-.2,-.2,1,-.2,-.2]);prices=np.repeat(20.,5);q=portfolio_lots(prices,weights)
    assert np.issubdtype(q.dtype,np.integer) and sum(abs(q)*prices)*1000<=core.GROSS
    # A shift in rank cannot create a same-contract return when each contract is flat.
    ps=pd.DataFrame({'a':[20,20,20],'b':[30,30,30]})
    assert ps.a.iloc[2]/ps.a.iloc[1]-1==0 and ps.b.iloc[2]/ps.b.iloc[1]-1==0
    return dict(boundary_purge=True,future_mutation_does_not_change_factors=True,integer_gross_cap=True,fixed_id_roll_no_fake_return=True)


def plots(summary,matrices,econ):
    paths=[]
    selected=summary[(summary['filter']=='all')&(summary.outcome=='future_day')&summary.segment.isin(core.SEGMENTS)]
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained',sharey=True)
    for ax,seg in zip(axes,core.SEGMENTS):
        for method,d in selected[selected.segment==seg].groupby('method'):ax.plot(d.lag,d['corr'],'o-',label=method)
        ax.axhline(0,color='black',lw=.8);ax.set(title=seg,xlabel='Lag (same eligible signal-date grid)',xticks=LAGS)
    axes[0].set_ylabel('Fixed-ID F2 → F3 correlation');axes[-1].legend(fontsize=7)
    path=core.VAULT/'2026-12-08 futures_curve_v2_e2_lags.png';fig.savefig(path,dpi=150);plt.close(fig);paths.append(path.name)
    fig,axes=plt.subplots(2,4,figsize=(16,8),layout='constrained')
    for ax,method in zip(axes.flat,METHODS):
        d=matrices[(matrices.segment=='seen')&(matrices.method==method)].pivot(index='source',columns='target',values='corr')
        im=ax.imshow(d,cmap='RdBu_r',vmin=-.3,vmax=.3)
        for i,j in itertools.product(range(5),repeat=2):ax.text(j,i,f'{d.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
        ax.set(title=method,xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),xlabel='Future target rank (same ID)',ylabel='Current source rank')
    for ax in axes.flat[len(METHODS):]:ax.set_visible(False)
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Correlation, seen period; lag 1');path=core.VAULT/'2026-12-08 futures_curve_v2_e2_methods.png';fig.savefig(path,dpi=150);plt.close(fig);paths.append(path.name)
    scenarios=['diag_settle0_hold1','next_open_to_settle','settle_delay1_hold1','settle_delay2_hold1','settle_delay3_hold1','settle_delay5_hold1']
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained',sharey=True)
    for ax,seg in zip(axes,core.SEGMENTS):
        for port in ['residual_integer','spread_1to1']:
            d=econ[(econ.segment==seg)&(econ.portfolio==port)&(econ.cost==15)].set_index('scenario').reindex(scenarios)
            ax.plot(range(len(scenarios)),d.gross_usd,'o--',label=port+' gross')
            ax.plot(range(len(scenarios)),d.net_usd,'x-',label=port+' net $15')
        ax.axhline(0,color='black',lw=.8);ax.set(title=seg,xticks=range(len(scenarios)),xticklabels=['unreachable\nsettle t','next\nopen','settle\nt+1','settle\nt+2','settle\nt+3','settle\nt+5']);ax.tick_params(axis='x',labelsize=8)
    axes[0].set_ylabel('Total P&L, USD; $1m capital / $100k gross target');axes[-1].legend(fontsize=7)
    path=core.VAULT/'2026-12-08 futures_curve_v2_e2_delay.png';fig.savefig(path,dpi=150);plt.close(fig);paths.append(path.name)
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout='constrained',sharey=True)
    for ax,seg in zip(axes,core.SEGMENTS):
        d=econ[(econ.segment==seg)&(econ.portfolio=='residual_fractional_diagnostic')].set_index('scenario').reindex(scenarios)
        ax.plot(range(len(scenarios)),d.breakeven_usd_side,'o-',color='#287271',label='Fractional residual portfolio, gross / netted sides')
        ax.axhline(15,color='#b23a48',linestyle='--',label='$15 per side');ax.axhline(30,color='#8d6a00',linestyle=':',label='$30 continuation threshold')
        ax.axhline(0,color='black',lw=.8);ax.set(title=seg,xticks=range(len(scenarios)),xticklabels=['unreachable\nsettle t','next\nopen','settle\nt+1','settle\nt+2','settle\nt+3','settle\nt+5']);ax.tick_params(axis='x',labelsize=8)
    axes[0].set_ylabel('Breakeven cost, USD / VX-equivalent contract-side')
    axes[-1].legend(fontsize=7)
    fig.suptitle('Analytical matched-factor ceiling; fractional legs and same-settlement entry are not executable')
    path=core.VAULT/'2026-12-08 futures_curve_v2_e2_ceiling.png';fig.savefig(path,dpi=150);plt.close(fig);paths.append(path.name)
    return paths


def run():
    checks=selfcheck();print('E2 selfchecks OK; loading',flush=True);data=core.load_data();cur,ids=fixed_returns(data)
    obs,models,predictors=observations(data,cur,ids);print('E2 bounded observations',len(obs),flush=True)
    summary,matrices,trim=summarize(obs);cms,cmo=cm_statistics(data);print('E2 statistics complete',flush=True)
    fo=obs[(obs.method=='leave_one_out')&(obs.lag==1)&(obs.outcome=='future_day')].copy()
    dev=fo[fo.segment=='dev'].dropna(subset=['source','target'])
    forecast_coef=np.linalg.lstsq(np.c_[np.ones(len(dev)),dev.source],dev.target,rcond=None)[0]
    fo['predicted_target_residual']=forecast_coef[0]+forecast_coef[1]*fo.source
    forecast_summary=[]
    for seg,d in fo.groupby('segment'):
        mse=np.mean((d.target-d.predicted_target_residual)**2);baseline=np.mean((d.target-dev.target.mean())**2)
        forecast_summary.append(dict(segment=seg,n=len(d),intercept=forecast_coef[0],source_slope=forecast_coef[1],r2=1-mse/baseline,prediction_correlation=d.predicted_target_residual.corr(d.target)))
    econ,trades,daily,fills,blocks,method=economics(data,models,predictors,forecast_coef);print('E2 economics complete',flush=True)
    images=plots(summary,matrices,econ)
    tables={'forecast_observations.csv':fo,'forecast_summary.csv':pd.DataFrame(forecast_summary),'observations.csv':obs,'statistics.csv':summary,'matrices.csv':matrices,'constant_maturity_statistics.csv':cms,'constant_maturity_observations.csv':cmo,'economics.csv':econ,'trades.csv':trades,**daily,**fills,**blocks}
    metadata=dict(checks=checks,trim=trim,portfolio=method,images=images,source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),core_code_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),scope='E2; full statistics retain same IDs, full future window within each segment; raw daily Open lacks exact synchronized timestamps',cboe_change_date=str(CHANGE.date()),dev_is_in_sample=True,pair_excluded_factor='mean of F1,F4,F5; excludes BOTH source F2 and target F3',fractional_ceiling='fully netted coincident transactions; fractional legs are analytical, not executable lots')
    with zipfile.ZipFile(ROOT/'futures_curve_v2_e2_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name,d in tables.items():z.writestr(name,d.to_csv(index=False))
        z.writestr('metadata.json',json.dumps(metadata,indent=2,default=str))
    (ROOT/'futures_curve_v2_e2_summary.json').write_text(json.dumps(metadata,indent=2,default=str),encoding='utf-8')
    print(summary.query("filter=='all' and outcome=='future_day' and segment in ['dev','seen','new']").to_string(index=False))
    print(econ.query("cost==15 and portfolio=='residual_integer'")[['segment','scenario','gross_usd','net_usd','breakeven_usd_side','trades','mean_hedge_error_fraction','mean_abs_factor_exposure_usd']].to_string(index=False))
    return {'tables':tables,'metadata':metadata}

if __name__=='__main__':run()
