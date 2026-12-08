"""E3 discrete decomposition and E4 daily literature/ridge adaptations."""
import io,json,zipfile,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import futures_curve_v2 as c

def business_days(date,expiry,index):
    if expiry<=index[-1]:return int(index.searchsorted(expiry,side='right')-index.searchsorted(date,side='right'))
    return int(np.busday_count(np.datetime64(date.date(),'D')+1,np.datetime64(expiry.date(),'D')+1))

def curve_value(d,date,tau,anchor=False):
    p=d['p'].loc[date];days=(d['expiry']-date).dt.days
    ok=p.gt(0)&days.gt(0);x=days[ok].to_numpy(float);y=p[ok].to_numpy(float)
    if anchor and pd.notna(d['spot'].loc[date]):x=np.r_[0.,x];y=np.r_[d['spot'].loc[date],y]
    order=np.argsort(x);x=x[order];y=y[order]
    return np.interp(tau,x,y) if len(x)>1 and x.min()<=tau<=x.max() else np.nan

def model_features(d):
    cm=d['cm'];f=d['f'];x=pd.DataFrame(index=f.index)
    x['carry']=np.log(cm[60]/cm[30])*365.25/30
    x['level']=d['spot'];x['mom']=f.mom20
    rd=[]
    for i,date in enumerate(f.index):
        con=f.loc[date,'c1']
        if pd.isna(con) or i+1>=len(f):rd.append(np.nan);continue
        tau=(d['expiry'][con]-date).days
        dt=(f.index[i+1]-date).days
        rd.append(curve_value(d,date,tau-dt,True)-d['p'].loc[date,con])
    x['roll_down']=rd
    x['curv']=np.log(cm[90])-2*np.log(cm[60])+np.log(cm[30])
    x['slope_change']=x.carry.diff(5)
    return x

def ridge_forecast(x,labels,cols,target):
    records=labels.copy();train=records[(records.segment=='dev')&records.bounded]
    train=train.join(x[cols],on='signal_date').dropna(subset=cols+[target])
    if len(train)<50:return pd.Series(np.nan,index=labels.index),{}
    mu=train[cols].mean();sd=train[cols].std().replace(0,1)
    xx=np.c_[np.ones(len(train)),((train[cols]-mu)/sd).to_numpy()]
    beta=np.linalg.solve(xx.T@xx+np.diag([0]+[10]*len(cols)),xx.T@train[target])
    mat=x[cols].reindex(records.signal_date);mat.index=records.index
    pred=pd.Series(np.c_[np.ones(len(mat)),((mat-mu)/sd).to_numpy()]@beta,index=records.index)
    return pred,dict(coefficients=beta.tolist(),mu=mu.to_dict(),sd=sd.to_dict(),train_n=len(train),target=target)

def portfolio(d,signal,hedge=False,business_front=False,fixed_hold=None,exit_threshold=False):
    p=d['p'];f=d['f'];targets={};rows=[];eqextra={}
    # Daily target rules, not synthetic rank price returns.
    if not fixed_hold:
        for i in range(1,len(p)):
            sd=p.index[i-1];date=p.index[i]
            if i+1>=len(p) or not c.bounded(sd,date,p.index[i+1]):continue
            row=f.loc[sd];side=signal.get(sd,np.nan)
            if not np.isfinite(side) or side==0 or pd.isna(row.c1):continue
            contract=row.c1
            if not(d['v'].loc[sd,contract]>=100 and d['oi'].loc[sd,contract]>=100):continue
            n=int(c.GROSS/(1000*p.loc[sd,contract]));q={contract:int(np.sign(side))*n}
            targets[date]=q
            rows.append(dict(signal_date=sd,entry_date=date,exit_date=p.index[i+1] if i+1<len(p) else date,signal_timestamp=c.timestamp(sd)+pd.Timedelta(minutes=15),entry_timestamp=c.timestamp(date),exit_timestamp=c.timestamp(p.index[i+1] if i+1<len(p) else date),contract=contract,quantity=q[contract],signal=side,segment=c.segment(sd)))
        return targets,pd.DataFrame(rows)
    # Paper-inspired discrete five-session, no overlapping positions; labels saved per actual episode.
    i=1
    while i<len(p)-2:
        sd=p.index[i-1];entry=p.index[i];seg=c.segment(sd)
        if seg=='warmup' or not c.bounded(sd,entry,entry):i+=1;continue
        side=signal.get(sd,np.nan)
        if not np.isfinite(side) or side==0:i+=1;continue
        candidates=[]
        for con in d['expiry'].index:
            exp=d['expiry'][con]
            bdays=business_days(sd,exp,p.index)
            # Current observed calendar truncates at END; use weekdays for not-yet-expired late contracts.
            if exp>p.index[-1]:bdays=business_days(sd,exp,p.index)
            if bdays>=10 and p.loc[sd,con]>0:candidates.append((exp,con,bdays))
        if not candidates:i+=1;continue
        _,con,tt=min(candidates)
        daily_basis=(p.loc[sd,con]-d['spot'].loc[sd])/tt
        side=-1 if daily_basis>.1 else (1 if daily_basis<-.1 else 0)
        if side==0 or not(d['v'].loc[sd,con]>=100 and d['oi'].loc[sd,con]>=100):i+=1;continue
        endi=min(i+fixed_hold,len(p)-1)
        while endi>i and (not c.bounded(sd,entry,p.index[endi]) or p.index[endi]>=d['expiry'][con]):endi-=1
        if endi<=i:i+=1;continue
        if exit_threshold:
            for k in range(i,endi):
                daysleft=max(1,business_days(p.index[k],d['expiry'][con],p.index))
                value=(p.loc[p.index[k],con]-d['spot'].loc[p.index[k]])/daysleft
                if (side<0 and value<.05) or (side>0 and value>-.05):endi=min(endi,k+1);break
        n=int(c.GROSS/(1000*p.loc[sd,con]));q={con:side*n}
        if hedge:
            # Paper functional form, expanding strictly previous calendar years; SPY replaces ES (adaptation).
            hist=d['p'].loc[d['p'].index.year<sd.year,con].diff()
            market=d['spy_total_return'].loc[hist.index]*100
            maturity=pd.Series([business_days(dt,d['expiry'][con],p.index) for dt in hist.index],index=hist.index)
            dd=pd.DataFrame({'y':hist,'m':market,'mt':market*maturity}).dropna()
            # Individual current contract may lack a full prior year: pooled historical front-contract changes.
            if len(dd)<30:
                dd=d['hedge_training'].loc[d['hedge_training'].index.year<sd.year].dropna()
            if len(dd)<30:
                i+=1;continue
            if len(dd)>=30:
                b=np.linalg.lstsq(np.c_[np.ones(len(dd)),dd[['m','mt']]],dd.y,rcond=None)[0]
                beta=b[1]+b[2]*tt
                per_vx=-side*1000*beta/(.01*d['p'].loc[sd,'SPY'])
                n=int(c.GROSS/(1000*p.loc[sd,con]+abs(per_vx)*d['p'].loc[sd,'SPY']))
                while n>0 and n*1000*p.loc[sd,con]+abs(round(per_vx*n))*d['p'].loc[sd,'SPY']>c.GROSS:n-=1
                q={con:side*n,'SPY':round(per_vx*n)} if n else {}
        q={k:v for k,v in q.items() if v}
        exit=p.index[endi]
        if q:
            for dt in p.index[i:endi]:targets[dt]=q
            rows.append(dict(signal_date=sd,entry_date=entry,exit_date=exit,signal_timestamp=c.timestamp(sd)+pd.Timedelta(minutes=15),entry_timestamp=c.timestamp(entry),exit_timestamp=c.timestamp(exit),contract=con,contracts=json.dumps(q),quantity=q.get(con,0),signal=side,daily_basis=daily_basis,TTS_business=tt,segment=seg,bounded=c.bounded(sd,entry,exit)))
        i=endi+1
    return targets,pd.DataFrame(rows)

def run():
 d=c.load_data();f=d['f'];p=d['p'];rows=[];x=model_features(d)
 # Attribution for each prior-signal front contract, with and without observed spot anchor.
 for i in range(2,len(p)):
    sd=p.index[i-2];entry=p.index[i-1];exit=p.index[i]
    if pd.isna(f.loc[sd,'c1']) or not c.bounded(sd,entry,exit):continue
    con=f.loc[sd,'c1']
    if not(d['v'].loc[sd,con]>=100 and d['oi'].loc[sd,con]>=100):continue
    a=p.loc[entry,con];b=p.loc[exit,con]
    if not np.isfinite(a+b):continue
    tau=(d['expiry'][con]-entry).days;dt=(exit-entry).days
    mid=curve_value(d,entry,tau-dt,False);mid_anchor=curve_value(d,entry,tau-dt,True)
    n=int(c.GROSS/(1000*p.loc[sd,con]))
    if not np.isfinite(mid_anchor):continue
    roll=mid_anchor-a;deform=b-mid_anchor
    assert abs(roll+deform-(b-a))<1e-10
    rows.append(dict(signal_date=sd,entry_date=entry,exit_date=exit,signal_timestamp=c.timestamp(sd)+pd.Timedelta(minutes=15),entry_timestamp=c.timestamp(entry),exit_timestamp=c.timestamp(exit),contract=con,quantity=-n,segment=c.segment(sd),bounded=True,roll=roll,deformation=deform,delta=b-a,roll_pnl=-n*1000*roll,deformation_pnl=-n*1000*deform,gross=-n*1000*(b-a),futures_only_roll=mid-a if np.isfinite(mid) else np.nan,identity_error=abs(roll+deform-(b-a)),target_return=(b/a-1)))
 labels=pd.DataFrame(rows);models=[];predictions=[]
 for name,cols in [('carry_level_mom',['carry','roll_down','level','mom']),('plus_curvature',['carry','roll_down','level','mom','curv','slope_change'])]:
    pred,model=ridge_forecast(x,labels,cols,'deformation');labels['pred_'+name]=pred;models.append(dict(model=name,**model))
    for seg in c.SEGMENTS:
      q=labels[(labels.segment==seg)].dropna(subset=['pred_'+name,'deformation'])
      predictions.append(dict(model=name,segment=seg,n=len(q),mse=float(np.mean((q['pred_'+name]-q.deformation)**2)),ic=q['pred_'+name].corr(q.deformation,method='spearman')))
 stats=[];all_daily={};all_fills={};all_episodes={};targets_by_name={};decisions={}
 targets_by_name['short_front'],decisions['short_front']=portfolio(d,pd.Series(-1.,index=f.index))
 targets_by_name['carry_sign'],decisions['carry_sign']=portfolio(d,-np.sign(f.s15))
 # Carry risk gate predicts adverse deformation for a short. Threshold=0, frozen simple rule.
 risk_signal=pd.Series(np.nan,index=f.index)
 for r in labels.itertuples():risk_signal.loc[r.signal_date]=-1 if np.isfinite(r.pred_plus_curvature) and r.pred_plus_curvature<=0 else 0
 targets_by_name['short_risk_gate'],decisions['short_risk_gate']=portfolio(d,risk_signal)
 # Ridge directional trade from V1 model family; predictions trained only on bounded dev labels.
 for name,cols in [('ridge_price',['mom5','mom20','mom60']),('ridge_price_curve',['mom5','mom20','mom60']+c.v1.CURVE)]:
    pred,model=ridge_forecast(f,labels,cols,'target_return');models.append(dict(model=name,**model))
    sig=pd.Series(pred.to_numpy(),index=labels.signal_date).reindex(f.index)
    targets_by_name[name],decisions[name]=portfolio(d,np.sign(sig))
 # Simon-Campasano: actual daily next-settle adaptation; side rederived for business-day-selected contract.
 s=pd.Series(1.,index=f.index)
 for name,early in [('SC_fixed5',False),('SC_normalize',True)]:
    t,ep=portfolio(d,s,business_front=True,fixed_hold=5,exit_threshold=early);targets_by_name[name]=t;all_episodes[name]=ep
 # ETF data: preserve real prices, distributions, and a distinct equity fee/multiplier.
 raw=json.loads((c.ROOT/'futures_curve_v2_spy_yahoo.json').read_text(encoding='utf-8'))['chart']['result'][0]
 spy=pd.Series(raw['indicators']['quote'][0]['close'],index=pd.to_datetime(raw['timestamp'],unit='s',utc=True).tz_convert('America/New_York').normalize().tz_localize(None))
 dividends=pd.Series({pd.Timestamp(v['date'],unit='s',tz='UTC').tz_convert('America/New_York').normalize().tz_localize(None):v['amount'] for v in raw.get('events',{}).get('dividends',{}).values()})
 hd={**d,'p':d['p'].copy(),'multipliers':{'SPY':1},'cash_equities':['SPY'],'cash_distributions':{'SPY':dividends}}
 hd['p']['SPY']=spy.reindex(p.index);hd['spy_total_return']=(hd['p'].SPY.diff()+dividends.reindex(p.index).fillna(0))/hd['p'].SPY.shift()
 changes=[]
 for i,date in enumerate(p.index):
    if not i or pd.isna(f.iloc[i-1].c1):changes.append(np.nan);continue
    con=f.iloc[i-1].c1;changes.append(p.loc[date,con]-p.iloc[i-1][con])
 mat=hd['spy_total_return']*100;tt=pd.Series([business_days(date,d['expiry'][f.iloc[i-1].c1],p.index) if i and pd.notna(f.iloc[i-1].c1) else np.nan for i,date in enumerate(p.index)],index=p.index)
 hd['hedge_training']=pd.DataFrame({'y':changes,'m':mat,'mt':mat*tt},index=p.index)
 # In portfolio candidate enumeration, SPY must never enter futures universe.
 ht,hep=portfolio(hd,s,hedge=True,business_front=True,fixed_hold=5)
 targets_by_name['SC_SPY_hedged']=ht;all_episodes['SC_SPY_hedged']=hep
 for name,tg in targets_by_name.items():
    src=hd if name=='SC_SPY_hedged' else d
    for seg,(start,end) in c.SEGMENTS.items():
      daily,fills=c.account(src,tg,start,end,cost=15)
      ep=all_episodes.get(name,pd.DataFrame())
      eps=ep[ep.segment==seg].copy() if len(ep) else pd.DataFrame()
      # Independent episode count for ongoing rules = calendar-month blocks, explicitly not crises.
      if not len(ep):
        eps=pd.DataFrame({'net':daily.groupby(daily.index.to_period('M')).net.sum().to_numpy()})
      else:
        nets=[]
        for r in eps.itertuples():
          nets.append(daily.loc[r.entry_date:r.exit_date,'net'].sum())
        eps['net']=nets
        assert abs(eps.net.sum()-daily.net.sum())<1e-6,(name,seg,eps.net.sum(),daily.net.sum())
      m=c.metrics(daily,eps);m.update(strategy=name,segment=seg,episode_unit='month_block' if not len(ep) else 'nonoverlap_trade',mechanical_screen=c.verdict(m,seg=='new'))
      stats.append(m);all_daily[name+'_'+seg]=daily;all_fills[name+'_'+seg]=fills
 # Risk comparable benchmark: targetgross fit on dev vol, cap <=original short risk (no leverage increase).
 st=pd.DataFrame(stats)
 for seg in c.SEGMENTS:
    attr=labels.loc[labels.segment==seg,'gross'].sum()
    executed=all_daily['short_front_'+seg].gross.sum()
    assert abs(attr-executed)<1e-6,('attribution coverage mismatch',seg,attr,executed)
 short_dev=all_daily['short_front_dev'].net.std()
 risk=[]
 for name in targets_by_name:
    devvol=all_daily[name+'_dev'].net.std();scale=min(1.,devvol/short_dev) if short_dev>0 else 0
    for seg in c.SEGMENTS:
      actual=all_daily[name+'_'+seg];bench=all_daily['short_front_'+seg]
      matched={dt:{con:int(n*scale) for con,n in q.items() if int(n*scale)} for dt,q in targets_by_name['short_front'].items()}
      md,mfills=c.account(d,matched,*c.SEGMENTS[seg],cost=15)
      risk.append(dict(strategy=name,segment=seg,dev_risk_match_short_scale=scale,strategy_net=actual.net.sum(),risk_matched_short_net=md.net.sum(),incremental_net=actual.net.sum()-md.net.sum(),strategy_realized_vol=actual.net.std(),benchmark_realized_vol=md.net.std(),method='dev volatility scaling capped at1, integer-truncated short quantities, actual ledger including costs'))
 # Plots attribution and prediction/trading results.
 plots=[]
 fig,ax=plt.subplots(figsize=(12,5))
 for col in ['roll_pnl','deformation_pnl','gross']:ax.plot(labels.exit_date,labels[col].cumsum(),label=col)
 ax.set(title='Short-front attribution with observed VIX anchor at tau=0',ylabel='Cumulative USD; before fees');ax.legend();ax.grid(alpha=.2)
 file='2026-12-08 futures_curve_v2_e3_decomposition.png';fig.tight_layout();fig.savefig(c.VAULT/file,dpi=150);plt.close(fig);plots.append(file)
 fig,ax=plt.subplots(figsize=(12,5))
 for name in targets_by_name:
    dx=pd.concat([all_daily[name+'_'+seg] for seg in c.SEGMENTS]);ax.plot(dx.index,dx.net.cumsum(),label=name)
 ax.set(title='E3/E4 historical adaptations, $1m capital / $100k target gross',ylabel='Cumulative net USD');ax.legend(fontsize=8,ncol=3);ax.grid(alpha=.2)
 file='2026-12-08 futures_curve_v2_e4_pnl.png';fig.tight_layout();fig.savefig(c.VAULT/file,dpi=150);plt.close(fig);plots.append(file)
 summary=[]
 for seg,z in labels.groupby('segment'):
    summary.append(dict(segment=seg,n=len(z),gross=z.gross.sum(),roll_pnl=z.roll_pnl.sum(),deformation_pnl=z.deformation_pnl.sum(),roll_share_gross=z.roll_pnl.sum()/z.gross.sum() if z.gross.sum() else np.nan,futures_only_coverage=z.futures_only_roll.notna().mean(),max_identity_error=z.identity_error.max()))
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_e34_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n,df in {'decomposition_labels.csv':labels,'decomposition_summary.csv':pd.DataFrame(summary),'deformation_predictions.csv':pd.DataFrame(predictions),'strategies.csv':st,'risk_comparison.csv':pd.DataFrame(risk)}.items():z.writestr(n,df.to_csv(index=False))
    for name,df in all_daily.items():z.writestr(name+'_daily.csv',df.to_csv())
    for name,df in all_fills.items():z.writestr(name+'_fills.csv',df.to_csv(index=False))
    for name,df in decisions.items():z.writestr(name+'_decisions.csv',df.to_csv(index=False))
    for name,df in all_episodes.items():z.writestr(name+'_labels.csv',df.to_csv(index=False))
    z.writestr('models.json',json.dumps(models,indent=2));z.writestr('plots.json',json.dumps(plots));z.writestr('provenance.json',json.dumps(dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),notes='E3 tau0 is observed spot anchor, not a quoted future; SC daily adaptation, SPY hedge replaces ES; ETF cost .005/share +1bp/side, shortborrow30bp/year, dividends included in daily P&L. Risk match uses dev-volatility-scaled, integer-truncated short quantities with a separate real-contract ledger.')))
 print(pd.DataFrame(summary).to_string(index=False));print(st[['strategy','segment','net_usd','sharpe','breakeven_usd_side','mechanical_screen']].to_string(index=False))
 return st
if __name__=='__main__':run()
