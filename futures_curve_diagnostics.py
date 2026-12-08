"""Additional fixed-contract hypothesis checks and independent P&L verification."""
import io,json,zipfile,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import futures_curve_probe as probe

def main():
    a=probe.load();f,p,o,v,oi=probe.features(a);f=f.loc['2018-01-01':'2025-12-31']
    rows=[]
    for h in [1,5,20]:
        for kind in ['calendar','butterfly']:
            for seg,start,end in [('dev','2019-01-01','2022-12-31'),('test','2023-01-01','2025-12-31')]:
                sample=f.loc[start:end].iloc[::h]
                records=[]
                for date,row in sample.iterrows():
                    i=f.index.get_loc(date)
                    if i+h+1>=len(f):continue
                    entry=f.index[i+1];exit=f.index[i+h+1]
                    ranks=[1,5] if kind=='calendar' else [1,2,3]
                    cs=[row[f'c{k}'] for k in ranks]
                    if min(pd.Timestamp(c[3:]) for c in cs)<=exit:continue
                    if not all(v.loc[date,c]>=100 and oi.loc[date,c]>=100 for c in cs):continue
                    if kind=='calendar':weights=np.array([1.,-1.]);z=row.z_spread;mom=row.rel5
                    else:
                        weights=np.array([(row.t3-row.t2)/(row.t3-row.t1),-1.,(row.t2-row.t1)/(row.t3-row.t1)])
                        z=row.z_curv;mom=row.dc5
                    pe=p.loc[entry,cs].to_numpy();px=p.loc[exit,cs].to_numpy()
                    if not np.all(np.isfinite(pe+px)) or min(pe)<=0:continue
                    ret=weights@(px-pe)/(np.abs(weights)@pe)
                    records.append(dict(ret=ret,z=z,mom=mom))
                d=pd.DataFrame(records).dropna()
                extreme=d.loc[d.z.abs()>1]
                for rule,sub,sgn in [('mr',extreme,-np.sign(extreme.z)),('momentum',d,np.sign(d.mom))]:
                    vals=sub.ret*sgn
                    rows.append(dict(kind=kind,segment=seg,horizon=h,rule=rule,n=len(sub),gross_mean_bp=vals.mean()*1e4,positive_pct=vals.gt(0).mean()*100,ic_z=sub.z.corr(sub.ret,method='spearman')))
    hypo=pd.DataFrame(rows)
    with zipfile.ZipFile(probe.OUT) as z:
        names=[n for n in z.namelist() if n.endswith('_test_daily.csv')]
        annual=[];regimes=[];top=[];checks=[]
        for n in names:
            name=n[:-15];d=pd.read_csv(io.BytesIO(z.read(n)),index_col=0,parse_dates=True)
            fills=pd.read_csv(io.BytesIO(z.read(name+'_test_fills.csv')),parse_dates=['date','signal_date'])
            # Independently reconstruct positions and P&L using only dated fills and raw prices.
            q={};last=None;gross=[]
            for date in d.index:
                pnl=0
                if last is not None:
                    for c,units in q.items():
                        if units:pnl+=units*1000*(p.loc[date,c]-p.loc[last,c])
                gross.append(pnl)
                for r in fills.loc[fills.date==date].itertuples():q[r.contract]=q.get(r.contract,0)+r.quantity
                last=date
            assert np.allclose(d.gross,gross,atol=1e-8)
            assert all(units==0 for units in q.values())
            assert (fills.signal_date<fills.date).all()
            assert np.allclose(fills.cost,abs(fills.quantity)*15)
            checks.append(dict(strategy=name,max_pnl_error=float(np.max(np.abs(d.gross-np.array(gross)))),flat_at_end=True))
            for year,x in d.groupby(d.index.year):annual.append(dict(strategy=name,year=year,net_usd=x.net.sum(),gross_usd=x.gross.sum()))
            # P&L from previous day's held position: regime at its signal date, two rows back.
            prior=f.s15.shift(2).reindex(d.index)
            for regime,mask in [('contango',prior>0),('backwardation',prior<0)]:
                regimes.append(dict(strategy=name,regime=regime,days=int(mask.sum()),gross_usd=d.loc[mask,'gross'].sum(),net_usd=d.loc[mask,'net'].sum()))
            for date,r in d.reindex(d.net.abs().nlargest(5).index).iterrows():top.append(dict(strategy=name,date=str(date.date()),gross=r.gross,net=r.net))
        ll=pd.read_csv(io.BytesIO(z.read('leadlag.csv')))
    # Holdout residuals against a market factor with maturity-specific betas learned on development.
    r=f[[f'r{k}' for k in range(1,6)]];market=r.mean(axis=1)
    dev=(f.index>='2019-01-01')&(f.index<probe.SPLIT)
    residual=r.copy()
    for col in r:
        dd=pd.concat([r[col],market.rename('m')],axis=1).loc[dev].dropna()
        beta=np.linalg.lstsq(np.c_[np.ones(len(dd)),dd.m],dd.iloc[:,0],rcond=None)[0]
        residual[col]=r[col]-beta[0]-beta[1]*market
    beta_ll=[]
    for seg,mask in [('dev',dev),('test',f.index>=probe.SPLIT)]:
        for lag in [1,2,5]:
            for i in range(5):
                for j in range(5):
                    d=pd.concat([residual.iloc[:,i],residual.iloc[:,j].shift(-lag)],axis=1).loc[mask].dropna().iloc[::lag]
                    beta_ll.append(dict(segment=seg,lag=lag,source=i+1,target=j+1,n=len(d),corr=d.iloc[:,0].corr(d.iloc[:,1])))
    # Observed event numbers, including front/far differences (not fabricated event labels).
    events=[]
    for date in ['2020-03-16','2024-08-05','2025-04-08']:
        i=f.index.get_indexer([pd.Timestamp(date)],method='nearest')[0];row=f.iloc[i]
        events.append(dict(date=str(row.name.date()),F1=row.f1,F5=row.f5,spread=row.f1-row.f5,front_return_pct=row.r1*100,far_return_pct=row.r5*100,slope=row.s15,curvature=row.curv))
    supplement={'hypotheses.csv':hypo,'annual.csv':pd.DataFrame(annual),'regimes.csv':pd.DataFrame(regimes),'top_days.csv':pd.DataFrame(top),'ledger_checks.csv':pd.DataFrame(checks),'leadlag_beta.csv':pd.DataFrame(beta_ll),'events.csv':pd.DataFrame(events)}
    baseline=[]
    for h in [1,5,20]:
        y=pd.Series([np.prod(1+f.or1.iloc[i+2:i+2+h].to_numpy())-1 if i+h+2<=len(f) else np.nan for i in range(len(f))],index=f.index)
        cols=['mom5','mom20','mom60']
        data=f[cols].join(y.rename('y')).dropna()
        cutoff=f.index[f.index.searchsorted(probe.SPLIT)-h-2]
        mu=data.loc[(data.index>='2019-01-01')&(data.index<cutoff),'y'].mean()
        test=data.loc['2023-01-01':'2025-12-31'].iloc[::h]
        baseline.append(dict(horizon=h,n=len(test),mean_train=mu,constant_hit=(np.sign(test.y)==np.sign(mu)).mean(),always_short_hit=(test.y<0).mean()))
    supplement['prediction_baseline.csv']=pd.DataFrame(baseline)
    # The most correlated off-diagonal pair is selected ONLY on development.
    bll=pd.DataFrame(beta_ll)
    select=bll[(bll.segment=='dev')&(bll.lag==1)&(bll.source!=bll.target)]
    pair=select.loc[select['corr'].abs().idxmax()]
    hi=int(pair.target);lo=int(pair.source);sgn=np.sign(pair['corr'])*np.sign(residual[f'r{lo}'])
    # Generic contract slots let the shared simulator account for the selected pair.
    ff=f.copy();ff['c1']=f[f'c{hi}'];ff['c5']=f[f'c{lo}'];ff['f1']=f[f'f{hi}'];ff['f5']=f[f'f{lo}']
    hs,hd,hfills,htrades=probe.simulate(ff,p,v,oi,'calendar',sgn,'2023-01-01','2025-12-31',cost=15)
    supplement['leadlag_strategy.csv']=pd.DataFrame([dict(source=lo,target=hi,dev_corr=pair['corr'],**hs)])
    supplement['leadlag_strategy_daily.csv']=hd.reset_index()
    supplement['leadlag_strategy_fills.csv']=hfills
    # Beta-adjusted lead-lag image, distinct from cross-sectional-demean check.
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,lag in zip(axes,[1,2]):
        mat=bll[(bll.segment=='test')&(bll.lag==lag)].pivot(index='source',columns='target',values='corr')
        im=ax.imshow(mat,cmap='RdBu_r',vmin=-.3,vmax=.3)
        for i in range(5):
            for j in range(5):ax.text(j,i,f'{mat.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
        ax.set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),xlabel='Target maturity rank',ylabel='Source maturity rank',title=f'Test: beta residuals, lag {lag} day(s)')
    fig.colorbar(im,ax=axes,label='Correlation')
    fig.savefig(probe.VAULT/'2026-12-08 futures_curve_leadlag_beta.png',dpi=150,bbox_inches='tight');plt.close(fig)
    # Separate archive preserves the main frozen analysis unchanged.
    with zipfile.ZipFile(probe.ROOT/'futures_curve_diagnostics.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n,d in supplement.items():z.writestr(n,d.to_csv(index=False))
        z.writestr('provenance.json',json.dumps({'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'main_code_sha256':hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest()}))
    print(hypo.to_string(index=False));print(pd.DataFrame(annual).to_string(index=False));print(pd.DataFrame(events).to_string(index=False))
    print('Independent ledger verification: all strategies OK');print('Leadlag selected on dev:',hs)
    print(pd.DataFrame(beta_ll).query("segment=='test' and lag==1").pivot(index='source',columns='target',values='corr').round(3))
if __name__=='__main__':main()
