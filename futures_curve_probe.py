"""Futures Curve Alpha Probe. Frozen daily VX pilot; see --help and selfcheck()."""
from pathlib import Path
import argparse, io, json, zipfile, hashlib, urllib.request, time, sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parent
VAULT = ROOT.parent / 'Fast_test_vault' / 'Агент_1' / 'Исследования'
RAW = ROOT / 'futures_curve_raw.zip'
OUT = ROOT / 'futures_curve_results.zip'
SPLIT = pd.Timestamp('2023-01-01')
END = pd.Timestamp('2025-12-31')
CAPITAL = 1000000.
TARGET_GROSS = 100000.
MULT = 1000.
COSTS = [0, 5, 15, 30, 60]  # USD per contract, per side, all-in scenarios.
CURVE = ['s12','s15','curv','ds1','ds5','ds20','dc5','rel5','bm60']

def fetch():
    urls = json.loads((ROOT/'docs/futures_curve_urls.json').read_text(encoding='utf-8'))
    if isinstance(urls, dict): urls = urls['urls']
    manifest = []
    with zipfile.ZipFile(RAW, 'a', zipfile.ZIP_DEFLATED) as z:
        names = set(z.namelist())
        for i,url in enumerate(urls):
            name=url.rsplit('/',1)[-1]
            if name in names: continue
            for attempt in range(3):
                try:
                    body=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=45).read()
                    assert body.startswith(b'Trade Date,'), (url,body[:80])
                    break
                except Exception:
                    if attempt==2: raise
                    time.sleep(2)
            z.writestr(name,body)
            manifest.append(dict(url=url,sha256=hashlib.sha256(body).hexdigest(),bytes=len(body),received_utc=datetime.now(timezone.utc).isoformat()))
            print('fetch',i+1,len(urls),name,flush=True)
            time.sleep(.15)
        z.writestr('receipt_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json',json.dumps(manifest,indent=2))

def load():
    frames=[]
    with zipfile.ZipFile(RAW) as z:
        for name in z.namelist():
            if not name.endswith('.csv'): continue
            f=pd.read_csv(io.BytesIO(z.read(name)))
            f.columns=f.columns.str.strip()
            f['date']=pd.to_datetime(f['Trade Date'])
            f['expiry']=pd.Timestamp(name[3:-4])
            f['contract']=name[:-4]
            for col in ['Open','Close','Settle','Total Volume','Open Interest']:
                f[col]=pd.to_numeric(f[col],errors='coerce')
            frames.append(f)
    a=pd.concat(frames,ignore_index=True).sort_values(['date','expiry'])
    assert not a.duplicated(['date','contract']).any()
    assert (a.date<=a.expiry).all()
    return a

def features(a):
    prices=a.pivot(index='date',columns='contract',values='Settle').sort_index()
    opens=a.pivot(index='date',columns='contract',values='Open').reindex(prices.index)
    volume=a.pivot(index='date',columns='contract',values='Total Volume').reindex(prices.index)
    oi=a.pivot(index='date',columns='contract',values='Open Interest').reindex(prices.index)
    expiries=pd.Series({c:pd.Timestamp(c[3:]) for c in prices.columns})
    rows=[]
    for date, p in prices.iterrows():
        eligible=expiries[(expiries>=date+pd.Timedelta(days=10)) & p.gt(0)].sort_values().index[:5]
        if len(eligible)<5: continue
        row={'date':date}
        for k,c in enumerate(eligible,1):
            row[f'c{k}']=c;row[f'f{k}']=p[c];row[f't{k}']=(expiries[c]-date).days/365.25
        rows.append(row)
    f=pd.DataFrame(rows).set_index('date')
    for j in [2,5]: f[f's1{j}']=np.log(f[f'f{j}']/f.f1)/(f[f't{j}']-f.t1)
    f['curv']=2*(np.log(f.f3/f.f2)/(f.t3-f.t2)-f.s12)/(f.t3-f.t1)
    # Returns always compare the SAME contract across dates, then roll the position.
    for k in range(1,6):
        ret=[]
        for date in f.index:
            pos=prices.index.get_loc(date)
            if pos==0:ret.append(np.nan);continue
            c=f.iloc[f.index.get_loc(date)-1][f'c{k}'] if f.index.get_loc(date)>0 else None
            ret.append(prices.loc[date,c]/prices.iloc[pos-1][c]-1 if c else np.nan)
        f[f'r{k}']=ret
    for n in [1,5,20]:f[f'ds{n}']=f.s15.diff(n)
    f['dc5']=f.curv.diff(5)
    for n in [5,20,60]: f[f'mom{n}']=np.expm1(np.log1p(f.r1).rolling(n).sum())
    f['bm60']=np.expm1(np.log1p(f.r1).rolling(60).sum())-np.expm1(np.log1p(f.r5).rolling(60).sum())
    f['rel5']=(f.r1-f.r5).rolling(5).sum()
    or1=[]
    for i,date in enumerate(f.index):
        if i<2: or1.append(np.nan);continue
        c=f.iloc[i-2].c1
        prev=f.index[i-1]
        or1.append(prices.loc[date,c]/prices.loc[prev,c]-1 if prices.loc[prev,c]>0 else np.nan)
    f['or1']=or1
    f['spread']=np.log(f.f1/f.f5)
    f['fly']=(f.f1-2*f.f2+f.f3)/f.f2
    for col in ['spread','curv']:
        past=f[col].shift(1).rolling(60)
        f['z_'+col]=(f[col]-past.mean())/past.std()
    return f,prices,opens,volume,oi

def signals(f):
    out={}
    for col in ['mom20','s15','bm60']:
        out['dir_'+col]=('directional',np.sign(f[col]))
    # Equal contribution on development-only scale, no fitted alpha signs.
    dev=f.loc[(f.index>=pd.Timestamp('2019-01-01'))&(f.index<SPLIT),CURVE]
    combo=((f[CURVE]-dev.mean())/dev.std()).mean(axis=1)
    out['dir_combo']=('directional',np.sign(combo))
    out['cal_mr']=('calendar',-np.sign(f.z_spread).where(f.z_spread.abs()>1,0))
    out['cal_mom']=('calendar',np.sign(f.rel5))
    out['fly_mr']=('butterfly',-np.sign(f.z_curv).where(f.z_curv.abs()>1,0))
    out['fly_mom']=('butterfly',np.sign(f.dc5))
    out['short_front']=('directional',pd.Series(-1.,index=f.index))
    return out

def simulate(f, opens,volume,oi,kind,signal,start,end,cost=15,minvol=100,delay=1):
    dates=f.index[(f.index>=start)&(f.index<=end)]
    # Last date is liquidation only: every entry has an observable exit.
    holdings={}; ledger=[]; daily=[]; episodes=[]; episode=None
    for j,date in enumerate(dates):
        i=f.index.get_loc(date); target={}; side=0; reason='flat'
        if j<len(dates)-1 and i>=delay:
            sd=f.index[i-delay]; row=f.loc[sd]; side=signal.loc[sd]
            ranks=[1] if kind=='directional' else ([1,5] if kind=='calendar' else [1,2,3])
            weights=[1] if kind=='directional' else ([1,-1] if kind=='calendar' else [1,-2,1])
            cs=[row[f'c{k}'] for k in ranks]
            liquid=all(volume.loc[sd,c]>=minvol and oi.loc[sd,c]>=100 for c in cs)
            if pd.notna(side) and side!=0 and liquid:
                assert all(pd.Timestamp(c[3:])>date for c in cs)
                ps=[opens.loc[date,c] for c in cs]
                assert all(np.isfinite(p) and p>0 for p in ps), (date,cs,ps)
                units=int(TARGET_GROSS/(MULT*sum(abs(w)*row[f'f{k}'] for k,w in zip(ranks,weights))))
                target={c:int(side)*w*units for c,w in zip(cs,weights) if units}
                reason='signal'
        pnl=0.;turn=0.;contracts=0
        for c in holdings:
            p=opens.loc[date,c]; prev=opens.loc[dates[j-1],c]
            assert p>0 and prev>0,(date,c)
            pnl+=holdings[c]*MULT*(p-prev)
        for c in set(holdings)|set(target):
            dq=target.get(c,0)-holdings.get(c,0)
            if dq:
                p=opens.loc[date,c];assert p>0
                ledger.append(dict(date=date,contract=c,quantity=dq,price=p,cost=abs(dq)*cost,signal_date=f.index[i-delay] if i>=delay else pd.NaT))
                contracts+=abs(dq);turn+=abs(dq)*MULT*p
        fee=contracts*cost
        # Episode = maximal interval with exactly the same nonzero contract vector.
        changed=target!=holdings
        if episode is not None:
            episode['gross']+=pnl
            if changed:
                exit_cost=fee*sum(abs(q) for q in holdings.values())/(sum(abs(q) for q in holdings.values())+sum(abs(q) for q in target.values()))
                episode['net']+=pnl-exit_cost;episode['exit']=date
                episodes.append(episode);episode=None
            else:episode['net']+=pnl
        if changed and target:
            entry_cost=fee-(exit_cost if holdings else 0)
            episode=dict(entry=date,gross=0.,net=-entry_cost,positions=str(target))
        daily.append(dict(date=date,gross=pnl,net=pnl-fee,cost=fee,turnover=turn,contracts=contracts,active=bool(target)))
        holdings=target
    d=pd.DataFrame(daily).set_index('date')
    equity=CAPITAL+d.net.cumsum(); peak=equity.cummax().clip(lower=CAPITAL)
    r=d.net/CAPITAL
    stat=dict(days=len(d),gross_pct=d.gross.sum()/CAPITAL*100,net_pct=d.net.sum()/CAPITAL*100,
              annual_net_pct=r.mean()*252*100,sharpe=r.mean()/r.std()*np.sqrt(252) if r.std()>0 else np.nan,
              max_dd_pct=((equity-peak)/peak).min()*100,trades=len(episodes),
              avg_trade_usd=np.mean([e['net'] for e in episodes]) if episodes else np.nan,
              turnover_x=d.turnover.sum()/CAPITAL,contracts=int(d.contracts.sum()),
              breakeven_usd_side=d.gross.sum()/d.contracts.sum() if d.contracts.sum() else np.nan,
              active_pct=d.active.mean()*100)
    assert abs(sum(e['net'] for e in episodes)-d.net.sum())<1e-6
    return stat,d,pd.DataFrame(ledger),pd.DataFrame(episodes)

def predict(f):
    rows=[]
    for h in [1,5,20]:
        # Next-settlement held-contract returns, sized using previous settlement information.
        y=pd.Series([np.prod(1+f.or1.iloc[i+2:i+2+h].to_numpy())-1 if i+2+h<=len(f) else np.nan for i in range(len(f))],index=f.index)
        for name,cols in [('price',['mom5','mom20','mom60']),('basis',['s15']),('bm',['bm60']),('curve',CURVE),('price_curve',['mom5','mom20','mom60']+CURVE)]:
            data=f[cols].join(y.rename('y')).replace([np.inf,-np.inf],np.nan).dropna()
            # Purge the largest target horizon plus execution gap before split.
            boundary=f.index.searchsorted(SPLIT)-h-2
            train=data.loc[(data.index>=pd.Timestamp('2019-01-01'))&(data.index<f.index[boundary])]
            test=data.loc[(data.index>=SPLIT)&(data.index<=END)]
            mu=train[cols].mean();sd=train[cols].std().replace(0,1)
            x=np.c_[np.ones(len(train)),((train[cols]-mu)/sd).to_numpy()]
            # Fixed ridge: penalty 10 on standardized slopes, unpenalized intercept.
            beta=np.linalg.solve(x.T@x+np.diag([0]+[10]*len(cols)),x.T@train.y)
            for segment,d in [('dev',train),('test',test)]:
                xx=np.c_[np.ones(len(d)),((d[cols]-mu)/sd).to_numpy()]
                p=xx@beta
                # Non-overlapping target windows only; n is not the daily count.
                d=d.iloc[::h];p=p[::h]
                mse=np.mean((d.y-p)**2);base=np.mean((d.y-train.y.mean())**2)
                rows.append(dict(horizon=h,model=name,segment=segment,n=len(d),ic=spearmanr(p,d.y).statistic,
                                 r2=1-mse/base,hit=np.mean(np.sign(p)==np.sign(d.y))))
    return pd.DataFrame(rows)

def leadlag(f):
    rows=[]
    for seg,mask in [('dev',f.index<SPLIT),('test',(f.index>=SPLIT)&(f.index<=END))]:
        r=f[[f'r{k}' for k in range(1,6)]].copy()
        for residual in [False,True]:
            v=r.sub(r.mean(axis=1),axis=0) if residual else r
            for lag in [1,5]:
                for i in range(5):
                    for j in range(5):
                        pair=pd.concat([v.iloc[:,i],v.iloc[:,j].shift(-lag)],axis=1).loc[mask].dropna()
                        if lag==5:pair=pair.iloc[::5]
                        rows.append(dict(segment=seg,residual=residual,lag=lag,source=i+1,target=j+1,n=len(pair),corr=pair.iloc[:,0].corr(pair.iloc[:,1])))
    return pd.DataFrame(rows)

def bootstrap(d):
    rng=np.random.default_rng(20261208);r=d.net.to_numpy()/CAPITAL;n=len(r);means=[]
    for _ in range(2000):
        starts=rng.integers(0,n,size=(n+19)//20)
        sample=r[np.concatenate([(np.arange(20)+s)%n for s in starts])[:n]]
        means.append(sample.mean()*252*100)
    return np.percentile(means,[2.5,97.5]).tolist()

def saveplot(fig,name):
    if not fig.get_constrained_layout(): fig.tight_layout()
    path=VAULT/('2026-12-08 futures_curve_'+name+'.png')
    fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig)
    return path.name

def plots(f,a,dailies,ll):
    paths=[]; plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.22})
    dates=['2019-06-03','2020-03-16','2022-06-13','2023-03-13','2024-08-05','2025-04-08']
    fig,ax=plt.subplots(figsize=(11,6))
    for date in dates:
        row=f.loc[f.index[f.index.get_indexer([pd.Timestamp(date)],method='nearest')[0]]]
        ax.plot([row[f't{k}']*365.25 for k in range(1,6)],[row[f'f{k}'] for k in range(1,6)],'o-',label=str(row.name.date()))
    ax.set(xlabel='Days to expiry',ylabel='VX futures, index points',title='Observed monthly VIX futures curves');ax.legend();paths.append(saveplot(fig,'curves'))
    fig,axes=plt.subplots(1,3,figsize=(15,5),sharey=True)
    for ax,center in zip(axes,['2020-03-16','2024-08-05','2025-04-08']):
        pos=f.index.get_indexer([pd.Timestamp(center)],method='nearest')[0]
        for off in [-10,-5,0,5,10]:
            row=f.iloc[pos+off];ax.plot([row[f't{k}']*365.25 for k in range(1,6)],[row[f'f{k}'] for k in range(1,6)],'o-',label=str(row.name.date()))
        ax.set(xlabel='Days to expiry',title=center);ax.legend(fontsize=8)
    axes[0].set_ylabel('Index points');paths.append(saveplot(fig,'events'))
    from matplotlib import dates as mdates
    sub=f.iloc[::5];xx=np.tile(mdates.date2num(sub.index),(5,1)).T
    yy=np.column_stack([sub[f't{k}']*365.25 for k in range(1,6)])
    zz=np.column_stack([sub[f'f{k}'] for k in range(1,6)])
    fig=plt.figure(figsize=(12,7));ax=fig.add_subplot(111,projection='3d');ax.plot_surface(xx,yy,zz,cmap='viridis',linewidth=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));ax.set(xlabel='Calendar date',ylabel='Days to expiry',zlabel='VX index points',title='Weekly-sampled observed curve surface; lines connect observations')
    paths.append(saveplot(fig,'surface'))
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    shape=np.column_stack([np.log(f[f'f{k}']/f.f1)*100 for k in range(2,6)]).T
    im=axes[0].imshow(shape,aspect='auto',origin='lower',extent=[mdates.date2num(f.index[0]),mdates.date2num(f.index[-1]),1.5,5.5],cmap='RdBu',vmin=-25,vmax=25)
    axes[0].set(yticks=[2,3,4,5],ylabel='Maturity rank',title='Shape: 100 log(Fk/F1); color clipped at ±25%');fig.colorbar(im,ax=axes[0],label='Log price ratio, %')
    change=np.column_stack([(f[f'r{k}']-f.r1)*100 for k in range(2,6)]).T
    im=axes[1].imshow(change,aspect='auto',origin='lower',extent=[mdates.date2num(f.index[0]),mdates.date2num(f.index[-1]),1.5,5.5],cmap='RdBu',vmin=-2,vmax=2)
    axes[1].set(yticks=[2,3,4,5],ylabel='Maturity rank',title='Daily deformation: held-contract return minus front; clipped ±2 pp');axes[1].xaxis_date();fig.colorbar(im,ax=axes[1],label='Percentage points')
    paths.append(saveplot(fig,'heatmap'))
    fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True)
    axes[0].plot(f.index,f.s12,label='F1–F2');axes[0].plot(f.index,f.s15,label='F1–F5');axes[0].set_ylabel('Log slope / year');axes[0].legend()
    axes[1].plot(f.index,f.curv);axes[1].set_ylabel('Curvature / year²')
    for j in [2,3,5]:axes[2].plot(f.index,f.f1-f[f'f{j}'],label=f'F1–F{j}')
    axes[2].set_ylabel('Calendar spread, points');axes[2].legend();paths.append(saveplot(fig,'shape'))
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for ax,res in zip(axes,[False,True]):
        t=ll[(ll.segment=='test')&(ll.residual==res)&(ll.lag==1)].pivot(index='source',columns='target',values='corr')
        im=ax.imshow(t,cmap='RdBu_r',vmin=-.2,vmax=.2)
        for i in range(5):
            for j in range(5):ax.text(j,i,f'{t.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
        ax.set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),xlabel='Target next day',ylabel='Source today',title='Common component removed' if res else 'Raw returns')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Correlation',shrink=.7);paths.append(saveplot(fig,'leadlag'))
    fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True)
    for name,d in dailies.items():
        if name=='short_front' or name.startswith('cal') or name.startswith('fly'):
            axes[0].plot(d.index,d.net.cumsum()/CAPITAL*100,label=name)
    for name,d in dailies.items():
        if name.startswith('dir'):axes[1].plot(d.index,d.net.cumsum()/CAPITAL*100,label=name)
    for ax in axes:ax.set_ylabel('Cumulative net P&L / initial capital, %');ax.legend(ncol=3,fontsize=8)
    axes[0].set_title('Control period; $15 per contract per side; $1,000,000 capital; $100,000 target gross');paths.append(saveplot(fig,'pnl'))
    return paths

def selfcheck():
    # A roll between unequal prices with constant individual prices must earn zero.
    idx=pd.bdate_range('2024-01-01',periods=6)
    f=pd.DataFrame(index=idx)
    cs=['VX_2024-03-20','VX_2024-04-17']
    f['c1']=[cs[0]]*3+[cs[1]]*3
    f['f1']=[20.]*3+[30.]*3
    op=pd.DataFrame({cs[0]:20.,cs[1]:30.},index=idx)
    vol=op*1000;sig=pd.Series(1.,index=idx)
    s,d,l,e=simulate(f,op,vol,vol,'directional',sig,idx[0],idx[-1],cost=5)
    assert s['gross_pct']==0 and s['net_pct']<0
    assert set(l.contract)==set(cs) and abs(l.quantity.sum())==0
    # Signal on t cannot affect trades or P&L before t+1.
    sig2=sig.copy();sig2.iloc[3]=-1
    _,d2,l2,_=simulate(f,op,vol,vol,'directional',sig2,idx[0],idx[-1],cost=5)
    pd.testing.assert_frame_equal(d.iloc[:4],d2.iloc[:4])
    # Uneven maturity: second divided difference vanishes for a log-linear curve.
    t=np.array([.03,.12,.28]);p=np.exp(3+.2*t)
    curv=2*((np.log(p[2]/p[1])/(t[2]-t[1]))-(np.log(p[1]/p[0])/(t[1]-t[0])))/(t[2]-t[0])
    assert abs(curv)<1e-11
    print('selfcheck: roll, signal delay, fees, ledger reconciliation, uneven-tenor curvature OK')

def run():
    selfcheck();a=load();f,p,o,v,oi=features(a)
    f=f.loc[(f.index>='2018-01-01')&(f.index<=END)]
    stats=[];ds={}; ledgers={};episodes={}
    with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('panel.csv',a.to_csv(index=False));z.writestr('features.csv',f.to_csv())
        for name,(kind,sig) in signals(f).items():
            for segment,start,end in [('dev','2019-01-01','2022-12-31'),('test','2023-01-01','2025-12-31')]:
                for cost in COSTS:
                    s,d,l,e=simulate(f,p,v,oi,kind,sig,start,end,cost=cost)
                    stats.append(dict(strategy=name,segment=segment,cost=cost,**s))
                    if cost==15:
                        z.writestr(f'{name}_{segment}_daily.csv',d.to_csv());z.writestr(f'{name}_{segment}_fills.csv',l.to_csv(index=False));z.writestr(f'{name}_{segment}_trades.csv',e.to_csv(index=False))
                        if segment=='test':
                            ds[name]=d
                            bounds=bootstrap(d)
                            stats[-1]['annual_net_ci_low']=bounds[0];stats[-1]['annual_net_ci_high']=bounds[1]
            # Liquidity and extra execution delay sensitivities fixed before test.
            for tag,mv,delay in [('volume1000',1000,1),('delay2',100,2),('open_proxy',100,1)]:
                s,*_=simulate(f,o if tag=='open_proxy' else p,v,oi,kind,sig,'2023-01-01','2025-12-31',cost=15,minvol=mv,delay=delay)
                stats.append(dict(strategy=name,segment=tag,cost=15,**s))
        st=pd.DataFrame(stats);pred=predict(f);ll=leadlag(f)
        z.writestr('strategies.csv',st.to_csv(index=False));z.writestr('predictions.csv',pred.to_csv(index=False));z.writestr('leadlag.csv',ll.to_csv(index=False))
        quality=dict(rows=len(a),contracts=a.contract.nunique(),first=str(a.date.min().date()),last=str(a.date.max().date()),curve_days=len(f),duplicates=int(a.duplicated(['date','contract']).sum()),missing_settle=int(a.Settle.isna().sum()),zero_open=int(a.Open.eq(0).sum()),zero_volume_pct=float(a['Total Volume'].eq(0).mean()*100),contango_pct=float(f.s15.gt(0).mean()*100),inversions=int((np.sign(f.s15)!=np.sign(f.s15.shift())).sum()),return_correlation=f[[f'r{k}' for k in range(1,6)]].corr().to_dict(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=sys.version,versions=dict(pandas=pd.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__))
        z.writestr('quality.json',json.dumps(quality,indent=2))
    paths=plots(f,a,ds,ll)
    (ROOT/'futures_curve_summary.json').write_text(json.dumps(dict(quality=quality,plots=paths,strategies=st.to_dict('records'),predictions=pred.to_dict('records')),indent=2),encoding='utf-8')
    print(st[(st.segment=='test')&(st.cost==15)].to_string(index=False));print(pred[pred.segment=='test'].to_string(index=False));print(json.dumps(quality,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['fetch','run','selfcheck']);args=ap.parse_args()
    {'fetch':fetch,'run':run,'selfcheck':selfcheck}[args.command]()
