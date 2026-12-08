"""V2 shared data and accounting. V1 is read-only. No extrapolation or future-based sizing."""
from pathlib import Path
import io,json,zipfile,urllib.request,hashlib,time
import numpy as np
import pandas as pd
import futures_curve_probe as v1
ROOT=v1.ROOT
VAULT=v1.VAULT
CFG=json.loads((ROOT/'futures_curve_v2_config.json').read_text(encoding='utf-8-sig'))
END=pd.Timestamp(CFG['segments']['new'][1])
CAPITAL=CFG['capital_usd'];GROSS=CFG['target_gross_usd'];MULT=1000
SEGMENTS=CFG['segments']

def segment(date):
    date=pd.Timestamp(date).tz_localize(None).normalize()
    for name,(start,end) in SEGMENTS.items():
        if pd.Timestamp(start)<=date<=pd.Timestamp(end):return name
    return 'warmup'

def timestamp(date,kind='settle'):
    date=pd.Timestamp(date).normalize()
    if kind=='open':date-=pd.Timedelta(days=1)
    return (date.tz_localize('America/Chicago')+pd.Timedelta(hours=17 if kind=='open' else 15)).tz_convert('UTC')

def bounded(signal,entry,exit):
    return segment(signal)==segment(entry)==segment(exit) and segment(signal)!='warmup'

def validate_observations(df):
    for row in df.itertuples():
        sd=pd.Timestamp(row.signal_timestamp);en=pd.Timestamp(row.entry_timestamp);ex=pd.Timestamp(row.exit_timestamp)
        if not sd<en<ex:raise ValueError(('signal/entry/exit time',sd,en,ex))
        if not bounded(sd,en,ex):raise ValueError(('cross-segment outcome',sd,en,ex))
    return len(df)

def get(url):
    for attempt in range(3):
        try:return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=40).read()
        except Exception:
            if attempt==2:raise
            time.sleep(2)

def fetch():
    path=ROOT/'futures_curve_v2_extra.zip'
    with zipfile.ZipFile(path,'a',zipfile.ZIP_DEFLATED) as z:
        names=set(z.namelist());receipt=[]
        url='https://www-api.cboe.com/us/futures/market_statistics/historical_data/product/list/VX/'
        body=get(url)
        if 'catalog.json' not in names:z.writestr('catalog.json',body)
        catalog=json.loads(body)
        # Inspect actual API schema rather than deriving holiday-adjusted expirations.
        def walk(x):
            if isinstance(x,dict):
                if 'expire_date' in x and x.get('duration_type')=='M':yield x
                for y in x.values():yield from walk(y)
            elif isinstance(x,list):
                for y in x:yield from walk(y)
        records=list(walk(catalog))
        print('catalog monthly',len(records),flush=True)
        for r in records:
            exp=pd.Timestamp(r['expire_date'])
            if not pd.Timestamp('2026-07-01')<=exp<=pd.Timestamp('2027-06-30'):continue
            name='VX_'+str(exp.date())+'.csv'
            if name in names:continue
            url='https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/'+name
            b=get(url)
            if not b.startswith(b'Trade Date,'):raise ValueError((url,b[:80]))
            z.writestr(name,b);receipt.append(dict(file=name,url=url,sha256=hashlib.sha256(b).hexdigest()))
            print('extra',name,flush=True);time.sleep(.2)
        for name,url in [('spot_vix.csv','https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv'),('spx.csv','https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500')]:
            if name not in names:
                b=get(url);z.writestr(name,b);receipt.append(dict(file=name,url=url,sha256=hashlib.sha256(b).hexdigest()))
        z.writestr('receipt_'+pd.Timestamp.now().strftime('%Y%m%dT%H%M%S')+'.json',json.dumps(receipt,indent=2))

def aligned_returns(f,p,k):
    out=[]
    for i,date in enumerate(p.index):
        c=f.iloc[i-1].get(f'c{k}') if i else None
        out.append(p.iloc[i][c]/p.iloc[i-1][c]-1 if i and pd.notna(c) else np.nan)
    return pd.Series(out,index=p.index)

def load_data():
    a=v1.load();frames=[a]
    path=ROOT/'futures_curve_v2_extra.zip'
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.startswith('VX_') or not name.endswith('.csv'):continue
            f=pd.read_csv(io.BytesIO(z.read(name)));f.columns=f.columns.str.strip()
            f['date']=pd.to_datetime(f['Trade Date']);f['expiry']=pd.Timestamp(name[3:-4]);f['contract']=name[:-4]
            for col in ['Open','Close','Settle','Total Volume','Open Interest']:f[col]=pd.to_numeric(f[col],errors='coerce')
            frames.append(f)
        spot=pd.read_csv(io.BytesIO(z.read('spot_vix.csv')))
        spot.index=pd.to_datetime(spot.iloc[:,0]);spot=pd.to_numeric(spot['CLOSE'],errors='coerce').sort_index()
        spx=pd.read_csv(io.BytesIO(z.read('spx.csv')))
        spx.index=pd.to_datetime(spx.iloc[:,0]);spx=pd.to_numeric(spx.iloc[:,1],errors='coerce').sort_index()
    a=pd.concat(frames,ignore_index=True);a=a.loc[(a.date>='2017-01-01')&(a.date<=END)].sort_values(['date','expiry'])
    assert not a.duplicated(['date','contract']).any()
    piv=lambda col:a.pivot(index='date',columns='contract',values=col).sort_index()
    p=piv('Settle').where(lambda x:x>0);o=piv('Open').where(lambda x:x>0);v=piv('Total Volume');oi=piv('Open Interest')
    # Reuse V1 features, but repair previous-row semantics on the complete source session grid.
    f,*_=v1.features(a)
    f=f.reindex(p.index)
    for k in range(1,6):
        f[f'r{k}']=aligned_returns(f,p,k)
    for n in [5,20,60]:f[f'mom{n}']=np.expm1(np.log1p(f.r1).rolling(n).sum())
    f['bm60']=np.expm1(np.log1p(f.r1).rolling(60).sum())-np.expm1(np.log1p(f.r5).rolling(60).sum())
    f['rel5']=(f.r1-f.r5).rolling(5).sum()
    for n in [1,5,20]:f[f'ds{n}']=f.s15.diff(n)
    f['dc5']=f.curv.diff(5)
    for col in ['spread','curv']:
        past=f[col].shift(1).rolling(60)
        f['z_'+col]=(f[col]-past.mean())/past.std()
    f['roll']=f[[f'c{k}' for k in range(1,6)]].ne(f[[f'c{k}' for k in range(1,6)]].shift()).any(axis=1)
    expiry=pd.Series({c:pd.Timestamp(c[3:]) for c in p.columns})
    cm=pd.DataFrame(index=p.index,columns=CFG['constant_maturity_days'],dtype=float)
    for date,ps in p.iterrows():
        days=(expiry-date).dt.days
        ok=ps.gt(0)&days.gt(0)
        x=days[ok].to_numpy();y=ps[ok].to_numpy();order=np.argsort(x);x=x[order];y=y[order]
        if len(x)<2:continue
        for tenor in cm:
            if x.min()<=tenor<=x.max():cm.loc[date,tenor]=np.interp(tenor,x,y)
    return dict(raw=a,p=p,o=o,v=v,oi=oi,f=f,cm=cm,spot=spot.reindex(p.index),spx=spx.reindex(p.index),expiry=expiry)

def lot_pair(prices,weights,budget=GROSS):
    prices=np.asarray(prices,float);weights=np.asarray(weights,float)
    if not np.isfinite(prices).all() or min(prices)<=0:return np.zeros(len(prices),int)
    # Integer enumeration is tiny at $100k gross; preserves beta ratio more accurately than one-leg rounding.
    scale=budget/(MULT*np.sum(abs(weights)*prices))
    q=np.rint(weights*scale).astype(int)
    while np.sum(abs(q)*prices)*MULT>budget and np.any(q):
        k=np.argmax(abs(q)*prices);q[k]-=np.sign(q[k])
    return q

def account(data,targets,start,end,cost=15):
    p=data['p'];mult=data.get('multipliers',{});dates=p.index[(p.index>=start)&(p.index<=end)]
    q={};daily=[];fills=[];last=None;equity=CAPITAL
    for date in dates:
        gross=sum(n*mult.get(c,MULT)*(p.loc[date,c]-p.loc[last,c]) for c,n in q.items()) if last is not None else 0.
        if not np.isfinite(gross):raise ValueError(('missing held quote',date,q))
        if 'cash_distributions' in data:
            gross+=sum(n*data['cash_distributions'].get(c,pd.Series(dtype=float)).get(date,0.) for c,n in q.items())
        target=targets.get(date,{}) if date!=dates[-1] else {}
        target={c:int(n) for c,n in target.items() if n}
        sides=0;turn=0;fees=0.;equity_sides=0
        if last is not None:
            fees+=sum(abs(n)*p.loc[last,c]*.003*(date-last).days/365.25 for c,n in q.items() if n<0 and c in data.get('cash_equities',[]))
        otherfees=fees
        for c in set(q)|set(target):
            dq=target.get(c,0)-q.get(c,0)
            if dq:
                px=p.loc[date,c]
                if not np.isfinite(px) or px<=0:raise ValueError(('missing fill',date,c))
                if c in data.get('cash_equities',[]):
                    equity_sides+=abs(dq);unit_cost=.005+px*.0001;otherfees+=abs(dq)*unit_cost
                else:
                    sides+=abs(dq);unit_cost=cost
                fees+=abs(dq)*unit_cost;turn+=abs(dq)*mult.get(c,MULT)*px
                fills.append(dict(date=date,contract=c,quantity=dq,price=px,cost=abs(dq)*unit_cost))
        gross_exposure=sum(abs(n)*mult.get(c,MULT)*p.loc[date,c] for c,n in target.items())
        margin=sum(abs(n)*(.5*p.loc[date,c] if c in data.get('cash_equities',[]) else CFG['margin_stress_usd_contract']) for c,n in target.items())
        equity+=gross-fees
        if margin>equity:raise ValueError('stress margin exceeds marked equity')
        daily.append(dict(date=date,gross=gross,cost=fees,other_cost=otherfees,net=gross-fees,sides=sides,equity_sides=equity_sides,turnover=turn,gross_exposure=gross_exposure,margin_stress=margin))
        q=target;last=date
    return pd.DataFrame(daily).set_index('date'),pd.DataFrame(fills)

def metrics(d,episodes=None):
    if len(d)==0:return dict(days=0,gross_usd=0,net_usd=0,verdict='INSUFFICIENT DATA')
    net=d.net;eq=CAPITAL+net.cumsum();peak=eq.cummax().clip(lower=CAPITAL);sides=d.sides.sum()
    ep=episodes if episodes is not None else pd.DataFrame()
    loeo=[net.sum()-x for x in ep.net] if len(ep) and 'net' in ep else []
    mean_exposure=d.gross_exposure.mean() if 'gross_exposure' in d else np.nan
    return dict(days=len(d),gross_usd=float(d.gross.sum()),net_usd=float(net.sum()),return_capital_pct=float(net.sum()/CAPITAL*100),return_mean_gross_pct=float(net.sum()/mean_exposure*100) if mean_exposure>0 else np.nan,sharpe=float(net.mean()/net.std()*np.sqrt(252)) if net.std()>0 else np.nan,max_dd_pct=float(((eq-peak)/peak).min()*100),turnover_x=float(d.turnover.sum()/CAPITAL),sides=int(sides),breakeven_usd_side=float((d.gross.sum()-d.get('other_cost',pd.Series(0.,index=d.index)).sum())/sides) if sides else np.nan,independent_episodes=len(ep),avg_episode_usd=float(ep.net.mean()) if len(ep) and 'net' in ep else np.nan,loeo_min_net=float(min(loeo)) if loeo else np.nan,max_margin_stress=float(d.margin_stress.max()) if 'margin_stress' in d else np.nan)

def verdict(m,confirm=False):
    if not m.get('days') or m.get('independent_episodes',0)<CFG['verdict']['minimum_new_independent_episodes']:return 'INSUFFICIENT DATA'
    if m['net_usd']<=0 or m.get('breakeven_usd_side',-np.inf)<15:return 'NO GO'
    if confirm and m['breakeven_usd_side']>=30 and m.get('loeo_min_net',-1)>0 and m.get('sharpe',0)>=.5:return 'GO'
    return 'CONDITIONAL GO'

if __name__=='__main__':
    import sys
    if sys.argv[1:] == ['fetch']:fetch()
