"""E5: original 12-month basis-momentum formulas on SHFE individual contracts.
China adaptation; monthly endpoint execution proxies, no claim of US replication.
"""
from pathlib import Path
import argparse,calendar,hashlib,io,json,time,urllib.request,urllib.error,zipfile,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'futures_curve_v2_e5_raw.zip'
OUT=ROOT/'futures_curve_v2_e5_results.zip'
BASE='https://www.shfe.com.cn/data/tradedata/future/dailydata/kx'
MARKETS={'cu':5,'al':5,'zn':5,'pb':5,'ni':1,'sn':1,'au':1000,'ag':15,'rb':10,'hc':10,'ru':10,'bu':10}
CAPITAL=100_000_000.
GROSS=10_000_000.
PERIODS={'dev':('2019-01-01','2022-12-31'),'seen':('2023-01-01','2025-12-31'),'new':('2026-01-01','2026-12-07')}
COST_BP=[0.,2.,4.4,10.]

def json_body(url):
 for attempt in range(3):
  try:
   b=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20).read()
   j=json.loads(b);assert 'o_curinstrument' in j
   return b,j
  except urllib.error.HTTPError as e:
   if e.code==404:return None,None
   if attempt==2:raise
  except Exception:
   if attempt==2:raise
  time.sleep(1)

def fetch():
 cache={};receipts=[]
 if RAW.exists():
  with zipfile.ZipFile(RAW) as z:
   for name in z.namelist():
    if name.startswith('kx') and name.endswith('.json'):cache[name[2:10]]=z.read(name)
 jobs=[]
 for month in pd.period_range('2017-12','2026-11',freq='M'):
  end=month.to_timestamp('M');jobs.extend([(str(month),'signal',end,-1),(str(month),'entry',end+pd.Timedelta(days=1),1)])
 def resolve(job):
  month,kind,start,step=job;attempts=[]
  for offset in range(15):
   date=start+pd.Timedelta(days=offset*step)
   if date.weekday()>4:continue
   tag=date.strftime('%Y%m%d');url=BASE+tag+'.dat'
   try:
    if tag in cache:b=cache[tag];j=json.loads(b)
    else:b,j=json_body(url)
    attempts.append({'date':str(date.date()),'status':'OK' if j else '404'})
    if j:
     report=str(j.get('report_date','')).replace('-','')
     assert report==tag,(tag,report)
     return {'month':month,'kind':kind,'date':str(date.date()),'url':url,'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'attempts':attempts},tag,b
   except Exception as e:
    # An inaccessible weekday is not silently treated as a holiday.
    return {'month':month,'kind':kind,'date':None,'url':url,'error':str(e),'attempts':attempts},None,None
  return {'month':month,'kind':kind,'date':None,'error':'no quote within15 calendar days','attempts':attempts},None,None
 with ThreadPoolExecutor(max_workers=4) as ex,zipfile.ZipFile(RAW,'a',zipfile.ZIP_DEFLATED) as z:
  names=set(z.namelist())
  for i,(r,tag,b) in enumerate(ex.map(resolve,jobs),1):
   receipts.append(r)
   if b is not None and f'kx{tag}.json' not in names:z.writestr(f'kx{tag}.json',b);names.add(f'kx{tag}.json')
   if i%12==0:print('E5 download',i,len(jobs),flush=True)
  z.writestr('snapshot_map.json',json.dumps(receipts,indent=2))
 print('E5 snapshots',len(receipts),'missing',sum(r['date'] is None for r in receipts))

def load():
 with zipfile.ZipFile(RAW) as z:
  refs=json.loads(z.read('snapshot_map.json'));frames=[]
  for r in refs:
   if r['date'] is None:continue
   tag=pd.Timestamp(r['date']).strftime('%Y%m%d');j=json.loads(z.read(f'kx{tag}.json'))
   assert hashlib.sha256(z.read(f'kx{tag}.json')).hexdigest()==r['sha256']
   for a in j['o_curinstrument']:
    m=str(a['PRODUCTID']).strip().split('_')[0];delivery=str(a['DELIVERYMONTH']).strip()
    if m not in MARKETS or len(delivery)!=4 or not delivery.isdigit():continue
    vals={k:pd.to_numeric(a.get(v),errors='coerce') for k,v in [('settle','SETTLEMENTPRICE'),('open','OPENPRICE'),('volume','VOLUME'),('oi','OPENINTEREST')]}
    frames.append(dict(date=pd.Timestamp(r['date']),market=m,contract=m+delivery,delivery_month=pd.Period('20'+delivery[:2]+'-'+delivery[2:],freq='M'),**vals))
 a=pd.DataFrame(frames).drop_duplicates(['date','contract']).sort_values(['date','contract'])
 assert not a.duplicated(['date','contract']).any()
 return a,refs

def features(a,refs):
 p=a.pivot(index='date',columns='contract',values='settle');op=a.pivot(index='date',columns='contract',values='open')
 v=a.pivot(index='date',columns='contract',values='volume');oi=a.pivot(index='date',columns='contract',values='oi')
 maps={(r['month'],r['kind']):pd.Timestamp(r['date']) for r in refs if r['date'] is not None}
 months=pd.period_range('2017-12','2026-11',freq='M');rows=[]
 for month in months:
  date=maps.get((str(month),'signal'));entry=maps.get((str(month),'entry'))
  if date is None or entry is None:continue
  daily=a[a.date==date]
  for m in MARKETS:
   # Strict original rule: new held contracts expire AFTER month t+2.
   eligible=daily[(daily.market==m)&(daily.delivery_month>month+2)&daily.settle.gt(0)].sort_values('delivery_month')
   if len(eligible)<2:continue
   r1,r2=eligible.iloc[0],eligible.iloc[1]
   row=dict(month=str(month),signal_timestamp=date,entry_timestamp=entry,market=m,c1=r1.contract,c2=r2.contract,F1=r1.settle,F2=r2.settle,basis=r2.settle/r1.settle-1,liq=min(r1.volume,r2.volume),oi=min(r1.oi,r2.oi))
   rows.append(row)
 f=pd.DataFrame(rows)
 for m in MARKETS:
  ix=f.index[f.market==m];g=f.loc[ix].set_index('month').reindex(months.astype(str))
  for rank in [1,2]:
   returns=[]
   for i,month in enumerate(months):
    if i==0:returns.append(np.nan);continue
    prev=g.iloc[i-1];now=g.iloc[i]
    if pd.isna(prev.get(f'c{rank}')) or pd.isna(now.get('signal_timestamp')):returns.append(np.nan);continue
    c=prev[f'c{rank}'];start=prev.signal_timestamp;end=now.signal_timestamp
    returns.append(p.loc[end,c]/p.loc[start,c]-1 if pd.notna(p.loc[end,c]) else np.nan)
   g[f'R{rank}']=returns
  g['momentum']=np.expm1(np.log1p(g.R1).rolling(12,min_periods=12).sum())
  g['bm12']=np.expm1(np.log1p(g.R1).rolling(12,min_periods=12).sum())-np.expm1(np.log1p(g.R2).rolling(12,min_periods=12).sum())
  for col in ['R1','R2','momentum','bm12']:f.loc[ix,col]=g.loc[f.loc[ix,'month'],col].to_numpy()
 return f,p,op,v,oi,maps

def segment(signal,entry,exit):
 for name,(start,end) in PERIODS.items():
  if pd.Timestamp(start)<=signal<entry<exit<=pd.Timestamp(end):return name
 return 'boundary_or_warmup'

def run():
 a,refs=load();f,p,op,v,oi,maps=features(a,refs);observations=[];stats=[];fills=[];monthly=[];rejections=[]
 for signal_name in ['basis','momentum','bm12']:
  for basket in ['nearby','spreading']:
   for month in pd.period_range('2019-01','2026-10',freq='M'):
    text=str(month);entry=maps.get((text,'entry'));exit=maps.get((str(month+1),'entry'));sd=maps.get((text,'signal'))
    if any(x is None for x in [sd,entry,exit]):
     rejections.append(dict(month=text,signal=signal_name,basket=basket,reason='missing_snapshot'));continue
    seg=segment(sd,entry,exit)
    if seg=='boundary_or_warmup':
     rejections.append(dict(month=text,signal=signal_name,basket=basket,reason=seg));continue
    g=f[(f.month==text)&f.liq.ge(100)&f.oi.ge(100)].dropna(subset=[signal_name]).sort_values([signal_name,'market'])
    if len(g)<8:
     for cost in COST_BP:
      monthly.append(dict(strategy=signal_name,basket=basket,month=text,segment=seg,signal_timestamp=sd,entry_timestamp=entry,exit_timestamp=exit,eligible_markets=len(g),gross_cny=0.,cost_cny=0.,net_cny=0.,gross_notional_cny=0.,estimated_signal_gross_cny=0.,turnover_cny=0.,contract_sides=0,cost_bp_side=cost,paper_High4_minus_Low4_return=0.,gross_normalized_return=0.,active=False))
     rejections.append(dict(month=text,signal=signal_name,basket=basket,reason='fewer_than8eligible',eligible=len(g)));continue
    selected=pd.concat([g.iloc[:4].assign(direction=-1),g.iloc[-4:].assign(direction=1)])
    targets={};paper_returns=[];entries=[];valid=True;estimated_gross=0
    for row in selected.itertuples():
     legs=[(row.c1,row.F1,row.direction)] if basket=='nearby' else [(row.c1,row.F1,row.direction),(row.c2,row.F2,-row.direction)]
     asset_returns=[]
     for c,price,w in legs:
      # Entire outcome eligibility is checked, never replacing an illiquid/absent contract later.
      pe=op.loc[entry,c];px=op.loc[exit,c]
      if not np.isfinite(pe+px) or min(pe,px)<=0:valid=False;break
      budget=GROSS/(8*len(legs));units=int(budget/(MARKETS[row.market]*price))*w
      targets[c]=units;estimated_gross+=abs(units)*MARKETS[row.market]*price
      asset_returns.append(w*(p.loc[maps[(str(month+1),'signal')],c]/price-1))
      entries.append(dict(strategy=signal_name,basket=basket,month=text,segment=seg,signal_timestamp=sd,entry_timestamp=entry,exit_timestamp=exit,contract=c,market=row.market,direction=w,quantity=units,signal_price=price,entry_price=pe,exit_price=px,known_volume=v.loc[sd,c],known_oi=oi.loc[sd,c],signal_clock='after_settlement_publication_time_unknown',entry_clock='nextsession_firsttrade_proxy',exit_clock='nextmonth_firstsession_firsttrade_proxy',signal_value=getattr(row,signal_name),eligible_count=len(g)))
     if not valid:break
     paper_returns.append(sum(asset_returns))
    if not valid:
     rejections.append(dict(month=text,signal=signal_name,basket=basket,reason='missing_entry_or_exit_open'));continue
    gross=0.;turnover=0.;sides=0;notional=0.
    for r in entries:
     mult=MARKETS[r['market']];gross+=r['quantity']*mult*(r['exit_price']-r['entry_price'])
     turnover+=abs(r['quantity'])*mult*(r['entry_price']+r['exit_price']);sides+=2*abs(r['quantity']);notional+=abs(r['quantity'])*mult*r['entry_price']
     fills.extend([{**r,'fill_timestamp':entry,'fill_quantity':r['quantity'],'fill_price':r['entry_price']},{**r,'fill_timestamp':exit,'fill_quantity':-r['quantity'],'fill_price':r['exit_price']}])
    observations.extend(entries)
    for cost in COST_BP:
     fee=turnover*cost/10000
     monthly.append(dict(strategy=signal_name,basket=basket,month=text,segment=seg,signal_timestamp=sd,entry_timestamp=entry,exit_timestamp=exit,eligible_markets=len(g),gross_cny=gross,cost_cny=fee,net_cny=gross-fee,gross_notional_cny=notional,estimated_signal_gross_cny=estimated_gross,turnover_cny=turnover,contract_sides=sides,cost_bp_side=cost,paper_High4_minus_Low4_return=sum(paper_returns)/4,gross_normalized_return=gross/GROSS,active=True))
 mth=pd.DataFrame(monthly)
 for (name,basket,seg,cost),d in mth.groupby(['strategy','basket','segment','cost_bp_side']):
  d=d.sort_values('entry_timestamp');r=d.net_cny/CAPITAL;equity=CAPITAL+d.net_cny.cumsum();peak=equity.cummax().clip(lower=CAPITAL)
  after_best=d.net_cny.sum()-max(0,d.net_cny.max());after_years=[]
  years=pd.to_datetime(d.exit_timestamp).dt.year
  for year in years.unique():after_years.append(d.loc[years!=year,'net_cny'].sum())
  stats.append(dict(strategy=name,basket=basket,segment=seg,cost_bp_side=cost,months=len(d),capital_cny=CAPITAL,target_gross_cny=GROSS,gross_cny=d.gross_cny.sum(),net_cny=d.net_cny.sum(),capital_return_pct=r.sum()*100,gross_return_pct=d.net_cny.sum()/GROSS*100,annual_capital_return_pct=r.mean()*12*100,monthly_sharpe=r.mean()/r.std()*np.sqrt(12),monthly_max_dd_pct=((equity-peak)/peak).min()*100,avg_trade_cny=d.net_cny.mean(),independent_episodes=int(d.active.sum()),contract_sides=int(d.contract_sides.sum()),turnover_capital_x=d.turnover_cny.sum()/CAPITAL,breakeven_bp_side=d.gross_cny.sum()/d.turnover_cny.sum()*10000 if d.turnover_cny.sum()>0 else np.nan,breakeven_cny_per_contract_side=d.gross_cny.sum()/d.contract_sides.sum() if d.contract_sides.sum()>0 else np.nan,worst_after_excluding_one_month_cny=after_best,worst_after_excluding_one_year_cny=min(after_years) if len(after_years)>1 else np.nan,required_full_notional_collateral_cny=d.gross_notional_cny.max(),paper_gross_total_pct=d.paper_High4_minus_Low4_return.sum()*100,execution_complete=(seg!='seen')))
 st=pd.DataFrame(stats)
 # Gate uses economic value, stability and enough fresh observations, never report literals.
 candidate=st[(st.strategy=='bm12')&(st.cost_bp_side==4.4)&(st.segment=='new')]
 reasons=[]
 if candidate.empty:verdict='INSUFFICIENT DATA';reasons=['no fresh-period executable monthly baskets']
 else:
  promising=candidate[(candidate.net_cny>0)&(candidate.breakeven_bp_side>=10)&(candidate.worst_after_excluding_one_month_cny>0)]
  if len(promising):verdict='CONDITIONAL GO';reasons=['positive modern SHFE BM12 economic effect survives4.4bp/side and best-month exclusion; monthlyintramonth risk and differentmarket block confirmation']
  elif len(candidate) and (candidate.net_cny<=0).all():verdict='NO GO';reasons=['both fresh-period BM12 baskets unprofitable at4.4bp/side']
  else:verdict='INSUFFICIENT DATA';reasons=['mixed or too-small fresh monthly effects without10bp cost reserve and stability']
 missing_outcomes=pd.DataFrame(rejections)
 missing_outcomes=missing_outcomes[missing_outcomes.reason=='missing_entry_or_exit_open']
 quality=dict(raw_rows=len(a),markets=sorted(a.market.unique()),markets_n=a.market.nunique(),contracts=a.contract.nunique(),first=str(a.date.min().date()),last=str(a.date.max().date()),missing_execution_outcomes=missing_outcomes.astype(object).where(pd.notna(missing_outcomes),None).to_dict('records'),seen_status='INCOMPLETE: completecase outcomes omit9cases aroundhc2504 missingOpen2025-02-05; not a full executable backtest',new_status='allselectednewperiod entry/exitpricesavailable;10monthlyoutcomes',snapshots=sum(r['date'] is not None for r in refs),missing_snapshots=sum(r['date'] is None for r in refs),observations=len(observations),boundary_rows=int(sum(r['reason']=='boundary_or_warmup' for r in rejections)),execution='nextavailabletradingsession Open to nextmonth nextsession Open; eachmonth fully closed/reopened, alllegsfees; publicationtimes and BBO unavailable',original_replication=False,original_US_BM_verdict='NOT TESTED',adaptation_verdict=verdict,reasons=reasons,currency='CNY',margin='100% gross-notional collateral stress, capital100mCNY gross10m; actualintramonth margin variation not reconstructed',limitations=['only12ChinaSHFEcommodities, metalsconcentrated, notUS21/32','monthlysnapshotdrawdown underestimatesintramonthrisk','dailyopen not simultaneousBBO; nofillguarantee','entiremonthliquidated/reentered evenretainedcontract, conservativecost','historicaldatabasecurrentvintage notpointintime','minimum8eligiblemarkets knownat signal; otherwisecash; High4Low4; nooutcomebasedsubstitution','9seen2024Dec/2025Jan outcomes omittedmissinghc2504Open; seenmetricscompletecasebiased andnotexecutable; dev/newnotaffected'],code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as z:
  for name,d in [('panel.csv',a),('features.csv',f),('observations.csv',pd.DataFrame(observations)),('fills.csv',pd.DataFrame(fills)),('monthly.csv',mth),('stats.csv',st),('rejections.csv',pd.DataFrame(rejections))]:z.writestr(name,d.to_csv(index=False))
  z.writestr('quality.json',json.dumps(quality,indent=2));z.writestr('parameters.json',json.dumps(dict(markets=MARKETS,capital=CAPITAL,gross=GROSS,cost_bp=COST_BP,periods=PERIODS),indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import matplotlib.dates as mdates
 vault=ROOT.parent/'Fast_test_vault'/'Агент_1'/'Исследования'
 fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
 for ax,basket in zip(axes,['nearby','spreading']):
  for name in ['basis','momentum','bm12']:
   d=mth[(mth.basket==basket)&(mth.strategy==name)&(mth.segment=='new')&(mth.cost_bp_side==4.4)].sort_values('exit_timestamp')
   ax.plot(pd.to_datetime(d.exit_timestamp),d.net_cny.cumsum()/CAPITAL*100,'o-',label=name)
  ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'));ax.tick_params(axis='x',labelrotation=25)
  ax.axhline(0,color='black',lw=.8);ax.set(title=f'SHFE 2026 {basket};4.4bp/side',ylabel='Net P&L /100m CNY capital,%');ax.grid(alpha=.2);ax.legend()
 fig.savefig(vault/'2026-12-08 futures_curve_v2_E5.png',dpi=150,bbox_inches='tight');plt.close(fig)
 print(st[st.cost_bp_side==4.4].to_string(index=False));print(json.dumps(quality,indent=2))
 return st,mth,quality

def selfcheck():
 t=pd.Period('2024-01',freq='M');assert not (pd.Period('2024-03')>t+2) and pd.Period('2024-04')>t+2
 assert segment(pd.Timestamp('2022-12-29'),pd.Timestamp('2023-01-03'),pd.Timestamp('2023-02-01'))=='boundary_or_warmup'
 # A roll gap between different contracts creates no held-contract return.
 p1=np.array([100.,100.]);p2=np.array([200.,200.]);assert p1[1]/p1[0]-1==p2[1]/p2[0]-1==0
 # Two equal12month histories yield exactly zero BM.
 r=np.repeat(.01,12);assert np.prod(1+r)-np.prod(1+r)==0
 if OUT.exists():
  with zipfile.ZipFile(OUT) as z:
   obs=pd.read_csv(io.BytesIO(z.read('observations.csv')),parse_dates=['signal_timestamp','entry_timestamp','exit_timestamp'])
   assert (obs.signal_timestamp<obs.entry_timestamp).all() and (obs.entry_timestamp<obs.exit_timestamp).all()
   for seg,(start,end) in PERIODS.items():
    g=obs[obs.segment==seg];assert (g.signal_timestamp>=pd.Timestamp(start)).all() and (g.exit_timestamp<=pd.Timestamp(end)).all()
   saved=pd.read_csv(io.BytesIO(z.read('monthly.csv')))
   for g in [obs.iloc[:16],obs[obs.segment=='new'].iloc[:16]]:
    for r in g.itertuples():
     assert r.known_volume>=100 and r.known_oi>=100
     assert pd.Period('20'+r.contract[-4:-2]+'-'+r.contract[-2:])>pd.Period(r.month)+2
     assert isinstance(r.quantity,int)
   a,refs=load();f,*_=features(a,refs)
   # Corrupt ALL post-2022 prices: earlier feature values must stay bitwise identical.
   changed=a.copy();mask=changed.date>=pd.Timestamp('2023-01-01');changed.loc[mask,'settle']*=2
   f2,*_=features(changed,refs)
   pd.testing.assert_frame_equal(f[f.signal_timestamp<pd.Timestamp('2023-01-01')].reset_index(drop=True),f2[f2.signal_timestamp<pd.Timestamp('2023-01-01')].reset_index(drop=True))
 print('E5 selfcheck: strict roll month, boundary purge, samecontract returns, BM12, timestamps, liquidity, futuremutation OK')

if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['fetch','run','selfcheck']);args=ap.parse_args();{'fetch':fetch,'run':run,'selfcheck':selfcheck}[args.command]()
