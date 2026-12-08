"""V2 audit: bounded outcome labels, panel rolls, and V1 result changes."""
import io,json,zipfile,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import futures_curve_v2 as c

def run():
 d=c.load_data();f=d['f'];p=d['p'];audit=[];labels=[];changes=[]
 with zipfile.ZipFile(c.ROOT/'futures_curve_results.zip') as z:
  oldf=pd.read_csv(io.BytesIO(z.read('features.csv')),index_col=0,parse_dates=True)
  oldll=pd.read_csv(io.BytesIO(z.read('leadlag.csv')))
 rawdates=p.index[(p.index>=oldf.index.min())&(p.index<=oldf.index.max())]
 missing=rawdates.difference(oldf.index)
 prior_mismatch=sum(p.index.get_loc(date)>0 and j>0 and p.index[p.index.get_loc(date)-1]!=oldf.index[j-1] for j,date in enumerate(oldf.index))
 audit.append(dict(issue='panel/source previous date',status='CONFIRMED_LATENT' if prior_mismatch==0 else 'CONFIRMED',count=int(prior_mismatch),impact='V1 actual aligned; compressed-panel implementation fails if a five-contract row is missing',detail=f'missing source sessions inside panel={len(missing)}'))
 for seg,(start,end) in c.SEGMENTS.items():
  if seg=='new':continue
  for h in [1,5,20]:
   sample=oldf.loc[start:end].iloc[::h]
   crossed=0
   for date,row in sample.iterrows():
    i=oldf.index.get_loc(date)
    if i+h+1>=len(oldf):continue
    entry=oldf.index[i+1];exit=oldf.index[i+h+1]
    for kind in ['calendar','butterfly']:
     ranks=[1,5] if kind=='calendar' else [1,2,3];cs=[row[f'c{k}'] for k in ranks]
     if min(pd.Timestamp(x[3:]) for x in cs)<=exit:continue
     if not all(d['v'].loc[date,x]>=100 and d['oi'].loc[date,x]>=100 for x in cs):continue
     weights=np.array([1.,-1.]) if kind=='calendar' else np.array([(row.t3-row.t2)/(row.t3-row.t1),-1.,(row.t2-row.t1)/(row.t3-row.t1)])
     pe=p.loc[entry,cs].to_numpy();px=p.loc[exit,cs].to_numpy()
     if not np.isfinite(pe+px).all() or min(pe)<=0:continue
     valid=c.bounded(date,entry,exit)
     ret=weights@(px-pe)/(abs(weights)@pe)
     z=row.z_spread if kind=='calendar' else row.z_curv;mom=row.rel5 if kind=='calendar' else row.dc5
     labels.append(dict(experiment='V1_fixed',segment=seg,horizon=h,kind=kind,signal_timestamp=c.timestamp(date),entry_timestamp=c.timestamp(entry),exit_timestamp=c.timestamp(exit),signal_date=date,entry_date=entry,exit_date=exit,contracts='|'.join(cs),bounded=valid,ret=ret,z=z,mom=mom))
     crossed+=not valid
   audit.append(dict(issue=f'fixed outcomes {seg} h{h}',status='CONFIRMED' if crossed else 'NOT_OBSERVED',count=crossed,impact='outcomes with exit outside signal segment excluded in V2',detail='same IDs and prices, only boundary changed'))
 lab=pd.DataFrame(labels)
 for (seg,h,kind),x in lab.groupby(['segment','horizon','kind']):
  for rule in ['mr','momentum']:
   xx=x[x.z.abs()>1] if rule=='mr' else x
   if not len(xx):continue
   vals=xx.ret*(-np.sign(xx.z) if rule=='mr' else np.sign(xx.mom))
   good=xx.bounded
   changes.append(dict(experiment='fixed',segment=seg,horizon=h,kind=kind,rule=rule,n_v1=len(xx),n_corrected=int(good.sum()),v1_mean_bp=vals.mean()*1e4,corrected_mean_bp=vals[good].mean()*1e4))
 # Reproduce V1 beta-removal exactly, then bound target date and retain its original sparse grid.
 r=oldf[[f'r{k}' for k in range(1,6)]];m=r.mean(axis=1);res=r.copy();dev=(r.index>='2019-01-01')&(r.index<'2023-01-01')
 for col in r:
  dd=pd.concat([r[col],m.rename('m')],axis=1).loc[dev].dropna();b=np.linalg.lstsq(np.c_[np.ones(len(dd)),dd.m],dd.iloc[:,0],rcond=None)[0];res[col]=r[col]-b[0]-b[1]*m
 llrows=[]
 for lag in [1,2,5]:
  for i in range(5):
   for j in range(5):
    exitdates=pd.Series(r.index,index=r.index).shift(-lag)
    pair=pd.DataFrame({'x':res.iloc[:,i],'y':res.iloc[:,j].shift(-lag),'exit':exitdates}).loc[dev].dropna().iloc[::lag]
    good=pair.exit<pd.Timestamp('2023-01-01')
    llrows.append(dict(lag=lag,source=i+1,target=j+1,n_v1=len(pair),n_corrected=int(good.sum()),v1_corr=pair.x.corr(pair.y),corrected_corr=pair.loc[good,'x'].corr(pair.loc[good,'y'])))
    if i==1 and j==2:
     for sd,row in pair.loc[~good].iterrows():labels.append(dict(experiment='V1_leadlag_boundary',segment='dev',horizon=lag,signal_timestamp=c.timestamp(sd),entry_timestamp=c.timestamp(row.exit),exit_timestamp=c.timestamp(row.exit),contracts='|'.join(oldf.loc[sd,['c2','c3']]),bounded=False))
 ll=pd.DataFrame(llrows)
 audit.append(dict(issue='dev leadlag target crosses 2023',status='CONFIRMED',count=int((ll.n_v1-ll.n_corrected).sum()),impact='dev pair correlations and selected pair must be recalculated',detail='count is pairs across sources/targets/lags, not independent days'))
 audit.extend([dict(issue='H1 ridge target purge',status='NOT_CONFIRMED',count=0,impact='existing h+2 purge prevents training exits crossing split',detail='checked by explicit exit indices'),dict(issue='dynamic-rank derivatives',status='CONFIRMED',count=int(oldf[[f'c{k}' for k in range(1,6)]].ne(oldf[[f'c{k}' for k in range(1,6)]].shift()).any(axis=1).sum()),impact='feature jumps mix deformation and contract replacement; V2 CM features are analytical only',detail='not artificial ledger P&L'),dict(issue='V1 ledger arithmetic proves signal validity',status='CONFIRMED_INCOMPLETE',count=9,impact='new tests and independent full trade reconstruction required',detail='arithmetic reconciliation did not audit feature generation'),dict(issue='H4 execution horizon mismatch',status='CONFIRMED',count=1,impact='lag1 correlation is before permitted next-settlement entry; not monetized movement',detail='V2 distinguishes impossible benchmark/open/delayed windows'),dict(issue='report embeds numeric claims and verdict',status='CONFIRMED',count=1,impact='V2 report reads actual result tables and criteria',detail='no direct P&L arithmetic effect')])
 # Verify every V1 H1 dev label actually exits before cutoff, not just signal timestamp.
 h1=[]
 for h in [1,5,20]:
  boundary=oldf.index.searchsorted(pd.Timestamp('2023-01-01'))-h-2
  for i,date in enumerate(oldf.index):
   if date<pd.Timestamp('2019-01-01') or date>=oldf.index[boundary] or i+h+1>=len(oldf):continue
   exit=oldf.index[i+h+1];assert exit<pd.Timestamp('2023-01-01')
   h1.append(dict(experiment='V1_H1',horizon=h,signal_timestamp=c.timestamp(date),entry_timestamp=c.timestamp(oldf.index[i+1]),exit_timestamp=c.timestamp(exit),contracts='|'.join(oldf.iloc[i][[f'c{k}' for k in range(1,6)]]),segment='dev',bounded=True))
 # Roll vicinity distributions on an identical complete date grid.
 roll=f.roll.fillna(True);near=roll|roll.shift(1,fill_value=True)|roll.shift(-1,fill_value=True)
 distributions=[]
 for seg,(start,end) in c.SEGMENTS.items():
  for tag,mask in [('roll',roll),('near_roll',near),('away',~near)]:
   for col in ['r1','r2','r3','r5','ds1','dc5']:
    x=f.loc[(f.index>=start)&(f.index<=end)&mask,col].dropna()
    distributions.append(dict(segment=seg,group=tag,feature=col,n=len(x),mean=x.mean(),std=x.std(),p01=x.quantile(.01),p99=x.quantile(.99)))
 out={'audit.csv':pd.DataFrame(audit),'v1_fixed_labels.csv':lab,'v1_all_boundary_labels.csv':pd.DataFrame(labels),'v1_h1_labels.csv':pd.DataFrame(h1),'v1_fixed_changes.csv':pd.DataFrame(changes),'v1_leadlag_changes.csv':ll,'roll_distributions.csv':pd.DataFrame(distributions),'cm_prices.csv':d['cm'].reset_index(),'panel_gaps.csv':pd.DataFrame({'missing_source_date':missing})}
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_audit_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for n,x in out.items():z.writestr(n,x.to_csv(index=False))
  z.writestr('provenance.json',json.dumps({'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}))
 print(out['audit.csv'].to_string(index=False));print(ll.query('source==2 and target==3').to_string(index=False))
 return out
if __name__=='__main__':run()
