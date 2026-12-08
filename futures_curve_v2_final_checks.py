"""Final diagnostics computed from actual saved ledgers; no parameter selection."""
import io,json,zipfile,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import futures_curve_v2 as c

def run():
 data=c.load_data();rows=[];delay=[]
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_e34_results.zip') as z:
  for name in z.namelist():
   if not name.endswith('_daily.csv'):continue
   tag=name[:-10];seg=tag.rsplit('_',1)[1];strategy=tag.rsplit('_',1)[0]
   d=pd.read_csv(io.BytesIO(z.read(name)),index_col=0,parse_dates=True)
   for cost in c.CFG['costs_usd_contract_side']:
    dd=d.copy();dd['cost']=dd.get('other_cost',pd.Series(0.,index=dd.index))+dd.sides*cost;dd['net']=dd.gross-dd.cost
    rows.append(dict(strategy=strategy,segment=seg,cost=cost,**c.metrics(dd)))
   if strategy=='SC_SPY_hedged':continue # Full hedge data lives in E34 run; do not silently drop dividends/borrow.
   fills=pd.read_csv(io.BytesIO(z.read(tag+'_fills.csv')),parse_dates=['date'])
   q={};targets={}
   # Delay the original timestamped decision schedule by exactly one source session; never use future prices for sizing.
   for date in d.index:
    for r in fills[fills.date==date].itertuples():q[r.contract]=q.get(r.contract,0)+r.quantity
    i=data['p'].index.get_loc(date)
    if i+1<len(data['p']):
     ex=data['p'].index[i+1]
     if c.segment(ex)==seg:targets[ex]={con:n for con,n in q.items() if n}
   dd,ff=c.account(data,targets,*c.SEGMENTS[seg],cost=15)
   delay.append(dict(strategy=strategy,segment=seg,delay='original decision +1 source session',**c.metrics(dd)))
 # V1 byte identity is a mandatory invariant, not an assertion about statistical validity.
 snap=json.loads((c.ROOT/'futures_curve_v2_v1_snapshot.json').read_text())
 for n,h in snap.items():assert hashlib.sha256((c.ROOT/n).read_bytes()).hexdigest()==h,n
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_final_checks.zip','w',zipfile.ZIP_DEFLATED) as z:
  z.writestr('e34_cost_sensitivity.csv',pd.DataFrame(rows).to_csv(index=False));z.writestr('e34_extra_delay.csv',pd.DataFrame(delay).to_csv(index=False));z.writestr('v1_snapshot_check.json',json.dumps({'unchanged':True,'hashes':snap}));z.writestr('code_sha256.txt',hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 print('V1 unchanged; ledger-derived cost and delay diagnostics saved')
if __name__=='__main__':run()
