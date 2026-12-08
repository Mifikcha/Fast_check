"""Final V2 integrity, observation-boundary and result/report checks."""
from pathlib import Path
import ast,io,json,zipfile,hashlib,re
from urllib.parse import unquote
import pandas as pd
import numpy as np
import futures_curve_v2 as c

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(z,n):return pd.read_csv(io.BytesIO(z.read(n)))
def run():
 checks={};snap=json.loads((c.ROOT/'futures_curve_v2_v1_snapshot.json').read_text())
 for name,h in snap.items():assert sha(c.ROOT/name)==h,name
 checks['v1_unchanged_files']=len(snap)
 hashes={}
 for path in c.ROOT.glob('futures_curve_v2*.py'):
  ast.parse(path.read_text(encoding='utf-8-sig'));hashes[path.name]=sha(path)
 checks['source_sha256']=hashes
 archivechecks={}
 for name in ['extra','audit_results','e1_results','e2_results','e34_results','e5_results','e5_raw','final_checks']:
  path=c.ROOT/('futures_curve_v2_'+name+'.zip')
  with zipfile.ZipFile(path) as z:assert z.testzip() is None
  archivechecks[path.name]=dict(sha256=sha(path),bytes=path.stat().st_size)
 checks['archives']=archivechecks
 core=sha(c.ROOT/'futures_curve_v2.py')
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_e1_results.zip') as z:
  m=json.loads(z.read('metadata.json'));assert m['core_sha256']==core;assert m['code_sha256']==hashes['futures_curve_v2_e1.py']
  tr=read(z,'shock_trades.csv');c.validate_observations(tr)
  cases=read(z,'raw_path_audit_cases.csv');assert len(cases)==3 and cases.all_checks.all()
  checks['e1_full_raw_paths']=len(cases);checks['e1_bounded_trade_rows']=len(tr)
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_e2_results.zip') as z:
  m=json.loads(z.read('metadata.json'));assert m['core_code_sha256']==core;assert m['source_code_sha256']==hashes['futures_curve_v2_e2.py'];assert all(m['checks'].values())
  tr=read(z,'trades.csv');feasible=tr.loc[~tr.unattainable];c.validate_observations(feasible)
  checks['e2_feasible_trade_rows']=len(feasible);checks['e2_selfchecks']=m['checks']
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_e34_results.zip') as z:
  m=json.loads(z.read('provenance.json'));assert m['code_sha256']==hashes['futures_curve_v2_e34.py']
  labels=read(z,'decomposition_labels.csv');c.validate_observations(labels);assert labels.identity_error.max()<1e-8
  for seg in c.SEGMENTS:
   d=read(z,'short_front_'+seg+'_daily.csv');assert abs(labels.loc[labels.segment==seg,'gross'].sum()-d.gross.sum())<1e-6
  for n in z.namelist():
   if n.endswith('_decisions.csv') or n.endswith('_labels.csv'):
    a=read(z,n)
    if len(a):c.validate_observations(a)
   if n.endswith('_daily.csv'):
    a=read(z,n);assert np.allclose(a.gross-a.cost,a.net)
    if 'margin_stress' in a:assert ((c.CAPITAL+a.net.cumsum())>=a.margin_stress).all()
  checks['e3_max_identity_error']=float(labels.identity_error.max());checks['e3_matches_actual_short_gross']=True
 with zipfile.ZipFile(c.ROOT/'futures_curve_v2_e5_results.zip') as z:
  q=json.loads(z.read('quality.json'));assert q['code_sha256']==hashes['futures_curve_v2_e5.py']
  a=read(z,'observations.csv')
  sd=pd.to_datetime(a.signal_timestamp);en=pd.to_datetime(a.entry_timestamp);ex=pd.to_datetime(a.exit_timestamp)
  assert (sd<en).all() and (en<ex).all()
  for seg,(start,end) in c.SEGMENTS.items():
   mask=a.segment==seg;assert(sd[mask]>=pd.Timestamp(start)).all() and(ex[mask]<=pd.Timestamp(end)).all()
  st=read(z,'stats.csv');new=st.loc[(st.segment=='new')&(st.strategy=='bm12')&(st.cost_bp_side==4.4)]
  assert len(new)==2 and new.execution_complete.all()
  checks['e5_observations']=len(a);checks['e5_new_execution_complete']=bool(new.execution_complete.all());checks['e5_seen_incomplete_cases']=len(q['missing_execution_outcomes'])
 review=json.loads((c.ROOT/'futures_curve_v2_review.json').read_text());assert not review['open_findings'];checks['review_open_findings']=0
 decisions=json.loads((c.ROOT/'futures_curve_v2_decisions.json').read_text(encoding='utf-8'));assert len(decisions['decisions'])==5
 assert decisions['code_sha256']==hashes['futures_curve_v2_decide.py']
 note=c.VAULT/'2026-12-08 Futures Curve Alpha Probe V2.md';body=note.read_text(encoding='utf-8')
 images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',body)
 for link in images:assert (note.parent/unquote(link)).is_file(),link
 assert len(images)==12
 assert (c.ROOT/'futures_curve_v2_request.txt').read_text(encoding='utf-8-sig').strip() in body
 checks['report']=dict(images=len(images),characters=len(body),sha256=sha(note),all_relative_images_exist=True,original_request_present=True)
 (c.ROOT/'futures_curve_v2_verification.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps({k:v for k,v in checks.items() if k not in ['source_sha256','archives']},indent=2,ensure_ascii=False))
 return checks
if __name__=='__main__':run()
