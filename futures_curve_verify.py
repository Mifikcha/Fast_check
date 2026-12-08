"""Verify archived data hashes, as-of fills, independent ledgers and report links."""
import ast,zipfile,hashlib,json,re,io
from pathlib import Path
from urllib.parse import unquote
import pandas as pd
import futures_curve_probe as p

def main():
 checks={}
 for name in ['futures_curve_probe.py','futures_curve_diagnostics.py','futures_curve_report.py']:
  ast.parse(Path(name).read_text(encoding='utf-8-sig'))
  checks[name]={'sha256':hashlib.sha256(Path(name).read_bytes()).hexdigest(),'syntax':'OK'}
 with zipfile.ZipFile(p.RAW) as z:
  assert z.testzip() is None
  count=0
  for n in z.namelist():
   if not n.startswith('receipt_'):continue
   for r in json.loads(z.read(n)):
    assert hashlib.sha256(z.read(r['url'].rsplit('/',1)[-1])).hexdigest()==r['sha256'];count+=1
  checks['raw_sha256_verified']=count
 with zipfile.ZipFile(p.OUT) as z:
  assert z.testzip() is None
  q=json.loads(z.read('quality.json'));assert q['code_sha256']==checks['futures_curve_probe.py']['sha256']
  f=pd.read_csv(io.BytesIO(z.read('features.csv')),index_col=0)
  checks['feature_dates']=[f.index.min(),f.index.max()]
  s=pd.read_csv(io.BytesIO(z.read('strategies.csv')))
  a=s.query("segment=='test' and cost==15 and strategy=='fly_mr'").iloc[0]
  assert abs(a.gross_pct*1e4-4326)<1e-6 and abs(a.net_pct*1e4+2634)<1e-6
  checks['fly_mr_independent_cost_check']={'gross_usd':4326,'sides':int(a.contracts),'cost_usd':int(a.contracts)*15,'net_usd':-2634}
  for n in z.namelist():
   if n.endswith('_fills.csv'):
    d=pd.read_csv(io.BytesIO(z.read(n)),parse_dates=['date','signal_date'])
    assert (d.signal_date<d.date).all()
  checks['all_main_fills_signal_delay']='OK'
 with zipfile.ZipFile('futures_curve_diagnostics.zip') as z:
  assert z.testzip() is None
  d=pd.read_csv(io.BytesIO(z.read('ledger_checks.csv')))
  assert len(d)==9 and d.max_pnl_error.max()<1e-7
  checks['independent_ledgers']=len(d)
  pr=json.loads(z.read('provenance.json'));assert pr['code_sha256']==checks['futures_curve_diagnostics.py']['sha256']
 note=p.VAULT/'2026-12-08 Futures Curve Alpha Probe.md';text=note.read_text(encoding='utf-8')
 images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',text)
 assert len(images)==8
 for target in images:assert (note.parent/unquote(target)).is_file()
 assert 'Полная выгрузка запроса пока не приложена' not in text
 checks['report']={'images_present':len(images),'characters':len(text),'request_characters':len(Path('futures_curve_request.txt').read_text(encoding='utf-8-sig'))}
 checks['verification_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 Path('futures_curve_verification.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(checks,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
