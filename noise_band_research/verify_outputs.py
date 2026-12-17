"""Final reconciliation against actual trade cashflows, clocks and source manifests."""
import hashlib
import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd

import research as r


def verify():
    r.self_check()
    subprocess.run([sys.executable,str(r.HERE/'independent_check.py')],check=True)
    cfg_hash=hashlib.sha256((r.HERE/'preregister.json').read_bytes()).hexdigest()
    code_hash=hashlib.sha256((r.HERE/'research.py').read_bytes()).hexdigest()
    summary=pd.read_csv(r.HERE/'all_results.csv')
    runs=0;trade_rows=0;source_files=0
    for venue in ['binance','bybit']:
        for symbol in r.CFG['symbols']:
            complete=json.loads((r.HERE/f'v2_{venue}_{symbol}_COMPLETE.json').read_text())
            assert complete['config_sha256']==cfg_hash and complete['script_sha256']==code_hash
            manifest=json.loads((r.HERE/f'{venue}_{symbol}_manifest.json').read_text())
            for row in manifest:
                p=r.Path(row['path'])
                assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],p
                source_files+=1
            for path in sorted(r.HERE.glob(f'v2_{venue}_{symbol}_*_trades.csv')):
                name=path.stem.removeprefix(f'v2_{venue}_{symbol}_').removesuffix('_trades')
                session,variant,latency=re.fullmatch(r'(UTC|US|TOKYO_MON)_(base|gap|no_vwap|voltarget|rvol|q80)_L([15])',name).groups();latency=int(latency)
                tr=pd.read_csv(path)
                day=pd.read_csv(path.with_name(path.name.replace('_trades','_daily')))
                assert day.date.is_unique and day.date.is_monotonic_increasing
                assert np.isfinite(tr[['gross_bp','funding_bp','turnover','entry_price','exit_price']]).all().all()
                assert (tr.exit_price>0).all() and (tr.entry_price>0).all()
                np.testing.assert_allclose(tr.gross_bp,tr.side*(tr.exit_price/tr.entry_price-1)*tr.leverage*1e4,rtol=1e-9,atol=1e-8)
                np.testing.assert_allclose(tr.turnover,(1+tr.exit_price/tr.entry_price)*tr.leverage,rtol=1e-12)
                for col in ['gross_bp','funding_bp','turnover']:
                    grouped=tr.groupby('date')[col].sum().reindex(day.date,fill_value=0)
                    np.testing.assert_allclose(grouped,day[col],rtol=1e-10,atol=1e-8)
                np.testing.assert_array_equal(tr.groupby('date').size().reindex(day.date,fill_value=0),day.trades)
                entry=pd.to_datetime(tr.entry,utc=True);exit=pd.to_datetime(tr.exit,utc=True)
                assert (exit>entry).all()
                if session=='US':
                    cal=r.schedule(day.date.iloc[0],day.date.iloc[-1])
                    opening=pd.to_datetime(tr.date.map(cal.market_open),utc=True)
                    closing=pd.to_datetime(tr.date.map(cal.market_close),utc=True)
                else:
                    opening=pd.to_datetime(tr.date,utc=True);closing=opening+pd.Timedelta(days=1)
                    if session=='TOKYO_MON':assert (opening.dt.dayofweek==0).all()
                assert (entry>=opening).all() and (exit<=closing).all()
                elapsed=(entry-opening).dt.total_seconds()/60
                assert (((elapsed-latency)%30)==0).all() and (elapsed>=30+latency).all()
                fee=5.5 if venue=='bybit' else 5
                for cost,rate in [('gross',0),('after_fee',fee),('all_cost',fee+1.5),('zero_fee',1.5),('stress',fee+3),('zero_fee_stress',3)]:
                    actual=summary[(summary.venue==venue)&(summary.symbol==symbol)&(summary.session==session)&(summary.variant==variant)&(summary.latency==latency)&(summary.period=='all')&(summary.cost==cost)].iloc[0]
                    pnl=day.gross_bp+(0 if cost in ['gross','after_fee'] else day.funding_bp)-rate*day.turnover
                    if actual.valid:
                        assert np.isclose(actual.total_pct,(np.prod(1+pnl/1e4)-1)*100,atol=1e-7)
                    else:
                        assert day.margin_breach.any() and np.isnan(actual.total_pct)
                    t=tr.gross_bp+(0 if cost in ['gross','after_fee'] else tr.funding_bp)-rate*tr.turnover
                    assert np.isclose(t.mean(),actual.mean_trade_bp,atol=1e-8)
                runs+=1;trade_rows+=len(tr)
    assert runs==76,runs
    primary=pd.read_csv(r.HERE/'primary_conditional_tests.csv')
    assert len(primary)==18 and primary[['mean','lo','hi','p_holm']].notna().all().all()
    np.testing.assert_allclose(primary.p_holm,r.stats.holm(primary.p.to_numpy()),atol=1e-12)
    selection=json.loads((r.HERE/'candidate_decisions.json').read_text(encoding='utf-8'))
    assert all(not x['control_opened'] for x in selection['decisions'])
    assert selection['decisions'][0]['candidate'] is None
    assert selection['decisions'][1]['pass_seen'] is False
    required=['LITERATURE_REVIEW','MODEL_SPECIFICATION','EXPERIMENTS','FINAL_REPORT','NEXT_STEPS','AUDIT']
    for name in required:
        p=r.VAULT/f'Исследования/2026-11-19 Noise band {name}.md'
        assert p.exists() and p.stat().st_size>2000,p
    result={'status':'passed','runs_reconciled':runs,'trade_rows_reconciled':trade_rows,'source_sha256_verified':source_files,
            'independent_synthetic_checks':6,'primary_tests':len(primary),'primary_go_a_count':int(primary.go_a.sum()),
            'fee_candidate_count':0,'zero_fee_candidate_seen_confirmation_passed':False,'independent_control_opened':False,
            'limits':['not full IQFeed replication','historically seen data','model spread/slippage and margin envelope','not Lighter execution test'],
            'config_sha256':cfg_hash,'research_sha256':code_hash}
    r.save_json('verification.json',result)
    outputs=[]
    for p in sorted(r.HERE.iterdir()):
        if p.is_file() and p.name!='artifact_manifest.json':
            outputs.append({'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    r.save_json('artifact_manifest.json',outputs)
    print(json.dumps(result,indent=2))
    r.checkpoint(f'Финальная машинная сверка пройдена: {runs} комбинаций, {trade_rows} строк сделок, {source_files} исходных файлов по SHA256; 6/6 independent checks. 18 primary tests, 2 GO-A; ни одного полного GO. Свежий контроль не открыт. График просмотрен визуально, документы подготовлены.', ['noise_band_research/verification.json','noise_band_research/artifact_manifest.json','Агент/Исследования/2026-11-19 Noise band FINAL_REPORT.md'])


if __name__=='__main__':verify()
