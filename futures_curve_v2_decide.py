"""V2 resource decisions derived from saved evidence; no report-embedded results."""
import io,json,zipfile,hashlib
from pathlib import Path
import pandas as pd
import futures_curve_v2 as c

def read(archive,table):
 with zipfile.ZipFile(c.ROOT/archive) as z:return pd.read_csv(io.BytesIO(z.read(table)))

def run():
 e1=read('futures_curve_v2_e1_results.zip','strategy_metrics.csv')
 e2=read('futures_curve_v2_e2_results.zip','economics.csv')
 e34=read('futures_curve_v2_e34_results.zip','strategies.csv')
 e5=read('futures_curve_v2_e5_results.zip','stats.csv')
 main=e1[(e1.strategy=='shock')&(e1.exit_rule=='fixed5')&(e1.hedge=='ordinary')&(e1.delay==1)&(e1.cost==15)]
 if len(main)==0: # Use the actual explicit strategy identifier from E1, without selecting by P&L.
  main=e1[(e1.strategy=='shock_fixed5')&(e1.hedge=='ordinary')&(e1.delay==1)&(e1.cost==15)]
 if len(main)==0:
  print('E1 identifiers',e1.strategy.unique());raise ValueError('missing frozen primary E1 rule')
 n=main.set_index('segment').loc['new'];seen=main.set_index('segment').loc['seen']
 positive=bool(n.net_usd>0 and seen.net_usd>0 and n.breakeven_usd_side>=c.CFG['verdict']['minimum_breakeven_usd_side'] and n.loeo_min_net>0)
 enough=n.independent_episodes>=c.CFG['verdict']['minimum_new_independent_episodes']
 # Research continuation and confirmation are distinct: a positive economic lead may justify only a limited next test.
 decisions=[dict(experiment='E1',verdict='CONDITIONAL GO' if positive else ('NO GO' if enough else 'INSUFFICIENT DATA'),confirmation='INSUFFICIENT DATA' if not enough else c.verdict(n.to_dict(),True),reason='positive primary rule on seen and new, cost reserve and leave-one-crisis-out; short-only spread beta and settlement execution unresolved' if positive else 'primary rule does not meet economic continuation criteria',evidence=dict(new_net_usd=float(n.net_usd),new_breakeven=float(n.breakeven_usd_side),new_crises=int(n.independent_episodes),new_loeo_min=float(n.loeo_min_net)),next_test='Lock the same shock rule; synchronized executable legs, measured spread/fees, at least frozen minimum new independent crises; ordinary and beta hedge reported together; reject if net or LOEO loses after costs.')]
 frac=e2[(e2.portfolio=='residual_fractional_diagnostic')&(e2.scenario=='diag_settle0_hold1')&(e2.cost==0)&e2.segment.isin(['seen','new'])]
 if not len(frac):raise ValueError('missing true residual ceiling')
 headroom=float(frac.breakeven_usd_side.max())
 decisions.append(dict(experiment='E2',verdict='NO GO' if headroom<15 else 'CONDITIONAL GO',reason='even unattainable matched-factor fractional ceiling has insufficient per-side cost reserve' if headroom<15 else 'matched-factor ceiling needs execution verification',evidence=dict(best_ceiling_breakeven_usd_side=headroom),next_test='Close daily F2/F3 monetization; do not purchase intraday solely on these correlations.'))
 gate=e34[(e34.strategy=='short_risk_gate')&(e34.segment=='new')].iloc[0];bench=e34[(e34.strategy=='short_front')&(e34.segment=='new')].iloc[0]
 decisions.append(dict(experiment='E3',verdict='NO GO' if gate.net_usd<=0 else 'CONDITIONAL GO',reason='tested deformation gate remains unprofitable on new data; loss reduction alone is insufficient economic continuation evidence' if gate.net_usd<=0 else 'positive new-period carry gate requires risk-matched verification',evidence=dict(new_gate_net=float(gate.net_usd),new_short_net=float(bench.net_usd),incremental_net=float(gate.net_usd-bench.net_usd)),next_test='Keep decomposition as an attribution tool; no further model expansion on the tested risk gate. Spot-anchor boundary model must not be presented as unique roll-down.'))
 norm=e34[(e34.strategy=='SC_normalize')&(e34.segment=='new')].iloc[0]
 robust=norm.net_usd>0 and norm.breakeven_usd_side>=30 and norm.loeo_min_net>0
 decisions.append(dict(experiment='E4',verdict='CONDITIONAL GO' if robust else 'NO GO',original_replication='NOT TESTED',reason='daily literature adaptations fail robust profit criterion; exact intraday/options-based papers remain unreplicated' if not robust else 'normalization adaptation has positive cost reserve after deleting its best trade',evidence=dict(normalize_new_net=float(norm.net_usd),normalize_new_loeo=float(norm.loeo_min_net)),next_test='Do not select the profitable 2026 Ridge year as a validated strategy; require a new locked period and crisis-robust, risk-matched incremental P&L before allocation.'))
 bm=e5[(e5.strategy=='bm12')&(e5.segment=='new')&(e5.cost_bp_side==4.4)]
 decisions.append(dict(experiment='E5',verdict='NO GO' if len(bm) and (bm.gross_cny<=0).all() else 'INSUFFICIENT DATA',scope='SHFE adaptation only',original_US='NOT TESTED',reason='both BM12 baskets on new SHFE months lose before costs' if len(bm) and (bm.gross_cny<=0).all() else 'no complete economic comparison',evidence=bm[['basket','gross_cny','net_cny','execution_complete']].to_dict('records'),next_test='Original US replication requires individual-contract coverage and licensed access; no spending authorized, do not infer US failure from China.'))
 out=dict(decisions=decisions,criteria=c.CFG['verdict'],scope='No full-direction GO. Conditional continuation is a small specific E1 execution/independence test, not a multiyear commitment.',code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (c.ROOT/'futures_curve_v2_decisions.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(out,ensure_ascii=False,indent=2))
 return out
if __name__=='__main__':run()
