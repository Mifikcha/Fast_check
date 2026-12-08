"""Focused V2 regression checks for timing, rolling, gaps and position accounting."""
import unittest
import numpy as np
import pandas as pd
import futures_curve_v2 as c

class Checks(unittest.TestCase):
 def setUp(self):
  self.idx=pd.bdate_range('2024-01-02',periods=8)
  self.a='VX_2024-06-18';self.b='VX_2024-07-17'
  self.p=pd.DataFrame({self.a:20.,self.b:30.},index=self.idx)
  self.d={'p':self.p}
 def test_no_roll_profit(self):
  targets={dt:{self.a:2} for dt in self.idx[:3]};targets.update({dt:{self.b:1} for dt in self.idx[3:-1]})
  d,f=c.account(self.d,targets,self.idx[0],self.idx[-1],15)
  self.assertEqual(d.gross.sum(),0);self.assertEqual(d.net.sum(),-f.quantity.abs().sum()*15)
 def test_partial_and_reverse(self):
  q=[2,1,-1,-1,0,0,0,0];tg={dt:{self.a:n} for dt,n in zip(self.idx,q)}
  d,f=c.account(self.d,tg,self.idx[0],self.idx[-1],15)
  self.assertEqual(f.quantity.tolist(),[2,-1,-2,1]);self.assertEqual(d.cost.sum(),90)
 def test_missing_session_not_compressed(self):
  f=pd.DataFrame({'c1':self.a},index=self.idx);f.loc[self.idx[3],'c1']=None
  out=c.aligned_returns(f,self.p,1)
  self.assertTrue(np.isnan(out.loc[self.idx[4]]));self.assertEqual(out.loc[self.idx[5]],0)
 def test_gap_quote_fails(self):
  self.p.loc[self.idx[2],self.a]=np.nan
  with self.assertRaises(ValueError):c.account(self.d,{dt:{self.a:1} for dt in self.idx},self.idx[0],self.idx[-1])
 def test_future_changes_do_not_change_earlier_pnl(self):
  tg={dt:{self.a:1} for dt in self.idx[:-1]};a,_=c.account(self.d,tg,self.idx[0],self.idx[-1])
  p2=self.p.copy();p2.loc[self.idx[5]:,self.a]=999
  b,_=c.account({'p':p2},tg,self.idx[0],self.idx[-1]);pd.testing.assert_frame_equal(a.iloc[:5],b.iloc[:5])
 def test_boundaries_and_dst(self):
  self.assertFalse(c.bounded('2022-12-30','2023-01-03','2023-01-04'))
  self.assertFalse(c.bounded('2022-12-29','2022-12-30','2023-01-03'))
  self.assertLess(c.timestamp('2024-08-05'),c.timestamp('2024-08-06','open'))
  self.assertLess(c.timestamp('2024-12-06'),c.timestamp('2024-12-09','open'))
 def test_integer_budget_and_hedge(self):
  q=c.lot_pair([20,30],[-1,1.3]);self.assertLessEqual(np.sum(abs(q)*np.array([20,30]))*1000,c.GROSS)
 def test_builder_liquidity_and_future_mutation(self):
  from futures_curve_v2_e34 import portfolio
  f=pd.DataFrame({'c1':self.a},index=self.idx)
  v=pd.DataFrame(1000.,index=self.idx,columns=self.p.columns);oi=v.copy()
  d={'p':self.p,'f':f,'v':v,'oi':oi}
  sig=pd.Series(1.,index=self.idx)
  v.loc[self.idx[1],self.a]=np.nan;v.loc[self.idx[2],self.a]=0
  tg,obs=portfolio(d,sig)
  self.assertNotIn(self.idx[2],tg);self.assertNotIn(self.idx[3],tg)
  old={dt:q.copy() for dt,q in tg.items() if dt<self.idx[5]}
  self.p.loc[self.idx[5]:,self.a]=100
  tg2,_=portfolio(d,sig)
  self.assertEqual(old,{dt:q for dt,q in tg2.items() if dt<self.idx[5]})
  c.validate_observations(obs)
 def test_execution_before_signal_rejected(self):
  t=c.timestamp(self.idx[1])
  df=pd.DataFrame([{'signal_timestamp':t,'entry_timestamp':t,'exit_timestamp':c.timestamp(self.idx[2])}])
  with self.assertRaises(ValueError):c.validate_observations(df)
 def test_no_extrapolation_math(self):
  from futures_curve_v2_e34 import curve_value
  d={'p':self.p,'expiry':pd.Series({self.a:pd.Timestamp(self.a[3:]),self.b:pd.Timestamp(self.b[3:])}),'spot':pd.Series(15.,index=self.idx)}
  self.assertTrue(np.isnan(curve_value(d,self.idx[0],10,False)))
  self.assertTrue(np.isfinite(curve_value(d,self.idx[0],10,True)))
if __name__=='__main__':unittest.main(verbosity=2)
