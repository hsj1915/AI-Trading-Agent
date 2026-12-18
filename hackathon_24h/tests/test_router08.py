import unittest
from actions import paths
from ownership import ROOT,check
from src.router08 import route,bind,Action,residual
from src.feeds08 import minute_pair,available

class RouterTest(unittest.TestCase):
    def test_intrabar_bounds(self):
        from src.drawdown08 import HourlyRisk
        audit=HourlyRisk(None)
        audit.bars['a']={('today',12):(100,130,80,100)}
        log=[dict(day='today',hour=12,px=100,remaining=40000,cash=6000000,code='a'),
             dict(day='today',hour=13,px=100,remaining=0,cash=9990000,code='a')]
        bounds=audit.audit(log,['today'])
        self.assertLess(bounds['low_first'],bounds['high_first'])
        self.assertGreater(bounds['low_first'],10)
        self.assertEqual(bounds['unpriced_hours'],0)
    def test_paths(self):
        p,m=paths('A08')
        self.assertTrue(check(model=m))
        self.assertEqual(p,ROOT/'artifacts/experiments/A08')
        with self.assertRaises(ValueError):paths('../A08')
        with self.assertRaises(ValueError):check(model=ROOT/'local/fake.json')
    def test_gate(self):
        flags={'Q':True,'GAP':True}
        self.assertIs(route(flags,{'Q':0.,'GAP':-1.}),Action.PAUSE)
        self.assertIs(route(flags,{'Q':1.,'GAP':2.}),Action.GAP)
        self.assertIs(route(flags,{'Q':1.,'GAP':1.}),Action.Q)
        self.assertIs(route(flags,{'Q':float('nan'),'GAP':1.}),Action.PAUSE)
        self.assertIs(route(flags,{'Q':1.}),Action.PAUSE)
        self.assertIs(route({'Q':True,'GAP':False},{'Q':.1,'GAP':.2}),Action.Q)
        self.assertEqual(bind('GAP',{'GAP':'stock'}),'')
    def test_intraday_alignment(self):
        x={i:(10,10) for i in range(0,60,5)}
        y={i:(10,10) for i in range(0,60,15)}
        self.assertEqual(minute_pair(x,y),[0,0])
        x[55]=(10,12)
        self.assertIsNone(minute_pair(x,y))
        x.pop(55)
        self.assertIsNone(minute_pair(x,y))
    def test_embargo(self):
        rows=[(j,[1.,j],.2*j) for j in range(20)]
        self.assertIsNone(residual(rows,12))
        self.assertEqual(residual(rows,13),residual(rows[:10],13))
        self.assertEqual(residual(rows,13)['last_label'],10)
    def test_market_lags(self):
        rows={j:dict(flow=[j],news=[j],events=[j]) for j in range(5)}
        self.assertEqual(available(list(rows),4,rows),[3,3,2])
        rows[3]['news']=None
        self.assertIsNone(available(list(rows),4,rows))
