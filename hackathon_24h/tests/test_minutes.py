import unittest
import numpy as np
from intraday import paths
from src.minutes import ARMS,candidates,clock
from src.minutes.execution import replay
from src.minutes.gate import activate,fit


class Bars:
    days=["d1","d2"]
    def __init__(self):
        self.quotes={}
    def bar(self,i,c,t):
        return self.quotes.get((i,t),(10000,10000,10000,10000,200000))


class IntradayTests(unittest.TestCase):
    def setUp(self):
        paths("A06")
        self.m=Bars()
        self.order=dict(code="000001",price=10000,weight=.45,trail=.01,dynamic=True,arm="B5")
        self.plan={(0,12):self.order}

    def test_owner(self):
        with self.assertRaises(ValueError):
            paths("../test")

    def test_trailing(self):
        self.m.quotes[0,13]=(10000,11000,9700,10200,200000)
        self.m.quotes[0,14]=(10200,10900,9800,10000,200000)
        self.m.quotes[0,15]=(9980,9980,9980,9980,200000)
        ledger=[]
        sim=replay(self.m,self.plan,0,0,ledger=ledger)
        self.assertEqual([r["time"] for r in ledger],["10:05","10:15"])
        self.assertEqual(ledger[-1]["price"],9980)
        self.assertEqual(sim["trails"],1)
        self.order["dynamic"]=False
        ledger=[]
        replay(self.m,self.plan,0,0,ledger=ledger)
        self.assertEqual(ledger[-1]["time"],"11:05")

    def test_late_exit_and_carry(self):
        self.m.quotes.update({(0,t):(10000,10000,10000,10000,0) for t in range(25,72)})
        r=replay(self.m,self.plan,0,0)
        self.assertGreater(r["residual"],0)
        self.assertEqual(replay(self.m,self.plan,0,1)["residual"],0)

    def test_unfilled(self):
        self.m.quotes[0,13]=(10500,10500,10500,10500,200000)
        self.assertEqual(replay(self.m,self.plan,0,0)["miss"],1)
        self.assertEqual(clock(70),"14:50")

    def test_mdd(self):
        self.m.quotes[0,14]=(7200,7200,7200,7200,200000)
        self.m.quotes[0,15]=(7200,7200,7200,7200,200000)
        self.plan[1,12]=self.order
        r=replay(self.m,self.plan,0,1)
        self.assertEqual(r["halt"],"d1")
        self.assertEqual(r["buys"],1)

    def test_learning(self):
        history=[(j,[float(j%3)]*5,{k+"_D":float(j%3)-1 for k in ARMS}) for j in range(80)]
        model=fit(history,60)
        self.assertEqual(model,fit(history[:58],60))
        flags={k:True for k in ARMS}
        self.assertEqual(activate(model,[2.]*5,flags)["arm"],"B5")
        self.assertEqual(activate(model,[0.]*5,flags)["arm"],"")
        with self.assertRaises(ValueError):
            activate(model,[1.]*5,dict(flags,B5="stock"))

    def test_candidates(self):
        a=np.tile(np.array([100.,101.,99.,100.,40.]),(12,1))
        b=a[:4].copy()
        a[-1]=[100.,103.,99.,102.,100.]
        b[-1]=a[-1]
        self.assertEqual(set(candidates(a,b)[1]),{"B5","M15"})
