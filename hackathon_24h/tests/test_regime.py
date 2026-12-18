import unittest

from demo import Demo
from regime import paths
from src.regime import (allocate,bind,Allocation,CAP,market_state,label,train,sized_order)
from src.regime.replay import simulate


class MarketOnly(unittest.TestCase):
    def setUp(self):
        paths("A04")
        self.available = dict(sector=True,momentum=True)
        self.est = dict(spread=.7,losses=dict(sector=.25,momentum=1.),
                        historical=dict(sector=.75,momentum=.8))

    def test_owner(self):
        with self.assertRaises(ValueError):
            paths("../A04")

    def test_market_only(self):
        with self.assertRaises(ValueError):
            allocate("SR",dict(sector="000001",momentum=True),self.est)
        self.assertEqual(allocate("S",self.available,self.est),Allocation("momentum",.45))
        self.assertEqual(allocate("SR",self.available,self.est),Allocation("momentum",.225))
        self.assertEqual(allocate("R",self.available,self.est),Allocation("sector",.45))
        self.assertEqual(allocate("SR",dict(sector=True,momentum=False),self.est).strategy,"sector")
        self.assertEqual(allocate("SR",dict(sector=False,momentum=False),self.est).weight,0.)
        self.assertEqual(allocate("SR",self.available,None).weight,0.)
        self.est["losses"]["momentum"]=float("nan")
        self.assertEqual(allocate("SR",self.available,self.est).weight,0.)

    def test_binding(self):
        a=allocate("SR",self.available,self.est)
        picks=dict(sector="100000",momentum="200000")
        self.assertEqual(bind(a,picks),"200000")
        for invalid in (Allocation("100000",.45),Allocation("SWITCH",.45),Allocation("sector",.46)):
            with self.assertRaises(ValueError):
                bind(invalid,picks)
        with self.assertRaises(ValueError):
            bind(a,dict(sector="100000"))

    def test_variable_quantity(self):
        for weight,n in [(.45,441),(.225,220)]:
            qty,request=sized_order(1e7,10000,(10000,10100,1e6),weight)
            self.assertEqual(qty,n)
            self.assertEqual(request,n)
        with self.assertRaises(ValueError):
            sized_order(1e7,10000,(10000,10100,1e6),.451)
        m=Demo()
        c="000001"
        r=simulate(m,{0:c},{0:{c:{"p":10000}}},{0:CAP},0,1)
        self.assertAlmostEqual(label(m,0,c,10000),r["net"])

    def test_index_cutoff(self):
        class Data:
            days=list(range(25))
            bench={i:(0,i+1,0) for i in range(25)}
        features=market_state(Data,20,[0]*6)
        Data.bench[20]=(0,100000,0)
        self.assertEqual(features,market_state(Data,20,[0]*6))
        self.assertEqual(len(features),9)

    def test_fit_embargo(self):
        data=[(i,[i%5,i],i*.1) for i in range(100)]
        def fitted(rows):
            return train({name:rows for name in ("sector","momentum","spread")},80)
        self.assertEqual(fitted(data),fitted(data[:77]))
        self.assertEqual(fitted(data)["spread"]["last_label"],77)
