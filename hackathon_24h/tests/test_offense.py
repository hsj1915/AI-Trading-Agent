import unittest
from aggressive import choose,paths
from src.offense import scores,scale,guard_weight,streams,RULES
from src.offense.replay import simulate
from src.regime.replay import simulate as original
from demo import Demo


class Offense(unittest.TestCase):
    def setUp(self):
        paths("A05")

    def test_path(self):
        with self.assertRaises(ValueError):
            paths("../other")

    def test_signals(self):
        hist=[100.]*20
        self.assertEqual(set(scores(110,103,hist,.02,.03,2)),{"GAP","BREAK"})
        self.assertEqual(set(scores(101,99,hist,.04,-.08,1.2)),{"BREAK","REBOUND"})
        self.assertEqual(set(scores(99,98,hist,.01,.07,.80)),{"PULL"})
        for op in (100,0):
            self.assertFalse(scores(99,op,hist,.01,.07,.80))
        self.assertFalse(scores(102,101,hist,-.04,.06,3))

    def test_guard(self):
        self.assertAlmostEqual(guard_weight(.45,100,100),.45)
        self.assertAlmostEqual(guard_weight(.45,95,100),.90*5/(95*.20))
        self.assertEqual(guard_weight(.45,90,100),0)
        self.assertEqual(guard_weight(.1,99,100),.1)
        with self.assertRaises(ValueError):
            guard_weight(.5,100,100)

    def test_same_code(self):
        row=dict(day="S1")
        for k in RULES:
            row[k]=dict(code="000001",F=.45,H=.40,A=.23)
        for plan,weights,guard in streams(Demo(),[row]).values():
            self.assertEqual(plan,{0:"000001"})
            self.assertLessEqual(weights[0],.45)

    def test_training(self):
        model=dict(mean=[0.],sd=[1.],bias=.5,w=[.5])
        self.assertAlmostEqual(scale(model,[1.])["A"],.225)
        self.assertEqual(scale(model,[1.])["H"],.45)
        self.assertEqual(scale(model,[-1.])["A"],.45)
        self.assertEqual(scale(None,[1.])["A"],0.)

    def test_validation(self):
        def entry(x,n,d):
            return dict(median=x,account=dict(buys=n,mdd=d))
        results=dict(a=entry(2,9,-4),b=entry(3,22,-11))
        self.assertIsNone(choose(results))
        results.update(c=entry(1,10,-10),d=entry(1,11,-3))
        self.assertEqual(choose(results),"c")

    def test_account(self):
        c="000001"
        args=(Demo(),{0:c},{0:{c:{"p":10000}}},{0:.45},0,1)
        self.assertEqual(original(*args),simulate(*args))
        self.assertEqual(original(*args),simulate(*args,guard=True))
