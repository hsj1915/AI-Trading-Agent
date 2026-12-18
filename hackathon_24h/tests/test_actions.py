import unittest

import numpy as np

from actions import paths
from demo import Demo
from src.action_policy import fit_actions, pairwise_rank, recommend, menu, payoff
from src.simulation import simulate


class ActionTests(unittest.TestCase):
    def test_runtime(self):
        p, m = paths("A03")
        self.assertEqual(p.name,"A03")
        self.assertEqual(m.name,"A03.json")
        with self.assertRaises(ValueError):
            paths("../elsewhere")

    def test_known_payoff(self):
        m = Demo()
        expected = simulate(m,{0:"000001"},{0:{"000001":{"p":10000}}},0,1)
        self.assertAlmostEqual(payoff(m,0,"000001",10000), expected["net"])
        self.assertEqual(payoff(m,0,"000001",100),0.)
        class Blocked(Demo):
            def bar(self,i,c,h):
                if i==1 and h==11:
                    return (0,0,0)
                return super().bar(i,c,h)
        self.assertIsNone(payoff(Blocked(),0,"000001",10000))

    def test_eligibility(self):
        t = dict(simids=list(range(24)), g="g", n=5, wins=15, r=.02, rv=1.2,
                 breadth=.5, r5=.1, vol=.05, peer=.01, tail=-.04, prior=.006)
        book = dict(p=t, same=t, weak=dict(t,g="b",wins=12), good=dict(t,g="c"))
        log = dict(state=[0]*6, first={"Q":"p"}, pool=list(book))
        self.assertEqual(list(menu(book,log)),["p","good"])
        book["p"]=dict(t,simids=[])
        self.assertEqual(menu(book,log),{})

    def test_causal_fit_and_choice(self):
        rows = [(j,[([-1.],-1.),([1.],1.)]) for j in range(110)]
        m = fit_actions(rows,72)
        self.assertEqual(m, fit_actions(rows[:69],72))
        self.assertEqual(m["last_label"],69)
        self.assertEqual(m["pairs"],69*3)
        for a in ("LTR","EV"):
            for codes, act in [({},"HOLD"),({"p":[-1.]},"HOLD"),
                               ({"p":[1.],"alt":[1.]},"KEEP"),({"p":[-1.],"alt":[1.]},"SWITCH")]:
                self.assertEqual(recommend(m,codes,a)["action"],act)
            with self.assertRaises(ValueError):
                recommend(m, {"p":[float("nan")]}, a)

    def test_ranking_invariant_to_gap_magnitude(self):
        x = np.array([[1.],[1.],[1.]])
        weights = np.ones(3)
        score = pairwise_rank(x,np.array([1,1,-10]),weights)
        self.assertGreater(score.item(),0.)
        np.testing.assert_array_equal(score,pairwise_rank(x,np.array([30,30,-1]),weights))
        self.assertEqual(pairwise_rank(x,np.zeros(3),weights).item(),0.)

