import unittest
from actions import paths
from ownership import check,ROOT
from src.regimes09 import classify,forecast,ridge,choose,target,picks
from src.execution09 import Tape,play

class Tiny:
    days=['1','2','3']
    daily={'a':{d:(100,100,5000) for d in ['1','2','3']}}
    def bar(self,j,c,h):return (100,100,5000 if h==10 else 10000000)

class StagedTest(unittest.TestCase):
    def test_guard(self):
        p,m=paths('A09')
        self.assertTrue(check(model=m))
        self.assertEqual(p,ROOT/'artifacts/experiments/A09')
        with self.assertRaises(ValueError):paths('../A09')
        with self.assertRaises(ValueError):check(model=ROOT/'data/A09.json')

    def test_held_out_probabilities(self):
        rows=[(i,[i%3,i],i%3) for i in range(100)]
        a=classify(rows,53)
        self.assertEqual(a,classify(rows[:50],53))
        self.assertEqual(a['last_label'],50)
        self.assertEqual(ridge(rows,53,2),ridge(rows[:50],53,2))
        self.assertAlmostEqual(sum(forecast(a,[1,4])),1)
        self.assertIsNone(forecast(a,None))
        self.assertIsNone(classify(rows[:35],53))

    def test_interface(self):
        self.assertEqual([target(100,v) for v in (99,100,101)],[0,1,2])
        self.assertEqual(choose({'Q':-1.,'DEF':.1},{'Q':True,'DEF':True}),'DEF')
        self.assertEqual(choose({'Q':-1.,'DEF':.1},{'Q':True,'DEF':False}),'PAUSE')
        self.assertEqual(choose({'Q':float('nan')},{'Q':True}),'PAUSE')
        self.assertEqual(choose({'Q':-1.,'DEF':.1},{'Q':True,'DEF':True},('Q','GAP')),'PAUSE')

    def test_volume_and_stop(self):
        tape=Tape(Tiny())
        tape.opens={'a':{('1',12):100,('2',11):100,('2',12):100}}
        self.assertEqual(tape.bar(0,'a',12)[2],5000)
        tape.bars={'a':{('1',12):[100,50000,100,100]}}
        log=[]
        out=play(tape,{0:'a',1:'a'},{i:{'a':{'p':100}} for i in range(2)},0,2,log=log)
        self.assertEqual(log[0]['qty'],50)
        self.assertEqual(out['halt'],'1')
        self.assertEqual(out['buys'],1)
        self.assertEqual(log[1]['side'],'sell')

    def test_fixed_candidates(self):
        m=Tiny()
        m.days=list(range(21))
        m.daily={k:{i:(100,100+i%2,5000) for i in m.days} for k in ('a','b','c')}
        base=dict(vol=.02,r=.01,r5=-.06,p=105,rv=1.1,n=0,g='X',peer=0,market=0,amt=10)
        book={'a':base,'b':dict(base,r=-.02,r5=.03,p=95),'c':dict(base,vol=.01,r5=0)}
        result=picks(m,20,book,[-.01,.25])
        self.assertEqual([result[k] for k in ('REBOUND','REVERT','DEF')],['a','b','c'])
        self.assertEqual(picks(m,20,book,[.01,.6])['DEF'],'')
