import unittest, sqlite3, tempfile, os
from unittest.mock import patch
from src.risk import validate,size
from src.kiwoom_mock import MockData,Outbox,review
from src.simulation import simulate,START,order
from src.strategies import rule,valid
from src.training import fit
from demo import Demo

class System(unittest.TestCase):
    def test_limit(self):
        limit,n=size(START,10000)
        self.assertEqual(limit,10200)
        self.assertEqual(order(START,10000,(10201,10000,500000)),0)
        self.assertEqual(order(START,10000,(10200,10000,400)),4)
        for args in [(10210,n,0),(limit,n+1,0),(limit,n,5_000_000)]:
            with self.assertRaises(ValueError):validate(START,10000,*args)
    def test_bad_model(self):
        for error in [ValueError,TimeoutError,ConnectionError]:
            def fail(v):raise error()
            data=dict(r=.01,rv=1,wins=14,tail=0,breadth=.5)
            self.assertEqual(review(['123456'],lambda c:data,fail)['action'],'HOLD')
        self.assertEqual(review([],None,None)['action'],'HOLD')
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(PermissionError):MockData().request('005930','info')
    def test_gate_restart(self):
        from ownership import ROOT
        with tempfile.TemporaryDirectory(dir=ROOT/'local') as base:
            p=base+'/test.sqlite';c='000001';lim,n=size(START,10000)
            args=['day',dict(action='KEEP',code=c,evidence='e1'),[c],10000,n,lim,START]
            con=sqlite3.connect(p);b=Outbox(con)
            for k in [dict(age=65),dict(latency=6),dict(pending=True),dict(halted=True)]:
                self.assertIsNone(b.enqueue(*args,**k))
            self.assertIsNone(b.enqueue(*[args[0],{'action':'KEEP','code':'999999','evidence':'e1'},*args[2:]]))
            self.assertTrue(b.enqueue(*args));con.close()
            con=sqlite3.connect(p);self.assertIsNone(Outbox(con).enqueue(*args));con.close()
    def test_stop(self):
        class Crash(Demo):
            days=['S1','S2','S3']
            def bar(self,i,c,h):
                return {12:(10000,9500,500000),14:(7400,7300,500000)}.get(h,(0,0,0))
        c='000001';log=[]
        r=simulate(Crash(),{0:c,1:c},{0:{c:{'p':10000}}},0,2,log=log)
        self.assertEqual([t['hour'] for t in log],[12,14])
        self.assertEqual(r['halt'],'S1')
        self.assertLess(r['mdd'],-10)
    def test_pending(self):
        class Partial(Demo):
            days=['S1','S2','S3']
            def bar(self,i,c,h):
                if i==1 and h==11:return 10000,10000,500
                return super().bar(i,c,h)
        c='000001'
        r=simulate(Partial(),{0:c,1:c},{0:{c:{'p':10000}}},0,2)
        self.assertEqual(r['buys'],1)
        self.assertGreater(r['residual'],0)
    def test_mature(self):
        rows=[(i,[i,i%4],i*.01) for i in range(100)]
        self.assertEqual(fit(rows,60),fit(rows[:57],60))
    def test_conflict(self):
        a=dict(n=5,r=.06,tail=-.08,wins=9,breadth=.55,simids=list(range(24)))
        self.assertFalse(valid(a))
        self.assertEqual(rule('a','',{'a':a}),'')
