import unittest
import datetime as dt
from supervisor import paths
from src.supervisor import Action,Signal,admit,decide,external


class Supervisor(unittest.TestCase):
    def setUp(self):
        paths("A07")

    def test_only_run(self):
        signal=Signal("000001",10000.)
        self.assertIs(admit(signal,Action.RUN),signal)
        for invalid in (Action.PAUSE,"RUN",True,1,None,dict(code="000002",action="RUN")):
            self.assertIsNone(admit(signal,invalid))
        self.assertIsNone(admit(None,Action.RUN))
        with self.assertRaises(AttributeError):
            signal.code="000002"

    def test_invalid_model(self):
        model=dict(w=[1],sd=[1],mean=[0],bias=0)
        for x in (None,[float("nan")],[0],[-.001],[1,2]):
            self.assertIs(decide(model,x),Action.PAUSE)
        self.assertIs(decide(model,[.001]),Action.RUN)
        self.assertIs(decide(None,[.1]),Action.PAUSE)

    def test_prior_sessions(self):
        day=dt.date(2026,6,20)
        key=day.strftime("%Y%m%d")
        series={(day-dt.timedelta(days=j)).strftime("%Y%m%d"):500.-j for j in range(260)}
        feeds={a+"_1d":series for a in ("k200","k150","sp500","chips","vix")}
        feeds.update(k200_1h={key:0.},k150_1h={key:.01})
        features,dates=external(feeds,key)
        series[key]=1000000
        self.assertEqual(features,external(feeds,key)[0])
        self.assertTrue(all(d<key for d in dates.values()))
        feeds["k200_1h"].clear()
        self.assertIsNone(external(feeds,key)[0])
