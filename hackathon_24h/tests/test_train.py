import unittest
from ownership import ROOT,check
from train import locations,fit_classifier,daily_only
from src.regimes09 import classify
import datetime as dt

class StageOneTraining(unittest.TestCase):
    def test_actual_configuration(self):
        p,m=locations('T01')
        self.assertTrue(check(model=m))
        self.assertEqual(p,ROOT/'artifacts/experiments/T01')
        self.assertEqual(m,ROOT/'artifacts/models/T01.json')
        with self.assertRaises(ValueError):locations('../invalid')
        with self.assertRaises(ValueError):check(model=ROOT/'local/fake.json')
    def test_numerical_identity(self):
        rows=[(j,[j%5,j%2,j],j%3) for j in range(100)]
        model,log,loss=fit_classifier(rows,75)
        self.assertEqual(model,classify(rows[:72],75))
        self.assertEqual(log['last_label'],72)
        self.assertLess(loss[-1]['objective'],loss[0]['objective'])
        self.assertEqual(fit_classifier(rows,75,1200,0)[1]['steps'],1200)
    def test_no_same_date_closes(self):
        d=dt.date(2026,1,1)
        prices={(d-dt.timedelta(days=i)).strftime('%Y%m%d'):100+i for i in range(26)}
        data={k+'_1d':prices for k in ('sp500','chips','k150','k200','vix')}
        before=daily_only(data,'20260101')
        prices['20260101']=10000
        self.assertEqual(before,daily_only(data,'20260101'))
        self.assertEqual(len(before),12)
