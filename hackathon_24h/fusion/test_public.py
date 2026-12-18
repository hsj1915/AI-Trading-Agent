"""Self-contained CPU checks without private weights, API keys or market feeds."""
import unittest
from fusion.pipeline import enrich
from d01_eval.replay import account, size

class Checks(unittest.TestCase):
    def test_no_unrelated_label(self):
        self.assertEqual(enrich({'prompt':'A report'}, [('other','up'),('','up')]),'A report')
        self.assertIn('up',enrich({'prompt':'A report'}, [('report','up')]))
    def test_size(self):
        self.assertEqual(size(10000000,10000,300,.0005,.0025),3)
        self.assertEqual(size(10000000,10000,100000,.0005,.0025),151)
    def test_wait_and_stop(self):
        class Bars:
            days=['20261102']
            def bar(self,i,c,s):
                return (10000,10000,9600,9600,1000)
        d=Bars.days[0]
        f={'x':dict(price=10000,volume=1000)}
        rows={d:{'plan':{'codes':['x']},'F':{'24':f,'30':f}},
              d+'/L11/24':dict(action='WAIT',decision_source='llm')}
        self.assertFalse(account(Bars(),rows,'L11')['trades'])
        rows[d+'/L11/30']=dict(action='BUY',decision_source='llm',code='x',alias='A')
        t,=account(Bars(),rows,'L11')['trades']
        self.assertEqual((t['slot'],t['pending'],t['exit_slot']),(31,'stop',32))

    def test_reconcile(self):
        from fusion.verified import reconcile as check
        for a,b,expected in [('1,201','1,200','증가'),('4','5','감소'),('4','4','동일'),('-','9','불명확')]:
            self.assertTrue(check(f'매출액 | 당해실적 | {a} | {b} | 1','기타').endswith(expected))
        self.assertEqual(check('정정사유 | 공시유보기한 연장','계약금액 증가'),'공시 유보 기한 변경')
        self.assertEqual(check('행사','기타'),'기타')
