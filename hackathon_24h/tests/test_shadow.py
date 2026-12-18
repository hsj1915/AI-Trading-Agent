import unittest
from shadow import review_day
from src.action_policy import COLUMNS


class ObserveOnly(unittest.TestCase):
    def setUp(self):
        n = len(COLUMNS)
        self.row = [1.] + [0.]*(n-1)
        self.model = dict(mean=[0.]*n, sd=[1.]*n, LTR=self.row+[0.], EV=[-1.]+[0.]*n)

    def test_explanation(self):
        report = review_day("20260518","20260430",self.model,{"A":self.row,"B":[-v for v in self.row]})
        self.assertEqual(report["review"],"DISAGREEMENT")
        self.assertEqual(report["mode"],"observe_only")
        self.assertNotIn("order",report)
        for v in report["proposals"].values():
            self.assertAlmostEqual(sum(v["contributions"].values()),v["gap"])
        self.assertEqual(report["proposals"]["EV"]["relative_to"],"A")
        self.assertEqual(report["proposals"]["EV"]["gap"],2.)

    def test_no_future_weights(self):
        with self.assertRaises(ValueError):
            review_day("20260401","20260402",self.model,{})
        self.assertEqual(review_day("20260402","20260402",self.model,{})["review"],"NO_MENU")
