import unittest
from fusion.train_market import data, synthetic, experiment

class MarketTest(unittest.TestCase):
    def test_future_bars_do_not_change_fit_or_scores(self):
        bars, codes, sectors = synthetic()
        original = experiment(bars, codes, sectors)
        self.assertEqual(original['model']['n'], 240)
        self.assertEqual(original['model']['last'], original['decision_day'] - 2)
        bars[-1, :, 24:, :4] *= 2
        self.assertEqual(experiment(bars, codes, sectors), original)
    def test_reject_external_input(self):
        with self.assertRaises(ValueError):
            data('../other.npz')
