import unittest,sys
from ownership import check,ROOT,owned
class Owner(unittest.TestCase):
    def test_config(self):
        self.assertTrue(check(model=ROOT/'artifacts/models/demo.json'))
        with self.assertRaises(ValueError):check(exe=ROOT/'test.exe')
        with self.assertRaises(ValueError):check(model=ROOT/'data/demo.json')
        with self.assertRaises(ValueError):owned(ROOT/'..'/'no')
