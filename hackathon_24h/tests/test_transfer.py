import unittest
from ownership import ROOT, check
import numpy as np
from transfer import initialize, forward, gradients, train, fit_fold, choose


class Learning(unittest.TestCase):
    def setUp(self):
        check(model=ROOT/"artifacts/models/A02.json")

    def test_gradients(self):
        x = np.random.default_rng(1).normal(size=(10,12))
        y = x[:,2]-x[:,3]
        w = initialize()
        def loss():
            return np.mean((forward(w,x)[1]-y)**2)
        for param, grad in zip(w, gradients(w,x,y)):
            for j in range(param.size):
                original = param.flat[j]
                param.flat[j] = original+1e-6
                hi = loss()
                param.flat[j] = original-1e-6
                lo = loss()
                param.flat[j] = original
                self.assertAlmostEqual(grad.flat[j], (hi-lo)/2e-6, places=6)
        new = train(w,x,y,8,.001)
        self.assertLess(np.mean((forward(new,x)[1]-y)**2), loss())
        for p, q in zip(w, initialize()):
            np.testing.assert_array_equal(p,q)

    def test_embargo(self):
        a = [[i, *np.sin(i+np.arange(12)), i%7] for i in range(150)]
        b = fit_fold((a,a),120)
        self.assertEqual(b["last_label"],117)
        self.assertEqual(b,fit_fold((a[:118],a[:118]),120))
        self.assertNotEqual(b["weights"]["PRE"],b["weights"]["FT"])

    def test_policy(self):
        self.assertEqual(choose("s","m",{"m":1}),"")
        self.assertEqual(choose("s","m",{"s":-1,"m":0}),"")
        self.assertEqual(choose("s","m",{"s":1,"m":2}),"m")
        self.assertEqual(choose("s","m",{"s":1,"m":1}),"s")
