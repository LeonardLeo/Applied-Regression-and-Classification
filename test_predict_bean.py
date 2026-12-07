import unittest
from predict_bean import inputs,FEATURES
class Tests(unittest.TestCase):
    def test_measurements(self):
        f={k:1.0 for k in reversed(FEATURES)}
        self.assertEqual(inputs(f).columns.tolist(),FEATURES)
        f[FEATURES[0]]=float("inf")
        with self.assertRaises(ValueError):inputs(f)
    def test_missing_and_extra(self):
        with self.assertRaises(ValueError):inputs({})
        with self.assertRaises(ValueError):inputs({**{k:1 for k in FEATURES},"label":"X"})
if __name__=="__main__":unittest.main()
