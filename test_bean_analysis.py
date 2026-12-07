import unittest
import pandas as pd
from bean_analysis import clean,FEATURES
class Tests(unittest.TestCase):
    def test_conflicts_and_duplicates(self):
        def row(x,label):return {**{c:x for c in FEATURES},"Class":label}
        f,q=clean(pd.DataFrame([row(1,"a"),row(1,"a"),row(2,"a"),row(2,"b"),row(3,"b")]))
        self.assertEqual(q["conflicting_rows"],2);self.assertEqual(q["duplicate_rows"],1);self.assertEqual(len(f),2)
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):clean(pd.DataFrame([{**{c:float("nan") for c in FEATURES},"Class":"a"}]))
if __name__=="__main__":unittest.main()
