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
    def test_selective_predictions(self):
        import numpy as np
        from bean_reliability import selective,choose_threshold,GROUPS
        self.assertEqual(sorted(c for cols in GROUPS.values() for c in cols),sorted(FEATURES))
        rows=selective(["A","A","B"],["A","B"],[[.99,.01],[.3,.7],[.2,.8]],[0,.75,1])
        self.assertEqual(rows[0]["accuracy"],2/3)
        self.assertEqual(rows[1]["coverage"],2/3)
        self.assertEqual(rows[1]["accuracy"],1)
        self.assertIsNone(rows[2]["accuracy"])
        self.assertEqual(choose_threshold(rows),.75)
        self.assertIsNone(choose_threshold(rows[:1]))
        with self.assertRaises(ValueError):selective(["A"],["A","B"],np.array([[.2,.2]]))
if __name__=="__main__":unittest.main()
