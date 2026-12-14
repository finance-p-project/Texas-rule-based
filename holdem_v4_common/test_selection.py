import unittest
from .selection import select_representative

class SelectionTests(unittest.TestCase):
    def test_overlapping_intervals_are_not_ties(self):
        scores={"C":dict(internal_bb100=150,bot_bb100=80,ci95_low=90,ci95_high=210),
                "E":dict(internal_bb100=140,bot_bb100=200,ci95_low=85,ci95_high=195)}
        self.assertEqual(select_representative(scores),("C",["C"]))
    def test_exact_tie(self):
        scores={"A":dict(internal_bb100=150,bot_bb100=80),
                "B":dict(internal_bb100=150,bot_bb100=200),
                "C":dict(internal_bb100=140,bot_bb100=500)}
        self.assertEqual(select_representative(scores),("B",["A","B"]))
    def test_double_tie_deterministic(self):
        scores={m:dict(internal_bb100=10,bot_bb100=20) for m in "FE"}
        self.assertEqual(select_representative(scores),("E",["E","F"]))
    def test_reject_nan(self):
        with self.assertRaises(ValueError):
            select_representative({"A": dict(internal_bb100=float("nan"),bot_bb100=1)})
if __name__=="__main__": unittest.main()
