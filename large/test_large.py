"""Run from the repository root with python -m unittest large.test_large."""
import io
import unittest
from collections import Counter

from . import Detector
from .sources import export, records


class LargeTest(unittest.TestCase):
    def test_sources(self):
        rows = list(records())
        self.assertEqual(Counter(r["split"] for r in rows),
                         dict(train=20439, dev=3202, prob=3430, threshold=5935, test=18904))
        splits = {}
        for r in rows:
            self.assertEqual(splits.setdefault(r["doc"], r["split"]), r["split"])
            if r["domain"] in ("complaint", "contract", "qa"):
                self.assertNotIn("text", r)
        self.assertEqual(export(rows, io.StringIO()), 2629)

    def test_deployed_example(self):
        score = Detector()
        text = ("On Tuesday I took the train to work for the first time in a month. "
                "The station clock was ten minutes slow, which made me think I had time to buy a coffee. "
                "I got back to the platform just as the doors closed. The next train came twenty minutes later.")
        result = score(text)
        for name, expected, flag in [("pooled", .943429, False), ("experts", .965241, True)]:
            self.assertAlmostEqual(result[name]["probability"], expected, delta=1e-4)
            self.assertEqual(result[name]["flagged"], flag)
        with self.assertRaises(ValueError):
            score("   ")
