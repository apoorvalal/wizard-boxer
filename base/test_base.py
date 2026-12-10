"""Integration checks against the public app's example. Requires the release weights."""
import unittest

from . import Detector

TEXT = ("On Tuesday I took the train to work for the first time in a month. "
        "The station clock was ten minutes slow, which made me think I had time to buy a coffee. "
        "I got back to the platform just as the doors closed. The next train came twenty minutes later.")


class BaseTest(unittest.TestCase):
    def test_base(self):
        score = Detector()
        result = score(TEXT)
        for name, expected, flag in [("pooled", .817103, False), ("experts", .942720, True),
                                     ("recht", .773812, False)]:
            self.assertAlmostEqual(result[name]["probability"], expected, delta=1e-4)
            self.assertEqual(result[name]["flagged"], flag)
        external = score(TEXT, editlens=True)
        self.assertAlmostEqual(external["experts"]["probability"], result["experts"]["probability"])
        self.assertFalse(external["experts"]["flagged"])
        self.assertAlmostEqual(external["recht"]["probability"], .009054, delta=1e-4)
        for text in ("  ", "a " * 8193):
            with self.assertRaises(ValueError):
                score(text)

    def test_continued(self):
        score = Detector(model="continued")
        result = score(TEXT)["continued"]
        self.assertAlmostEqual(result["probability"], .942915, delta=1e-4)
        self.assertFalse(result["flagged"])
        self.assertEqual(score(TEXT * 12), score(TEXT * 12 + " One more line."))
