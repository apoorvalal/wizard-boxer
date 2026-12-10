"""Check the entry against the Lalten example and the JSON Lines contract."""
import io
import json
from pathlib import Path
import unittest

from submission import classify, predict, run


class SubmissionTest(unittest.TestCase):
    def test_example_and_order(self):
        examples = Path(__file__).with_name("examples") / "passages.jsonl"
        with examples.open(encoding="utf-8") as f:
            results = list(run(f, jsonl=True))
        self.assertEqual([r["id"] for r in results], ["train-01", "math-02"])
        self.assertAlmostEqual(results[0]["probability"], .942720, delta=1e-4)
        self.assertAlmostEqual(results[0]["cutoff"], .8976388665782224)
        for row in results:
            self.assertEqual(set(row), {"id", "probability", "cutoff", "flagged"})
            self.assertTrue(0 <= row["probability"] <= 1)
            self.assertEqual(row["flagged"], row["probability"] >= row["cutoff"])
        text = json.loads(examples.read_text().splitlines()[0])["text"]
        self.assertAlmostEqual(predict(text), results[0]["probability"])

    def test_stream(self):
        text = "First line.\nSecond line."
        self.assertEqual(list(run(io.StringIO(text))), [classify(text)])
        row = json.dumps({"id": 3, "text": text, "label": 0, "genre": "ignored"})
        batch = list(run(io.StringIO(row + "\n" + row), jsonl=True))
        self.assertEqual(batch, [{"id": 3, **classify(text)}] * 2)

    def test_bad_input(self):
        for bad in ('{}', 'null', '{"id":0,"text":" "}', '{"id":false,"text":"ok"}', 'oops'):
            with self.assertRaisesRegex(ValueError, "line 1"):
                list(run(io.StringIO(bad), jsonl=True))
        with self.assertRaisesRegex(ValueError, "8,192"):
            classify("a " * 8200)


if __name__ == "__main__":
    unittest.main()
