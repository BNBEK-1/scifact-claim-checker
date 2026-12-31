import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import claimcheck


class VerdictTests(unittest.TestCase):
    def test_supports(self):
        self.assertEqual(claimcheck.verdict_for_scores(0.9, 0.1, 0.55), "SUPPORTS")

    def test_contradicts(self):
        self.assertEqual(claimcheck.verdict_for_scores(0.1, 0.9, 0.55), "CONTRADICTS")

    def test_abstains_when_both_scores_are_low(self):
        self.assertEqual(claimcheck.verdict_for_scores(0.2, 0.3, 0.55), "NOT_ENOUGH_EVIDENCE")

    def test_mixed_evidence(self):
        self.assertEqual(claimcheck.verdict_for_scores(0.8, 0.75, 0.55), "MIXED_EVIDENCE")

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            claimcheck.verdict_for_scores(0.8, 0.1, 1.2)


class DatasetTests(unittest.TestCase):
    def test_loads_local_jsonl_and_normalises_abstract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "corpus.jsonl").write_text(
                json.dumps({"doc_id": 1, "title": "A study", "abstract": ["Sentence one.", "Sentence two."]}) + "\n",
                encoding="utf-8",
            )
            (root / "claims_dev.jsonl").write_text(
                json.dumps({"id": 2, "claim": "A scientific claim", "evidence": {}}) + "\n",
                encoding="utf-8",
            )
            corpus, dev = claimcheck.load_dataset(root)
            self.assertEqual(corpus[0]["doc_id"], "1")
            self.assertEqual(corpus[0]["abstract"], ["Sentence one.", "Sentence two."])
            self.assertEqual(corpus[0]["text"], "A study Sentence one. Sentence two.")
            self.assertEqual(dev[0]["claim"], "A scientific claim")

    def test_empty_corpus_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "corpus.jsonl").write_text("", encoding="utf-8")
            (root / "claims_dev.jsonl").write_text(
                json.dumps({"id": 2, "claim": "A scientific claim"}) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "corpus is empty"):
                claimcheck.load_dataset(root)

    def test_invalid_jsonl_has_clear_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "corpus.jsonl").write_text("{bad json}\n", encoding="utf-8")
            (root / "claims_dev.jsonl").write_text(
                json.dumps({"claim": "A scientific claim"}) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Invalid JSONL"):
                claimcheck.load_dataset(root)


if __name__ == "__main__":
    unittest.main()
