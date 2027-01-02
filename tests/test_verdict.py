import unittest

from claimcheck.verdict import strongest_scores, verdict_for_scores


class VerdictTests(unittest.TestCase):
    def test_supports(self):
        self.assertEqual(verdict_for_scores(0.9, 0.1, 0.55), "SUPPORTS")

    def test_contradicts(self):
        self.assertEqual(verdict_for_scores(0.1, 0.9, 0.55), "CONTRADICTS")

    def test_abstains_when_both_scores_are_low(self):
        self.assertEqual(verdict_for_scores(0.2, 0.3, 0.55), "NOT_ENOUGH_EVIDENCE")

    def test_mixed_evidence(self):
        self.assertEqual(verdict_for_scores(0.8, 0.75, 0.55), "MIXED_EVIDENCE")

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            verdict_for_scores(0.8, 0.1, 1.2)

    def test_off_topic_sentences_do_not_count(self):
        sentences = [
            {"similarity": 0.8, "entailment": 0.7, "contradiction": 0.1},
            {"similarity": 0.1, "entailment": 0.0, "contradiction": 0.99},
        ]
        self.assertEqual(strongest_scores(sentences, 0.4), (0.7, 0.1))
        self.assertEqual(strongest_scores([], 0.4), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
