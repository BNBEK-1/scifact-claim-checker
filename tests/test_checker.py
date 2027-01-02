import os
import tempfile
import unittest

import numpy as np

from claimcheck.checker import ClaimChecker, nli_label_ids
from claimcheck.retrieval import Retriever, fuse_rankings
from tests.fakes import CORPUS, FakeEncoder, FakeNLI


class TempCacheTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)


class RetrieverTests(TempCacheTestCase):
    def test_each_method_finds_the_matching_abstract_first(self):
        retriever = Retriever(CORPUS, FakeEncoder(), "fake")
        for method in ("BM25", "Dense", "Hybrid"):
            with self.subTest(method=method):
                self.assertEqual(retriever.rank("aspirin fever", method, 1)[0]["doc_id"], "1")

    def test_bm25_returns_nothing_without_shared_words(self):
        self.assertEqual(Retriever(CORPUS, FakeEncoder(), "fake").rank("quantum gravity", "BM25", 3), [])

    def test_unknown_method_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "method must be one of"):
            Retriever(CORPUS, FakeEncoder(), "fake").rank("aspirin", "TFIDF", 3)

    def test_corpus_vectors_are_cached_on_disk(self):
        first = Retriever(CORPUS, FakeEncoder(), "fake")
        encoder = FakeEncoder()
        second = Retriever(CORPUS, encoder, "fake")
        self.assertEqual(encoder.calls, 0)
        np.testing.assert_array_equal(first.doc_vectors, second.doc_vectors)

    def test_fusion_prefers_documents_both_rankings_like(self):
        fused = fuse_rankings([np.array([0, 1, 2]), np.array([1, 3, 0])])
        self.assertEqual(fused.tolist(), [1, 0, 3, 2])


class ClaimCheckerTests(TempCacheTestCase):
    def setUp(self):
        super().setUp()
        self.checker = ClaimChecker(CORPUS, FakeEncoder(), FakeNLI())

    def test_supporting_sentence_is_returned_as_evidence(self):
        result = self.checker.verify("Aspirin lowers fever.", min_similarity=0.5)
        self.assertEqual(result["verdict"], "SUPPORTS")
        self.assertEqual(result["evidence"][0]["sentence"], "Aspirin lowers fever.")
        self.assertEqual(result["evidence"][0]["doc_id"], "1")

    def test_off_topic_contradiction_wins_only_without_the_similarity_filter(self):
        claim = "Aspirin raises fever."
        self.assertEqual(self.checker.verify(claim, min_similarity=0.0)["verdict"], "CONTRADICTS")
        self.assertEqual(self.checker.verify(claim, min_similarity=0.5)["verdict"], "NOT_ENOUGH_EVIDENCE")

    def test_no_retrieved_abstract_means_abstain(self):
        result = self.checker.verify("quantum gravity", method="BM25")
        self.assertEqual(result["verdict"], "NOT_ENOUGH_EVIDENCE")
        self.assertEqual(result["evidence"], [])

    def test_empty_claim_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.checker.verify("  ")

    def test_model_without_named_labels_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "entailment"):
            nli_label_ids({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})


if __name__ == "__main__":
    unittest.main()
