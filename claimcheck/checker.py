"""Check a claim: retrieve abstracts, score each sentence, decide or abstain."""
from __future__ import annotations

import numpy as np

from claimcheck.retrieval import Retriever
from claimcheck.verdict import strongest_scores, verdict_for_scores

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
EVIDENCE_SHOWN = 5


def nli_label_ids(id2label: dict) -> dict[str, int]:
    labels = {str(label).lower(): int(index) for index, label in id2label.items()}
    missing = {"entailment", "contradiction"} - labels.keys()
    if missing:
        raise RuntimeError(f"The NLI model does not name these labels: {sorted(missing)}")
    return labels


class ClaimChecker:
    def __init__(self, corpus: list[dict], encoder=None, nli=None):
        if encoder is None or nli is None:
            # Imported here so tests can pass small fakes without installing PyTorch.
            from sentence_transformers import CrossEncoder, SentenceTransformer

            encoder = encoder or SentenceTransformer(DENSE_MODEL)
            nli = nli or CrossEncoder(NLI_MODEL, max_length=384)
        self.encoder = encoder
        self.nli = nli
        self.label_ids = nli_label_ids(nli.model.config.id2label)
        self.retriever = Retriever(corpus, encoder, DENSE_MODEL)

    def score_sentences(self, claim: str, docs: list[dict]) -> list[dict]:
        """Score every abstract sentence for similarity, entailment and contradiction."""
        refs = [(doc, index) for doc in docs for index in range(len(doc["abstract"]))]
        if not refs:
            return []
        sentences = [doc["abstract"][index] for doc, index in refs]
        vectors = self.encoder.encode([claim, *sentences], normalize_embeddings=True, show_progress_bar=False)
        similarities = vectors[1:] @ vectors[0]
        # The model reads (premise, hypothesis): the evidence sentence first, then the claim.
        probs = np.asarray(self.nli.predict(
            [(sentence, claim) for sentence in sentences], apply_softmax=True, show_progress_bar=False,
        ))
        return [{
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "sentence_index": index,
            "sentence": doc["abstract"][index],
            "similarity": float(similarity),
            "entailment": float(row[self.label_ids["entailment"]]),
            "contradiction": float(row[self.label_ids["contradiction"]]),
        } for (doc, index), similarity, row in zip(refs, similarities, probs)]

    def verify(
        self, claim: str, method: str = "Hybrid", top_k: int = 10,
        threshold: float = 0.55, min_similarity: float = 0.0,
    ) -> dict:
        if not claim.strip():
            raise ValueError("Enter a non-empty scientific claim.")
        docs = self.retriever.rank(claim, method, top_k)
        scored = self.score_sentences(claim, docs)
        support, contradict = strongest_scores(scored, min_similarity)
        relevant = [item for item in scored if item["similarity"] >= min_similarity]
        relevant.sort(key=lambda item: max(item["entailment"], item["contradiction"]), reverse=True)
        return {
            "verdict": verdict_for_scores(support, contradict, threshold),
            "support": support,
            "contradict": contradict,
            "evidence": relevant[:EVIDENCE_SHOWN],
            "documents": docs,
        }
