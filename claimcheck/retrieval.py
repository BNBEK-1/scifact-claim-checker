"""Rank abstracts for a claim with BM25, dense embeddings, or their rank fusion."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

METHODS = ("Hybrid", "BM25", "Dense")
FUSION_DEPTH = 100
FUSION_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def fuse_rankings(rankings: list[np.ndarray]) -> np.ndarray:
    """Reciprocal rank fusion, which needs no shared scale between retrievers."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking[:FUSION_DEPTH], start=1):
            scores[int(index)] = scores.get(int(index), 0.0) + 1 / (FUSION_K + rank)
    return np.array(sorted(scores, key=scores.get, reverse=True), dtype=int)


class Retriever:
    def __init__(self, corpus: list[dict], encoder, encoder_name: str, cache_dir: str | Path = ".cache"):
        self.corpus = corpus
        self.encoder = encoder
        self.bm25 = BM25Okapi([tokenize(doc["text"]) for doc in corpus])
        self.doc_vectors = self._load_or_encode(encoder_name, Path(cache_dir))

    def _load_or_encode(self, encoder_name: str, cache_dir: Path) -> np.ndarray:
        texts = [doc["text"] for doc in self.corpus]
        digest = hashlib.sha256("\n".join([encoder_name, *texts]).encode("utf-8")).hexdigest()[:16]
        cache_path = cache_dir / f"corpus-{digest}.npy"
        if cache_path.exists():
            return np.load(cache_path)
        vectors = self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, vectors)
        return vectors

    def _rank_bm25(self, claim: str) -> np.ndarray:
        scores = np.asarray(self.bm25.get_scores(tokenize(claim)))
        order = np.argsort(-scores, kind="stable")
        # A zero score means no shared words; keeping those would return arbitrary abstracts.
        return order[scores[order] > 0]

    def _rank_dense(self, claim: str) -> np.ndarray:
        query = self.encoder.encode([claim], normalize_embeddings=True, show_progress_bar=False)[0]
        return np.argsort(-(self.doc_vectors @ query), kind="stable")

    def rank(self, claim: str, method: str, top_k: int) -> list[dict]:
        if method == "BM25":
            order = self._rank_bm25(claim)
        elif method == "Dense":
            order = self._rank_dense(claim)
        elif method == "Hybrid":
            order = fuse_rankings([self._rank_bm25(claim), self._rank_dense(claim)])
        else:
            raise ValueError(f"method must be one of {', '.join(METHODS)}")
        return [self.corpus[index] for index in order[:top_k]]
