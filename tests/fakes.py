"""Tiny stand-ins for the two Hugging Face models, so tests need no downloads."""
from types import SimpleNamespace

import numpy as np

from claimcheck.retrieval import tokenize

VOCABULARY = ["aspirin", "lowers", "raises", "fever", "zinc", "colds", "mice", "sleep"]

CORPUS = [
    {"doc_id": "1", "title": "Aspirin trial", "abstract": ["Aspirin lowers fever.", "Mice sleep."]},
    {"doc_id": "2", "title": "Zinc trial", "abstract": ["Zinc raises colds."]},
    {"doc_id": "3", "title": "Mouse study", "abstract": ["Mice sleep."]},
]
for doc in CORPUS:
    doc["text"] = " ".join([doc["title"], *doc["abstract"]])


class FakeEncoder:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **_):
        self.calls += 1
        vectors = np.array([[tokenize(text).count(word) for word in VOCABULARY] for text in texts], dtype=float)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


class FakeNLI:
    """Entails identical sentences, and calls off-topic mouse sentences contradictions."""

    model = SimpleNamespace(config=SimpleNamespace(
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
    ))

    def predict(self, pairs, **_):
        rows = []
        for premise, hypothesis in pairs:
            if premise == hypothesis:
                rows.append([0.02, 0.90, 0.08])
            elif "Mice" in premise:
                rows.append([0.97, 0.01, 0.02])
            else:
                rows.append([0.05, 0.05, 0.90])
        return np.array(rows)
