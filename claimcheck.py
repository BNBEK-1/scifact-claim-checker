from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

DATA_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
DATA_FILES = {"corpus.jsonl", "claims_dev.jsonl", "claims_train.jsonl"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def verdict_for_scores(support: float, contradict: float, threshold: float) -> str:
    """Map NLI scores to a cautious, four-way verdict."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if support >= threshold and contradict >= threshold and abs(support - contradict) < 0.12:
        return "MIXED_EVIDENCE"
    if max(support, contradict) < threshold:
        return "NOT_ENOUGH_EVIDENCE"
    return "SUPPORTS" if support > contradict else "CONTRADICTS"


def _read_jsonl(path: Path) -> list[dict]:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSONL in {path} (line {exc.lineno}): {exc.msg}") from exc
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Every non-empty line in {path} must contain a JSON object.")
    return rows


def load_dataset(data_dir: str | Path = "data") -> tuple[list[dict], list[dict]]:
    """Load SciFact files, downloading the official archive if the required files are absent."""
    data_dir = Path(data_dir)
    corpus_path = data_dir / "corpus.jsonl"
    dev_path = data_dir / "claims_dev.jsonl"

    if not corpus_path.exists() or not dev_path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        archive_path = data_dir / "scifact.tar.gz"
        if not archive_path.exists() or archive_path.stat().st_size == 0:
            temp_path = data_dir / "scifact.tar.download"
            try:
                with urlopen(DATA_URL, timeout=60) as response, temp_path.open("wb") as out:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
                if temp_path.stat().st_size == 0:
                    raise RuntimeError("The SciFact download was empty.")
                temp_path.replace(archive_path)
            except (OSError, URLError, TimeoutError) as exc:
                temp_path.unlink(missing_ok=True)
                raise RuntimeError(
                    "Could not download the SciFact dataset. Check your internet connection and try again."
                ) from exc

        try:
            with tarfile.open(archive_path, "r:gz") as archive:
                for member in archive.getmembers():
                    # Extract only known dataset files, by basename, to avoid unsafe archive paths.
                    if member.isfile() and Path(member.name).name in DATA_FILES:
                        member.name = Path(member.name).name
                        archive.extract(member, data_dir)
        except (tarfile.TarError, OSError) as exc:
            archive_path.unlink(missing_ok=True)
            raise RuntimeError(
                "The downloaded SciFact archive is invalid. Run the app again to download a fresh copy."
            ) from exc

    if not corpus_path.exists() or not dev_path.exists():
        raise FileNotFoundError(
            "SciFact data is incomplete: expected corpus.jsonl and claims_dev.jsonl in the data directory."
        )

    corpus = _read_jsonl(corpus_path)
    dev = _read_jsonl(dev_path)
    if not corpus:
        raise ValueError("The SciFact corpus is empty.")
    if not dev:
        raise ValueError("The SciFact development claims file is empty.")

    for doc in corpus:
        doc_id = doc.get("doc_id", doc.get("id"))
        if doc_id is None:
            raise ValueError("A SciFact corpus record is missing its doc_id.")
        doc["doc_id"] = str(doc_id)
        abstract = doc.get("abstract", [])
        if isinstance(abstract, str):
            try:
                parsed = json.loads(abstract)
                abstract = parsed if isinstance(parsed, list) else [abstract]
            except json.JSONDecodeError:
                abstract = [abstract]
        if not isinstance(abstract, list):
            abstract = []
        doc["abstract"] = [str(sentence) for sentence in abstract if str(sentence).strip()]
        doc["text"] = " ".join([str(doc.get("title", "")), *doc["abstract"]]).strip()

    for row in dev:
        if not isinstance(row.get("claim"), str) or not row["claim"].strip():
            raise ValueError("A SciFact development record is missing a non-empty claim.")
    return corpus, dev


class ClaimChecker:
    def __init__(
        self,
        corpus: list[dict],
        dense_model: str = DENSE_MODEL,
        nli_model: str = NLI_MODEL,
    ):
        if not corpus:
            raise ValueError("Cannot initialise ClaimChecker with an empty corpus.")
        self.corpus = corpus
        self.bm25 = BM25Okapi([_tokens(doc.get("text", "")) for doc in corpus])
        self.encoder = SentenceTransformer(dense_model)
        self.doc_vectors = self.encoder.encode(
            [doc.get("text", "") for doc in corpus],
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        )
        self.nli = CrossEncoder(nli_model, max_length=384)
        self.label_ids = self._get_label_ids()

    def _get_label_ids(self) -> dict[str, int]:
        labels = {str(v).lower(): int(k) for k, v in self.nli.model.config.id2label.items()}
        found = {}
        for name in ("entailment", "contradiction", "neutral"):
            for label, idx in labels.items():
                if name in label:
                    found[name] = idx
                    break
        if len(found) == 3:
            return found
        if self.nli.model.config.num_labels == 3:
            # Fallback for NLI checkpoints that expose only LABEL_0/LABEL_1/LABEL_2.
            return {"contradiction": 0, "entailment": 1, "neutral": 2}
        raise RuntimeError(f"Could not identify NLI labels: {labels}")

    def retrieve(self, claim: str, method: str = "Hybrid", top_k: int = 10) -> list[dict]:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Enter a non-empty scientific claim.")
        if method not in {"BM25", "Dense", "Hybrid"}:
            raise ValueError("method must be BM25, Dense, or Hybrid")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        query = _tokens(claim)
        bm_scores = np.asarray(self.bm25.get_scores(query), dtype=float)
        bm_order = np.argsort(-bm_scores)
        query_vec = self.encoder.encode([claim], normalize_embeddings=True)[0]
        dense_scores = self.doc_vectors @ query_vec
        dense_order = np.argsort(-dense_scores)
        if method == "BM25":
            order = bm_order[:top_k]
        elif method == "Dense":
            order = dense_order[:top_k]
        else:
            # Reciprocal-rank fusion combines rankings without mixing incompatible score scales.
            fused = np.zeros(len(self.corpus), dtype=float)
            for ranked in (bm_order, dense_order):
                for rank, idx in enumerate(ranked[:100], start=1):
                    fused[idx] += 1 / (60 + rank)
            order = np.argsort(-fused)[:top_k]
        return [{
            **self.corpus[int(idx)],
            "bm25_score": float(bm_scores[int(idx)]),
            "dense_score": float(dense_scores[int(idx)]),
        } for idx in order]

    def verify(
        self, claim: str, method: str = "Hybrid", top_k: int = 10, threshold: float = 0.55
    ) -> dict:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        docs = self.retrieve(claim, method, top_k)
        pairs, refs = [], []
        for doc in docs:
            for sentence in doc.get("abstract", []):
                sentence = str(sentence).strip()
                if sentence:
                    # NLI cross-encoders expect (premise, hypothesis): evidence sentence, then claim.
                    pairs.append((sentence, claim))
                    refs.append((doc, sentence))
        if not pairs:
            return {
                "verdict": "NOT_ENOUGH_EVIDENCE", "support": 0.0, "contradict": 0.0,
                "evidence": [], "documents": docs,
            }

        probs = np.asarray(self.nli.predict(pairs, apply_softmax=True, show_progress_bar=False))
        ent_i, con_i = self.label_ids["entailment"], self.label_ids["contradiction"]
        scored = []
        for (doc, sentence), row in zip(refs, probs):
            scored.append({
                "doc_id": str(doc["doc_id"]), "title": doc.get("title", "Untitled"),
                "sentence": sentence, "entailment": float(row[ent_i]),
                "contradiction": float(row[con_i]),
            })
        support = max((item["entailment"] for item in scored), default=0.0)
        contradict = max((item["contradiction"] for item in scored), default=0.0)
        verdict = verdict_for_scores(support, contradict, threshold)
        evidence = sorted(
            scored, key=lambda item: max(item["entailment"], item["contradiction"]), reverse=True
        )[:3]
        return {
            "verdict": verdict, "support": support, "contradict": contradict,
            "evidence": evidence, "documents": docs,
        }
