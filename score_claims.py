"""Run the models once over labeled claims and save raw scores for evaluate.py.

This is the slow step. Keeping it separate lets thresholds and metrics change without rerunning models.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from claimcheck import ClaimChecker, load_claims, load_corpus
from claimcheck.retrieval import METHODS

NLI_DEPTH = 10
RANKING_DEPTH = 20


def score_claim(checker: ClaimChecker, docs_by_id: dict[str, dict], row: dict) -> dict:
    rankings = {
        method: [doc["doc_id"] for doc in checker.retriever.rank(row["claim"], method, RANKING_DEPTH)]
        for method in METHODS
    }
    # Gold abstracts are scored too, so evaluate.py can separate retrieval errors from NLI errors.
    gold = {doc_id: entries[0]["label"] for doc_id, entries in row["evidence"].items()}
    needed = {doc_id for ranking in rankings.values() for doc_id in ranking[:NLI_DEPTH]} | gold.keys()
    sentences = checker.score_sentences(row["claim"], [docs_by_id[doc_id] for doc_id in sorted(needed)])
    return {
        "id": row["id"],
        "gold": gold,
        "rankings": rankings,
        "sentences": [{
            "doc_id": item["doc_id"],
            "sentence_index": item["sentence_index"],
            "similarity": round(item["similarity"], 4),
            "entailment": round(item["entailment"], 4),
            "contradiction": round(item["contradiction"], 4),
        } for item in sentences],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "dev"])
    parser.add_argument("--limit", type=int, help="Score only the first N claims.")
    args = parser.parse_args()

    corpus = load_corpus()
    claims = load_claims(args.split)[:args.limit]
    checker = ClaimChecker(corpus)
    docs_by_id = {doc["doc_id"]: doc for doc in corpus}

    path = Path("reports") / f"scores_{args.split}.jsonl.gz"
    path.parent.mkdir(exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for number, row in enumerate(claims, start=1):
            out.write(json.dumps(score_claim(checker, docs_by_id, row)) + "\n")
            if number % 20 == 0 or number == len(claims):
                print(f"{number}/{len(claims)} claims scored", flush=True)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
