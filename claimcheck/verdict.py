"""Turn sentence-level NLI scores into one claim-level verdict."""
from __future__ import annotations

VERDICTS = ("SUPPORTS", "CONTRADICTS", "MIXED_EVIDENCE", "NOT_ENOUGH_EVIDENCE")
MIXED_MARGIN = 0.12


def verdict_for_scores(support: float, contradict: float, threshold: float) -> str:
    """Map the strongest support and contradiction scores to a verdict, abstaining below threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if max(support, contradict) < threshold:
        return "NOT_ENOUGH_EVIDENCE"
    if min(support, contradict) >= threshold and abs(support - contradict) < MIXED_MARGIN:
        return "MIXED_EVIDENCE"
    return "SUPPORTS" if support > contradict else "CONTRADICTS"


def strongest_scores(sentences: list[dict], min_similarity: float = 0.0) -> tuple[float, float]:
    """Take the best support and contradiction, ignoring sentences that are off the claim's topic."""
    relevant = [item for item in sentences if item["similarity"] >= min_similarity]
    support = max((item["entailment"] for item in relevant), default=0.0)
    contradict = max((item["contradiction"] for item in relevant), default=0.0)
    return support, contradict
