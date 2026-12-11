"""CR / RR evaluation (Cortex's two objectives) and answer scoring."""

from __future__ import annotations

import re
from typing import List, Tuple


def normalize(text: str) -> str:
    """Lowercase, strip punctuation and whitespace, for exact-match scoring."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match(pred: str, ref: str) -> bool:
    return normalize(pred) == normalize(ref)


def score_qa(model_answer_fn, qa_pairs: List[Tuple[str, str]]) -> float:
    """Accuracy over (question, reference) pairs using `model_answer_fn(q) -> str`."""
    if not qa_pairs:
        return 0.0
    hits = sum(1 for q, a in qa_pairs if exact_match(model_answer_fn(q), a))
    return hits / len(qa_pairs)


def context_gap(
    perf_with_context: float, perf_without_context: float
) -> float:
    """Cortex eq.(2): how much the context actually helps. Can be <= 0."""
    return perf_with_context - perf_without_context


def consolidation_rate(
    perf_before: float,        # perf of M0 without context
    perf_with_context: float,  # perf of M0 with context (the gain reference)
    perf_after: float,         # perf of M' without context
) -> float:
    """Cortex eq.(3) CR: fraction of the context-induced gain recovered after
    consolidation. Clamped at 0 when the gap is non-positive (undefined)."""
    gap = context_gap(perf_with_context, perf_before)
    if gap <= 0:
        return 0.0
    return (perf_after - perf_before) / gap


def retention_rate(perf_before: float, perf_after: float) -> float:
    """Cortex eq.(3) RR: fraction of original (non-target) performance retained.
    Clamped at 0 when the reference is non-positive (undefined)."""
    if perf_before <= 0:
        return 0.0
    return perf_after / perf_before
