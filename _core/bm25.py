"""Lightweight pure-Python Okapi BM25 ranking over text documents."""

from __future__ import annotations

import math
import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric/identifier tokenization suitable for math & Lean text."""
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


def bm25_scores(
    query: str,
    docs: list[list[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute Okapi BM25 scores for ``query`` over pre-tokenized ``docs``."""
    if not docs:
        return []
    q_terms = tokenize(query)
    if not q_terms:
        return [0.0] * len(docs)

    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / n_docs if n_docs else 0.0
    if avgdl == 0.0:
        return [0.0] * n_docs

    df: dict[str, int] = {}
    term_freqs: list[dict[str, int]] = []
    for doc in docs:
        tf: dict[str, int] = {}
        for tok in doc:
            tf[tok] = tf.get(tok, 0) + 1
        term_freqs.append(tf)
        for tok in tf:
            df[tok] = df.get(tok, 0) + 1

    scores: list[float] = []
    for doc, tf in zip(docs, term_freqs, strict=True):
        dl = len(doc)
        score = 0.0
        for q in q_terms:
            f = tf.get(q, 0)
            if f == 0:
                continue
            n_q = df.get(q, 0)
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (f * (k1 + 1.0)) / denom
        scores.append(score)
    return scores
