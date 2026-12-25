"""Lightweight pure-Python Okapi BM25 ranking and inverted index over text documents."""

from __future__ import annotations

import math
import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric/identifier tokenization suitable for math & Lean text."""
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


def count_terms(tokens: list[str]) -> tuple[int, dict[str, int]]:
    """Return ``(doc_len, term_frequencies)`` for a tokenized document."""
    tf: dict[str, int] = {}
    for tok in tokens:
        tf[tok] = tf.get(tok, 0) + 1
    return len(tokens), tf


class BM25Index:
    """Inverted-postings Okapi BM25 index for sub-millisecond queries on 5,000+ docs."""

    __slots__ = ("doc_lens", "n_docs", "postings", "total_dl")

    def __init__(self) -> None:
        self.doc_lens: list[int] = []
        self.total_dl: int = 0
        self.n_docs: int = 0
        self.postings: dict[str, list[tuple[int, int]]] = {}

    def add_counted(self, dl: int, tf: dict[str, int]) -> None:
        """Append one pre-counted document ``(dl, tf)`` at index ``self.n_docs``."""
        doc_idx = self.n_docs
        self.n_docs += 1
        self.doc_lens.append(dl)
        self.total_dl += dl
        postings = self.postings
        for tok, freq in tf.items():
            bucket = postings.get(tok)
            if bucket is None:
                postings[tok] = [(doc_idx, freq)]
            else:
                bucket.append((doc_idx, freq))

    @classmethod
    def from_docs(cls, docs: list[list[str]]) -> BM25Index:
        index = cls()
        for doc in docs:
            dl, tf = count_terms(doc)
            index.add_counted(dl, tf)
        return index

    def score_all(
        self,
        query: str,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[float]:
        """Compute Okapi BM25 scores across all indexed documents."""
        n_docs = self.n_docs
        if n_docs == 0:
            return []
        q_terms = tokenize(query)
        if not q_terms or self.total_dl == 0:
            return [0.0] * n_docs

        avgdl = self.total_dl / n_docs
        scores = [0.0] * n_docs
        doc_lens = self.doc_lens
        postings = self.postings
        k1_plus_1 = k1 + 1.0
        k1_base = k1 * (1.0 - b)
        k1_b_over_avgdl = k1 * b / avgdl

        for q in q_terms:
            plist = postings.get(q)
            if not plist:
                continue
            n_q = len(plist)
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            idf_num = idf * k1_plus_1
            for doc_idx, f in plist:
                denom = f + k1_base + k1_b_over_avgdl * doc_lens[doc_idx]
                scores[doc_idx] += idf_num * f / denom
        return scores

    def top_k(
        self,
        query: str,
        *,
        limit: int = 10,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[tuple[int, float]]:
        """Return ``(doc_idx, score)`` pairs with ``score > 0``, sorted descending."""
        n_docs = self.n_docs
        if n_docs == 0 or self.total_dl == 0:
            return []
        q_terms = tokenize(query)
        if not q_terms:
            return []

        avgdl = self.total_dl / n_docs
        acc: dict[int, float] = {}
        doc_lens = self.doc_lens
        postings = self.postings
        k1_plus_1 = k1 + 1.0
        k1_base = k1 * (1.0 - b)
        k1_b_over_avgdl = k1 * b / avgdl

        for q in q_terms:
            plist = postings.get(q)
            if not plist:
                continue
            n_q = len(plist)
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            idf_num = idf * k1_plus_1
            for doc_idx, f in plist:
                denom = f + k1_base + k1_b_over_avgdl * doc_lens[doc_idx]
                acc[doc_idx] = acc.get(doc_idx, 0.0) + idf_num * f / denom

        positive = [(idx, sc) for idx, sc in acc.items() if sc > 0.0]
        positive.sort(key=lambda pair: (-pair[1], pair[0]))
        return positive[: max(1, limit)]


def bm25_scores(
    query: str,
    docs: list[list[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute Okapi BM25 scores for ``query`` over pre-tokenized ``docs``."""
    return BM25Index.from_docs(docs).score_all(query, k1=k1, b=b)
