"""Lightweight BM25 retrieval over chunks (no model download needed)."""
from __future__ import annotations

import math
import re
from collections import Counter

from .text import STOPWORDS

_TOK = re.compile(r"[A-Za-z][A-Za-z0-9\-']+")


def tokenize(s: str) -> list[str]:
    return [t for t in (w.lower() for w in _TOK.findall(s)) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = (sum(map(len, self.toks)) / len(self.toks)) if self.toks else 0.0
        df: Counter = Counter()
        for t in self.toks:
            df.update(set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, toks in zip(self.tf, self.toks):
            s = 0.0
            for w in set(q):
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(toks) / (self.avg or 1)))
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[int]:
        sc = self.scores(query)
        return sorted(range(len(sc)), key=lambda i: (-sc[i], i))[:k]


def retrieve(chunks: list[str], queries: list[str], k: int = 3, always_first: bool = True) -> list[int]:
    """Indices (in document order) of chunks to use as evidence.

    Metadata (title, authors, abstract) lives at the start of documents, so chunk 0
    is always included by default; the remaining slots are the top-k BM25 hits per query.
    """
    if not chunks:
        return []
    bm = BM25(chunks)
    chosen: set[int] = {0} if always_first else set()
    for q in queries:
        chosen.update(bm.top(q, k))
    return sorted(chosen)
