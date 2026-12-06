"""Deterministic local embedding fallback (no API key required).

Token + bigram hashing into a fixed-dimension L2-normalised vector. Gives
lexically-flavoured retrieval so the RAG pipeline keeps working offline.
Uses md5 (not builtin hash) so vectors are stable across processes.
"""

from __future__ import annotations

import hashlib
import math
import re

_TOKEN = re.compile(r"[a-z0-9+#.]+")

# Light stopword list to improve signal
_STOP = {
    "the", "and", "for", "with", "you", "your", "are", "will", "our", "we",
    "this", "that", "from", "have", "has", "had", "was", "were", "they",
    "their", "them", "his", "her", "its", "not", "but", "all", "any", "can",
    "who", "what", "when", "how", "why", "into", "than", "then", "also",
    "a", "an", "of", "to", "in", "on", "at", "is", "be", "as", "or", "by",
    "for", "per", "up", "out", "if", "so", "do", "did", "you", "yours",
}


class HashingEmbeddings:
    """LangChain-compatible embeddings backed by feature hashing."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        toks = [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]
        bigrams = [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        return toks + bigrams

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in self._tokens(text or ""):
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        # sublinear tf + L2 normalise
        for i, v in enumerate(vec):
            if v:
                vec[i] = 1.0 + math.log(v)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
