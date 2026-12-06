"""RAG index over the candidate's resume and the job description.

Chunks are embedded at upload time and persisted in `document_chunks` so the
index survives restarts. Retrieval is cosine similarity over vectors produced
by the configured embeddings backend (provider embeddings or local fallback).
"""

from __future__ import annotations

import logging

import numpy as np
from sqlalchemy.orm import Session as DbSession

from app.llm import get_embedding_backend
from app.models import DocumentChunk

logger = logging.getLogger(__name__)


def chunk_text(text: str, size: int = 1400, overlap: int = 220) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/sentence cuts."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + size)
        if end < n:
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(". "))
            if cut > size * 0.45:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)


def format_context(results: list[dict], max_chars: int = 4000) -> str:
    """Render retrieved passages for inclusion in an LLM prompt."""
    if not results:
        return "(no matching context found)"
    lines: list[str] = []
    for r in results:
        label = "Resume" if r["source"] == "resume" else "Job Description"
        lines.append(f"[{label} | score {r['score']:.2f}]\n{r['content']}")
    out = "\n\n---\n\n".join(lines)
    return out[:max_chars]


class RAGIndex:
    """In-memory vector index backed by persisted DocumentChunk rows."""

    def __init__(self, embedder=None) -> None:
        self.embedder = embedder or get_embedding_backend()
        self._items: list[tuple[str, str, np.ndarray]] = []  # (source, content, vec)

    @classmethod
    def build_and_save(
        cls,
        session_id: str,
        db: DbSession,
        resume_text: str,
        jd_text: str,
        replace: bool = True,
    ) -> "RAGIndex":
        """Chunk + embed both documents and persist them."""
        index = cls()
        if replace:
            db.query(DocumentChunk).filter_by(session_id=session_id).delete()

        payload: list[tuple[str, str]] = []
        for source, text in (("resume", resume_text), ("job_description", jd_text)):
            for i, chunk in enumerate(chunk_text(text)):
                payload.append((f"{source}::{i}", chunk))

        if not payload:
            db.flush()
            return index

        texts = [c for _, c in payload]
        try:
            vectors = index.embedder.embed_documents(texts)
        except Exception as exc:  # noqa: BLE001 - bad/quota'd key, no embeddings
            logger.warning(
                "Provider embeddings failed (%s); using local hashing embedder",
                exc,
            )
            from app.services.hash_embeddings import HashingEmbeddings

            index.embedder = HashingEmbeddings()
            vectors = index.embedder.embed_documents(texts)
        for (key, content), vec in zip(payload, vectors):
            source, idx = key.split("::", 1)
            row = DocumentChunk(
                session_id=session_id,
                source=source,
                chunk_index=int(idx),
                content=content,
                embedding=[float(x) for x in vec],
            )
            db.add(row)
            index._items.append((source, content, np.array(vec, dtype=float)))
        db.flush()
        return index

    @classmethod
    def load(cls, session_id: str, db: DbSession) -> "RAGIndex":
        index = cls()
        rows = (
            db.query(DocumentChunk)
            .filter_by(session_id=session_id)
            .order_by(DocumentChunk.source, DocumentChunk.chunk_index)
            .all()
        )
        for row in rows:
            vec = np.array(row.embedding or [], dtype=float)
            if vec.size:
                index._items.append((row.source, row.content, vec))
        return index

    def retrieve(
        self, query: str, k: int = 5, source: str | None = None
    ) -> list[dict]:
        """Top-k cosine-similarity passages, optionally filtered by source."""
        if not self._items:
            return []
        q = np.array(self.embedder.embed_query(query or ""), dtype=float)
        # If the index was built with a different embedding backend (e.g. the
        # provider failed at upload and we fell back to local hashing), re-embed
        # the query with a dimension-compatible local embedder instead of
        # returning nothing.
        if any(vec.shape != q.shape for _, _, vec in self._items):
            from app.services.hash_embeddings import HashingEmbeddings

            dim = int(self._items[0][2].shape[0])
            q = np.array(HashingEmbeddings(dim=dim).embed_query(query or ""), dtype=float)
        scored: list[tuple[float, str, str]] = []
        for src, content, vec in self._items:
            if source and source != "all" and src != source:
                continue
            if vec.shape != q.shape:
                continue  # embedding backend changed; skip incompatible vectors
            scored.append((cosine(q, vec), src, content))
        scored.sort(key=lambda t: t[0], reverse=True)
        top = scored[:k]
        return [
            {"score": round(sc, 4), "source": src, "content": content}
            for sc, src, content in top
        ]
