"""Cross-encoder reranking. The bi-encoder/BM25 stages optimize recall; this
stage reads the full (query, passage) pair jointly and optimizes precision.

Model inference is CPU-bound, so it runs in a worker thread to keep the
event loop responsive while tokens stream to other clients.
"""

import asyncio

from sentence_transformers import CrossEncoder

from ..config import get_settings
from ..models import RetrievedChunk

_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(get_settings().reranker_model)
    return _model


def _rerank_sync(query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
    model = _get_model()
    scores = model.predict([(query, c.text) for c in chunks], show_progress_bar=False)
    scored = sorted(zip(chunks, scores), key=lambda pair: float(pair[1]), reverse=True)
    out: list[RetrievedChunk] = []
    for chunk, score in scored[:top_n]:
        c = chunk.model_copy()
        c.score = float(score)
        c.retrieval_source = "fused+reranked"
        out.append(c)
    return out


async def rerank(query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
    if not chunks:
        return []
    return await asyncio.to_thread(_rerank_sync, query, chunks, top_n)
