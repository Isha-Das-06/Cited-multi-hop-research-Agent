"""Hybrid retrieval orchestrator: lexical + dense in parallel, RRF fusion,
then cross-encoder reranking. This is the single retrieval entry point used
by the agent loop and the eval harness."""

import asyncio

from ..config import get_settings
from ..models import RetrievedChunk
from .dense import dense_search
from .fusion import reciprocal_rank_fusion
from .lexical import lexical_search
from .rerank import rerank


async def hybrid_retrieve(query: str, top_n: int | None = None) -> tuple[list[RetrievedChunk], dict]:
    """Returns (top chunks, stage-by-stage stats for the trace viewer)."""
    settings = get_settings()
    top_n = top_n or settings.rerank_top_n

    lexical, dense = await asyncio.gather(
        lexical_search(query, settings.retrieval_k_lexical),
        dense_search(query, settings.retrieval_k_dense),
    )
    fused = reciprocal_rank_fusion([lexical, dense], k=settings.rrf_k)
    reranked = await rerank(query, fused, top_n)

    stats = {
        "lexical_candidates": len(lexical),
        "dense_candidates": len(dense),
        "fused_candidates": len(fused),
        "returned": len(reranked),
    }
    return reranked, stats
