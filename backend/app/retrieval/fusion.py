"""Reciprocal Rank Fusion (Cormack et al., 2009).

RRF(d) = sum over rankings r of 1 / (k + rank_r(d)), rank starting at 1.
Rank-based fusion sidesteps the incomparable-score problem between
ts_rank_cd (unbounded) and cosine similarity ([0, 1]).
"""

from ..models import RetrievedChunk


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]], k: int = 60
) -> list[RetrievedChunk]:
    scores: dict[int, float] = {}
    best: dict[int, RetrievedChunk] = {}
    sources: dict[int, set[str]] = {}

    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
            best.setdefault(chunk.id, chunk)
            sources.setdefault(chunk.id, set()).add(chunk.retrieval_source)

    fused: list[RetrievedChunk] = []
    for chunk_id, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        chunk = best[chunk_id].model_copy()
        chunk.score = score
        chunk.retrieval_source = "+".join(sorted(sources[chunk_id]))
        fused.append(chunk)
    return fused
