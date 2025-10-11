"""Lexical (BM25-style) retrieval via Postgres full-text search.

Uses `websearch_to_tsquery` so free-form user queries never raise syntax
errors, and `ts_rank_cd` (cover-density ranking) for scoring.
"""

from ..db import get_pool
from ..models import RetrievedChunk

_SQL = """
SELECT c.id, c.document_id, c.chunk_index, c.text, d.title, d.url,
       ts_rank_cd(c.tsv, websearch_to_tsquery('english', $1)) AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.tsv @@ websearch_to_tsquery('english', $1)
ORDER BY score DESC
LIMIT $2
"""


async def lexical_search(query: str, k: int) -> list[RetrievedChunk]:
    pool = await get_pool()
    rows = await pool.fetch(_SQL, query, k)
    return [
        RetrievedChunk(
            id=r["id"],
            document_id=r["document_id"],
            chunk_index=r["chunk_index"],
            text=r["text"],
            title=r["title"],
            url=r["url"],
            score=float(r["score"]),
            retrieval_source="lexical",
        )
        for r in rows
    ]
