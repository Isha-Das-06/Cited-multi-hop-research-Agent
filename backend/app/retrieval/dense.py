"""Dense retrieval via pgvector cosine distance over normalized bge embeddings."""

import numpy as np

from ..db import get_pool
from ..ingest.embeddings import embed_query
from ..models import RetrievedChunk

_SQL = """
SELECT c.id, c.document_id, c.chunk_index, c.text, d.title, d.url,
       1 - (c.embedding <=> $1) AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id
ORDER BY c.embedding <=> $1
LIMIT $2
"""


async def dense_search(query: str, k: int) -> list[RetrievedChunk]:
    qvec = await embed_query(query)
    pool = await get_pool()
    rows = await pool.fetch(_SQL, np.asarray(qvec), k)
    return [
        RetrievedChunk(
            id=r["id"],
            document_id=r["document_id"],
            chunk_index=r["chunk_index"],
            text=r["text"],
            title=r["title"],
            url=r["url"],
            score=float(r["score"]),
            retrieval_source="dense",
        )
        for r in rows
    ]
