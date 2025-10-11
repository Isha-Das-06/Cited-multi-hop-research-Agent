"""Local embedding via sentence-transformers (bge-small-en-v1.5, 384-dim).

Embeddings are L2-normalized so cosine distance in pgvector is exact.
Encoding is CPU-bound and runs in a worker thread off the event loop.
"""

import asyncio

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import get_settings

# bge models are trained with an instruction prefix on the *query* side only.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(get_settings().embedding_model)
    return _model


def _encode_sync(texts: list[str]) -> np.ndarray:
    model = _get_model()
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


async def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed passages (documents/chunks) — no prefix."""
    return await asyncio.to_thread(_encode_sync, texts)


async def embed_query(text: str) -> np.ndarray:
    """Embed a search query — with the bge query instruction prefix."""
    vecs = await asyncio.to_thread(_encode_sync, [_BGE_QUERY_PREFIX + text])
    return vecs[0]
