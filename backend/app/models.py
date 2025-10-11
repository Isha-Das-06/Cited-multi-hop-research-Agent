"""Shared data shapes used across retrieval, the agent loop, and the API."""

from dataclasses import dataclass, field
from datetime import datetime

from pydantic import BaseModel, Field


@dataclass
class RawDocument:
    """A document as produced by an ingestion source, before chunking/embedding."""

    id: str
    source: str
    title: str
    text: str
    url: str | None = None
    published_at: datetime | None = None
    metadata: dict = field(default_factory=dict)


class RetrievedChunk(BaseModel):
    id: int
    document_id: str
    chunk_index: int
    text: str
    title: str
    url: str | None = None
    score: float = 0.0
    retrieval_source: str = ""  # "lexical" | "dense" | "fused+reranked"

    def payload(self, max_chars: int | None = None) -> dict:
        """JSON-safe dict for SSE events / API responses."""
        text = self.text if max_chars is None else self.text[:max_chars]
        return {
            "id": self.id,
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "text": text,
            "title": self.title,
            "url": self.url,
            "score": round(self.score, 4),
            "retrieval_source": self.retrieval_source,
        }


class ResearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
