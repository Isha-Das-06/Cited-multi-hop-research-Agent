"""Ingestion pipeline: RawDocument -> raw archive -> chunk -> embed -> upsert.

Idempotent by content hash: a document whose sha256 is unchanged is skipped;
a changed document has its chunks replaced atomically in one transaction.
Every cycle is recorded in ingest_runs for observability.
"""

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..config import get_settings
from ..db import get_pool
from ..models import RawDocument
from .arxiv_source import fetch_recent
from .chunking import chunk_text
from .embeddings import embed_texts

logger = logging.getLogger(__name__)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _archive_raw(doc: RawDocument) -> None:
    """Persist the raw payload to the archive directory (a mounted volume in
    Docker; point it at an object-storage mount in production)."""
    raw_dir = Path(get_settings().raw_docs_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", doc.id) + ".json"
    payload = {
        "id": doc.id,
        "source": doc.source,
        "title": doc.title,
        "url": doc.url,
        "published_at": doc.published_at.isoformat() if doc.published_at else None,
        "metadata": doc.metadata,
        "text": doc.text,
    }
    (raw_dir / safe_name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


async def ingest_documents(docs: list[RawDocument], source: str) -> dict:
    """Upsert a batch of documents. Returns cycle stats."""
    pool = await get_pool()
    run_id = await pool.fetchval(
        "INSERT INTO ingest_runs (source, docs_seen) VALUES ($1, $2) RETURNING id",
        source,
        len(docs),
    )

    docs_upserted = 0
    chunks_written = 0
    try:
        for doc in docs:
            content_hash = _content_hash(doc.text)
            existing = await pool.fetchval(
                "SELECT content_hash FROM documents WHERE id = $1", doc.id
            )
            if existing == content_hash:
                continue  # unchanged since last cycle

            _archive_raw(doc)
            chunks = chunk_text(doc.text)
            if not chunks:
                continue
            embeddings = await embed_texts(chunks)

            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        """
                        INSERT INTO documents (id, source, title, url, published_at, fetched_at, content_hash, metadata)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                        ON CONFLICT (id) DO UPDATE SET
                            title = EXCLUDED.title,
                            url = EXCLUDED.url,
                            published_at = EXCLUDED.published_at,
                            fetched_at = EXCLUDED.fetched_at,
                            content_hash = EXCLUDED.content_hash,
                            metadata = EXCLUDED.metadata
                        """,
                        doc.id,
                        doc.source,
                        doc.title,
                        doc.url,
                        doc.published_at,
                        datetime.now(timezone.utc),
                        content_hash,
                        json.dumps(doc.metadata),
                    )
                    await conn.execute("DELETE FROM chunks WHERE document_id = $1", doc.id)
                    await conn.executemany(
                        "INSERT INTO chunks (document_id, chunk_index, text, embedding) VALUES ($1, $2, $3, $4)",
                        [
                            (doc.id, i, text, np.asarray(vec))
                            for i, (text, vec) in enumerate(zip(chunks, embeddings))
                        ],
                    )
            docs_upserted += 1
            chunks_written += len(chunks)

        await pool.execute(
            """
            UPDATE ingest_runs
            SET finished_at = now(), docs_upserted = $2, chunks_written = $3, status = 'succeeded'
            WHERE id = $1
            """,
            run_id,
            docs_upserted,
            chunks_written,
        )
    except Exception as exc:
        await pool.execute(
            "UPDATE ingest_runs SET finished_at = now(), status = 'failed', error = $2 WHERE id = $1",
            run_id,
            str(exc)[:2000],
        )
        raise

    stats = {
        "run_id": run_id,
        "docs_seen": len(docs),
        "docs_upserted": docs_upserted,
        "chunks_written": chunks_written,
    }
    logger.info("ingest cycle finished: %s", stats)
    return stats


async def run_arxiv_cycle() -> dict:
    """One scheduled cycle against the live arXiv API."""
    docs = await fetch_recent()
    return await ingest_documents(docs, source="arxiv")


async def ingest_from_jsonl(path: str) -> dict:
    """Seed the corpus from a JSONL fixture (used by the eval harness / CI).

    Each line: {"id", "title", "text", "url"?, "published_at"?, "metadata"?}
    """
    docs: list[RawDocument] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        published = (
            datetime.fromisoformat(rec["published_at"]) if rec.get("published_at") else None
        )
        docs.append(
            RawDocument(
                id=rec["id"],
                source=rec.get("source", "fixture"),
                title=rec["title"],
                text=rec["text"],
                url=rec.get("url"),
                published_at=published,
                metadata=rec.get("metadata", {}),
            )
        )
    return await ingest_documents(docs, source="fixture")
