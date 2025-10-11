"""Live corpus source: the arXiv Atom API.

Pulls the most recently submitted papers in the configured categories.
Each paper becomes one RawDocument whose text is title + abstract; authors
and categories are kept as metadata.
"""

from datetime import datetime, timezone

import feedparser
import httpx

from ..config import get_settings
from ..models import RawDocument

ARXIV_API = "https://export.arxiv.org/api/query"


async def fetch_recent(max_results: int | None = None) -> list[RawDocument]:
    settings = get_settings()
    categories = [c.strip() for c in settings.arxiv_categories.split(",") if c.strip()]
    params = {
        "search_query": " OR ".join(f"cat:{c}" for c in categories),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "start": 0,
        "max_results": max_results or settings.ingest_max_results,
    }
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        resp = await client.get(ARXIV_API, params=params)
        resp.raise_for_status()

    feed = feedparser.parse(resp.text)
    docs: list[RawDocument] = []
    for entry in feed.entries:
        arxiv_id = entry.id.rsplit("/abs/", 1)[-1]
        title = " ".join(entry.title.split())
        abstract = " ".join(entry.summary.split())
        authors = [a.name for a in getattr(entry, "authors", [])]
        published = None
        if getattr(entry, "published_parsed", None):
            published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
        docs.append(
            RawDocument(
                id=f"arxiv:{arxiv_id}",
                source="arxiv",
                title=title,
                text=f"{title}\n\n{abstract}",
                url=entry.link,
                published_at=published,
                metadata={
                    "authors": authors,
                    "categories": [t["term"] for t in getattr(entry, "tags", [])],
                },
            )
        )
    return docs
