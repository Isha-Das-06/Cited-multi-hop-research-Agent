"""Background ingestion schedule (APScheduler on the FastAPI event loop).

Runs one arXiv cycle at startup (so a fresh deployment has a corpus within
seconds) and then every `ingest_interval_minutes`. Disable with
INGEST_ENABLED=false — the eval harness and CI do this and seed a fixture
corpus instead.
"""

import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from ..config import get_settings
from .pipeline import run_arxiv_cycle

logger = logging.getLogger(__name__)

_scheduler: AsyncIOScheduler | None = None


async def _safe_cycle() -> None:
    try:
        await run_arxiv_cycle()
    except Exception:
        logger.exception("scheduled ingest cycle failed")


def start_scheduler() -> None:
    global _scheduler
    settings = get_settings()
    if not settings.ingest_enabled or _scheduler is not None:
        return
    _scheduler = AsyncIOScheduler()
    # interval trigger: first scheduled run is one interval after startup;
    # the bootstrap job below covers the immediate first cycle
    _scheduler.add_job(
        _safe_cycle,
        trigger="interval",
        minutes=settings.ingest_interval_minutes,
        id="arxiv_ingest",
        max_instances=1,
        coalesce=True,
    )
    _scheduler.start()
    # kick off an immediate first cycle without blocking startup
    _scheduler.add_job(_safe_cycle, id="arxiv_ingest_bootstrap", max_instances=1)
    logger.info(
        "ingestion scheduler started (every %d min)", settings.ingest_interval_minutes
    )


def stop_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None
