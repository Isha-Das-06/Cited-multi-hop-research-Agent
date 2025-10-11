"""FastAPI application: SSE research endpoint, corpus stats, manual ingest
trigger, health check. Schema is applied and the ingestion scheduler started
in the lifespan hook."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .agent.loop import run_research
from .config import get_settings
from .db import apply_schema, close_pool, get_pool
from .ingest.pipeline import run_arxiv_cycle
from .ingest.scheduler import start_scheduler, stop_scheduler
from .models import ResearchRequest
from .sse import format_sse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await apply_schema()
    await get_pool()
    start_scheduler()
    yield
    stop_scheduler()
    await close_pool()


app = FastAPI(title="Grounded Research Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict:
    pool = await get_pool()
    await pool.fetchval("SELECT 1")
    return {"status": "ok"}


@app.get("/api/corpus/stats")
async def corpus_stats() -> dict:
    pool = await get_pool()
    docs = await pool.fetchval("SELECT count(*) FROM documents")
    chunks = await pool.fetchval("SELECT count(*) FROM chunks")
    last_run = await pool.fetchrow(
        "SELECT started_at, finished_at, status, docs_upserted, chunks_written "
        "FROM ingest_runs ORDER BY id DESC LIMIT 1"
    )
    return {
        "documents": docs,
        "chunks": chunks,
        "last_ingest": dict(last_run) if last_run else None,
    }


@app.post("/api/ingest/run")
async def trigger_ingest() -> dict:
    """Manual ingest trigger (the scheduler also runs cycles automatically)."""
    stats = await run_arxiv_cycle()
    return {"status": "ok", **stats}


@app.post("/api/research")
async def research_endpoint(req: ResearchRequest) -> StreamingResponse:
    async def event_stream():
        try:
            async for event in run_research(req.question):
                yield format_sse(event)
        except Exception as exc:
            logger.exception("research run failed")
            yield format_sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
