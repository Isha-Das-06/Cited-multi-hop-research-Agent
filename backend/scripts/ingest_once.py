"""Run one ingest cycle from the CLI.

Usage (from backend/):
    python -m scripts.ingest_once                              # live arXiv pull
    python -m scripts.ingest_once --fixture evals/fixtures/corpus.jsonl
"""

import argparse
import asyncio

from app.db import apply_schema, close_pool
from app.ingest.pipeline import ingest_from_jsonl, run_arxiv_cycle


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", help="seed from a JSONL fixture instead of arXiv")
    args = parser.parse_args()

    await apply_schema()
    if args.fixture:
        stats = await ingest_from_jsonl(args.fixture)
    else:
        stats = await run_arxiv_cycle()
    print(stats)
    await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
