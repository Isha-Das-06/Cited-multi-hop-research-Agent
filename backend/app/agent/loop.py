"""The hand-rolled agentic research loop — an explicit state machine, not a
framework graph.

    DECOMPOSE ──> for each sub-query:
                    RETRIEVE ──> REFLECT ──┬─ sufficient ──> next sub-query
                                           └─ insufficient ─> REFORMULATE ─> RETRIEVE (bounded)
    ──> SYNTHESIZE (streamed) ──> GROUNDEDNESS GATE ──┬─ pass ──> DONE
                                                      ├─ fail, retries left ─> SYNTHESIZE (with failure feedback)
                                                      └─ fail, no retries ──> DONE (flagged not-grounded)

`run_research` is an async generator of trace events; the SSE endpoint
forwards them verbatim and the eval harness consumes the same stream.
Event types: start, decompose, retrieve, reflect, reformulate, sources,
synthesize_start, token, synthesize_complete, grounding, final, error.
"""

import logging
from typing import AsyncIterator

from ..config import get_settings
from ..models import RetrievedChunk
from ..retrieval.retriever import hybrid_retrieve
from . import prompts
from .grounding import check_groundedness
from .llm import complete_json, stream_completion

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE_ANSWER = (
    "**Insufficient evidence.** Retrieval returned no passages relevant to this "
    "question, so no grounded answer can be given from the current corpus."
)

NOT_GROUNDED_WARNING = (
    "> ⚠️ **Groundedness gate failed.** Parts of this answer could not be verified "
    "against the retrieved sources even after retrying. Unverified claims are "
    "listed in the grounding report — treat them as unconfirmed.\n\n"
)


def _ev(event_type: str, **data) -> dict:
    return {"type": event_type, **data}


async def _decompose(question: str) -> list[str]:
    settings = get_settings()
    system = prompts.DECOMPOSE_SYSTEM.replace(
        "{max_subqueries}", str(settings.max_subqueries)
    )
    try:
        data = await complete_json(
            prompts.DECOMPOSE_USER.format(question=question),
            system=system,
            max_tokens=600,
        )
        sub_queries = [
            q.strip()
            for q in data.get("sub_queries", [])
            if isinstance(q, str) and q.strip()
        ][: settings.max_subqueries]
    except Exception:
        logger.exception("decomposition failed, falling back to the raw question")
        sub_queries = []
    return sub_queries or [question]


async def _reflect(sub_query: str, chunks: list[RetrievedChunk]) -> dict:
    if not chunks:
        return {"sufficient": False, "reason": "no passages retrieved", "missing": sub_query}
    try:
        data = await complete_json(
            prompts.REFLECT_USER.format(
                sub_query=sub_query, passages=prompts.format_passages(chunks)
            ),
            system=prompts.REFLECT_SYSTEM,
            max_tokens=400,
        )
        return {
            "sufficient": bool(data.get("sufficient")),
            "reason": str(data.get("reason", "")),
            "missing": str(data.get("missing", "")),
        }
    except Exception as exc:
        logger.exception("reflection failed")
        # fail open: treat as sufficient rather than burning a retrieval round on an LLM error
        return {"sufficient": True, "reason": f"reflection call failed ({exc})", "missing": ""}


async def _reformulate(sub_query: str, tried_query: str, reflection: dict) -> str:
    try:
        data = await complete_json(
            prompts.REFORMULATE_USER.format(
                sub_query=sub_query,
                tried_query=tried_query,
                reason=reflection["reason"],
                missing=reflection["missing"],
            ),
            system=prompts.REFORMULATE_SYSTEM,
            max_tokens=200,
        )
        new_query = str(data.get("query", "")).strip()
        return new_query or sub_query
    except Exception:
        logger.exception("reformulation failed, reusing the sub-query")
        return sub_query


async def run_research(question: str) -> AsyncIterator[dict]:
    settings = get_settings()
    yield _ev("start", question=question)

    # ---- state: DECOMPOSE ----
    sub_queries = await _decompose(question)
    yield _ev("decompose", sub_queries=sub_queries)

    # ---- states: RETRIEVE / REFLECT / REFORMULATE per sub-query ----
    evidence: dict[int, RetrievedChunk] = {}  # chunk id -> chunk, deduped across hops
    for sub_query in sub_queries:
        query = sub_query
        for round_no in range(1, settings.max_retrieval_rounds + 1):
            chunks, stats = await hybrid_retrieve(query)
            yield _ev(
                "retrieve",
                sub_query=sub_query,
                query=query,
                round=round_no,
                stats=stats,
                chunks=[c.payload() for c in chunks],
            )
            for c in chunks:
                if c.id not in evidence or c.score > evidence[c.id].score:
                    evidence[c.id] = c

            reflection = await _reflect(sub_query, chunks)
            yield _ev(
                "reflect",
                sub_query=sub_query,
                round=round_no,
                sufficient=reflection["sufficient"],
                reason=reflection["reason"],
                missing=reflection["missing"],
            )
            if reflection["sufficient"] or round_no == settings.max_retrieval_rounds:
                break

            query = await _reformulate(sub_query, query, reflection)
            yield _ev("reformulate", sub_query=sub_query, new_query=query)

    if not evidence:
        yield _ev(
            "final",
            answer=INSUFFICIENT_EVIDENCE_ANSWER,
            grounded=False,
            groundedness=0.0,
            insufficient_evidence=True,
            sub_queries=sub_queries,
            sources=[],
            grounding={"score": 0.0, "passed": False, "claims": []},
        )
        return

    # ---- assign citation numbers (best rerank score first, capped) ----
    ranked = sorted(evidence.values(), key=lambda c: c.score, reverse=True)
    numbered: dict[int, RetrievedChunk] = {
        n: c for n, c in enumerate(ranked[: settings.max_sources], start=1)
    }
    yield _ev(
        "sources",
        sources=[{"n": n, **c.payload()} for n, c in numbered.items()],
    )

    # ---- states: SYNTHESIZE + GROUNDEDNESS GATE (bounded retry) ----
    answer = ""
    grounding = None
    feedback = ""
    for attempt in range(1, settings.max_synthesis_retries + 2):
        yield _ev("synthesize_start", attempt=attempt)
        parts: list[str] = []
        async for delta in stream_completion(
            prompts.SYNTHESIZE_USER.format(
                question=question,
                sources=prompts.format_sources(numbered),
                feedback=feedback,
            ),
            system=prompts.SYNTHESIZE_SYSTEM,
            max_tokens=2048,
        ):
            parts.append(delta)
            yield _ev("token", text=delta, attempt=attempt)
        answer = "".join(parts).strip()
        yield _ev("synthesize_complete", attempt=attempt, answer=answer)

        grounding = await check_groundedness(answer, numbered)
        yield _ev("grounding", attempt=attempt, **grounding.payload())
        if grounding.passed:
            break
        if attempt <= settings.max_synthesis_retries:
            failed = "\n".join(f"- {c}" for c in grounding.failed_claims())
            feedback = prompts.SYNTHESIZE_RETRY_FEEDBACK.format(failed_claims=failed)

    grounded = grounding is not None and grounding.passed
    if not grounded:
        answer = NOT_GROUNDED_WARNING + answer

    yield _ev(
        "final",
        answer=answer,
        grounded=grounded,
        groundedness=round(grounding.score, 3) if grounding else 0.0,
        insufficient_evidence=False,
        sub_queries=sub_queries,
        sources=[{"n": n, **c.payload()} for n, c in numbered.items()],
        grounding=grounding.payload() if grounding else None,
    )


async def research(question: str) -> dict:
    """Non-streaming convenience wrapper: run the loop to completion and return
    the final event. Used by the eval harness."""
    final: dict = {}
    async for event in run_research(question):
        if event["type"] == "final":
            final = event
    return final
