"""RAGAS-style metrics, hand-rolled with an LLM judge (the cheap judge model).

- context_precision: fraction of retrieved chunks relevant to the question
  (did retrieval waste the context window?).
- context_recall:    fraction of ground-truth statements attributable to the
  retrieved chunks (did retrieval find what was needed?).
- faithfulness:      fraction of answer claims supported by the retrieved
  chunks (supported=1, partially=0.5, unsupported=0).
- answer_relevance:  judge score in [0,1] for how directly the answer
  addresses the question.
"""

import asyncio

from app.agent.llm import complete_json
from app.config import get_settings

_CONCURRENCY = 4

_CTX_PRECISION_SYSTEM = """\
Judge whether the passage is relevant to answering the question (contains
information a good answer would use). Return ONLY JSON: {"relevant": true|false}"""

_STATEMENT_SPLIT_SYSTEM = """\
Split the reference answer into atomic factual statements.
Return ONLY JSON: {"statements": ["...", ...]}"""

_CTX_RECALL_SYSTEM = """\
Judge whether the statement can be attributed to (is stated or directly implied
by) the retrieved passages. Return ONLY JSON: {"attributable": true|false}"""

_FAITH_EXTRACT_SYSTEM = """\
Extract the atomic factual claims from the answer. Skip meta-statements about
the evidence itself. Return ONLY JSON: {"claims": ["...", ...]}"""

_FAITH_JUDGE_SYSTEM = """\
Judge whether the claim is supported by the passages. "supported" = stated or a
trivial paraphrase; "partially_supported" = gist present but details altered;
"unsupported" = absent or contradicted.
Return ONLY JSON: {"verdict": "supported"|"partially_supported"|"unsupported"}"""

_ANSWER_RELEVANCE_SYSTEM = """\
Score how directly and completely the answer addresses the question, ignoring
whether it is factually correct. 1.0 = fully on-point; 0.5 = partial or padded
with off-topic material; 0.0 = does not address the question.
Return ONLY JSON: {"score": <float between 0 and 1>}"""


def _passages_block(contexts: list[str], max_chars: int = 1200) -> str:
    return "\n\n".join(f"[{i}] {c[:max_chars]}" for i, c in enumerate(contexts, 1))


async def _judge(system: str, prompt: str) -> dict:
    return await complete_json(
        prompt, system=system, model=get_settings().judge_model, max_tokens=400
    )


async def context_precision(question: str, contexts: list[str]) -> float:
    if not contexts:
        return 0.0
    sem = asyncio.Semaphore(_CONCURRENCY)

    async def one(ctx: str) -> float:
        async with sem:
            try:
                data = await _judge(
                    _CTX_PRECISION_SYSTEM,
                    f"Question: {question}\n\nPassage:\n{ctx[:1500]}",
                )
                return 1.0 if data.get("relevant") else 0.0
            except Exception:
                return 0.0

    scores = await asyncio.gather(*(one(c) for c in contexts))
    return sum(scores) / len(scores)


async def context_recall(question: str, ground_truth: str, contexts: list[str]) -> float:
    if not contexts:
        return 0.0
    data = await _judge(
        _STATEMENT_SPLIT_SYSTEM, f"Question: {question}\n\nReference answer:\n{ground_truth}"
    )
    statements = [s for s in data.get("statements", []) if isinstance(s, str) and s.strip()]
    if not statements:
        return 1.0
    passages = _passages_block(contexts)
    sem = asyncio.Semaphore(_CONCURRENCY)

    async def one(statement: str) -> float:
        async with sem:
            try:
                d = await _judge(
                    _CTX_RECALL_SYSTEM,
                    f"Statement: {statement}\n\nRetrieved passages:\n{passages}",
                )
                return 1.0 if d.get("attributable") else 0.0
            except Exception:
                return 0.0

    scores = await asyncio.gather(*(one(s) for s in statements))
    return sum(scores) / len(scores)


async def faithfulness(answer: str, contexts: list[str]) -> float:
    if not contexts:
        return 0.0
    data = await _judge(_FAITH_EXTRACT_SYSTEM, f"Answer:\n{answer}")
    claims = [c for c in data.get("claims", []) if isinstance(c, str) and c.strip()]
    if not claims:
        return 1.0
    passages = _passages_block(contexts)
    verdict_score = {"supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0}
    sem = asyncio.Semaphore(_CONCURRENCY)

    async def one(claim: str) -> float:
        async with sem:
            try:
                d = await _judge(
                    _FAITH_JUDGE_SYSTEM, f"Claim: {claim}\n\nPassages:\n{passages}"
                )
                return verdict_score.get(d.get("verdict", ""), 0.0)
            except Exception:
                return 0.0

    scores = await asyncio.gather(*(one(c) for c in claims))
    return sum(scores) / len(scores)


async def answer_relevance(question: str, answer: str) -> float:
    try:
        data = await _judge(
            _ANSWER_RELEVANCE_SYSTEM, f"Question: {question}\n\nAnswer:\n{answer}"
        )
        return max(0.0, min(1.0, float(data.get("score", 0.0))))
    except Exception:
        return 0.0
