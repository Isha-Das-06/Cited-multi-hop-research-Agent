"""The groundedness gate.

Pipeline: extract atomic claims from the drafted answer (with the citation
numbers each claim carries) -> judge every claim against the passages it
cites (LLM-as-judge, cheap model) -> aggregate to a score in [0, 1].

Scoring: supported = 1.0, partially_supported = 0.5, unsupported = 0.0;
the groundedness score is the mean over claims. An answer with no factual
claims (e.g. an honest "insufficient evidence" reply) passes vacuously.
"""

import asyncio
from dataclasses import dataclass, field

from ..config import get_settings
from ..models import RetrievedChunk
from . import prompts
from .llm import complete_json

_VERDICT_SCORE = {"supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0}

_JUDGE_CONCURRENCY = 4


@dataclass
class ClaimResult:
    claim: str
    citations: list[int]
    verdict: str
    reason: str
    score: float


@dataclass
class GroundingResult:
    score: float
    passed: bool
    claims: list[ClaimResult] = field(default_factory=list)

    def payload(self) -> dict:
        return {
            "score": round(self.score, 3),
            "passed": self.passed,
            "threshold": get_settings().groundedness_threshold,
            "claims": [
                {
                    "claim": c.claim,
                    "citations": c.citations,
                    "verdict": c.verdict,
                    "reason": c.reason,
                }
                for c in self.claims
            ],
        }

    def failed_claims(self) -> list[str]:
        return [c.claim for c in self.claims if c.verdict != "supported"]


async def _extract_claims(answer: str) -> list[dict]:
    settings = get_settings()
    data = await complete_json(
        prompts.CLAIM_EXTRACT_USER.format(answer=answer),
        system=prompts.CLAIM_EXTRACT_SYSTEM,
        model=settings.judge_model,
        max_tokens=1500,
    )
    claims = data.get("claims", []) if isinstance(data, dict) else []
    return [c for c in claims if isinstance(c, dict) and c.get("claim")]


async def _judge_claim(
    claim: dict, numbered: dict[int, RetrievedChunk], sem: asyncio.Semaphore
) -> ClaimResult:
    settings = get_settings()
    citations = [n for n in claim.get("citations", []) if isinstance(n, int) and n in numbered]
    # judge against cited passages; an uncited claim is judged against everything
    targets = [numbered[n] for n in citations] if citations else list(numbered.values())
    passages = prompts.format_passages(targets, max_chars=1200)
    async with sem:
        try:
            data = await complete_json(
                prompts.CLAIM_JUDGE_USER.format(claim=claim["claim"], passages=passages),
                system=prompts.CLAIM_JUDGE_SYSTEM,
                model=settings.judge_model,
                max_tokens=300,
            )
            verdict = data.get("verdict", "unsupported")
            reason = data.get("reason", "")
        except Exception as exc:
            verdict, reason = "unsupported", f"judge call failed: {exc}"
    if verdict not in _VERDICT_SCORE:
        verdict = "unsupported"
    return ClaimResult(
        claim=claim["claim"],
        citations=citations,
        verdict=verdict,
        reason=reason,
        score=_VERDICT_SCORE[verdict],
    )


async def check_groundedness(
    answer: str, numbered: dict[int, RetrievedChunk]
) -> GroundingResult:
    settings = get_settings()
    claims = await _extract_claims(answer)
    if not claims:
        return GroundingResult(score=1.0, passed=True, claims=[])

    sem = asyncio.Semaphore(_JUDGE_CONCURRENCY)
    results = await asyncio.gather(*(_judge_claim(c, numbered, sem) for c in claims))
    score = sum(r.score for r in results) / len(results)
    return GroundingResult(
        score=score,
        passed=score >= settings.groundedness_threshold,
        claims=list(results),
    )
