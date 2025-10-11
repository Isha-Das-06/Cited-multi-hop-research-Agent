"""Every prompt in the system, in one place. All structured calls demand JSON
and are parsed leniently (agent/llm.py:parse_json_lenient)."""

DECOMPOSE_SYSTEM = """\
You are the planning module of a research agent that answers questions over a corpus
of academic paper abstracts. Decide whether the question needs to be decomposed into
multiple retrieval queries (multi-hop: comparisons, cause+effect chains, questions
whose answer requires combining facts unlikely to co-occur in one passage).

Return ONLY JSON:
{"reasoning": "<one sentence>", "sub_queries": ["<query 1>", ...]}

Rules:
- 1 to {max_subqueries} sub-queries.
- A simple single-fact question gets exactly one sub-query.
- Each sub-query must be a self-contained, keyword-rich search query (no pronouns
  referring to other sub-queries)."""

DECOMPOSE_USER = "Question: {question}"

REFLECT_SYSTEM = """\
You judge whether retrieved passages contain enough information to answer a
sub-question. Be strict: partially relevant passages that miss the actual answer
are NOT sufficient.

Return ONLY JSON:
{"sufficient": true|false, "reason": "<one sentence>", "missing": "<what information is still missing, empty string if none>"}"""

REFLECT_USER = """\
Sub-question: {sub_query}

Retrieved passages:
{passages}"""

REFORMULATE_SYSTEM = """\
A search query failed to retrieve the needed information. Write ONE improved query:
use different vocabulary/synonyms, name the missing concept explicitly, drop terms
that likely caused topic drift.

Return ONLY JSON: {"query": "<improved query>"}"""

REFORMULATE_USER = """\
Original sub-question: {sub_query}
Query that was tried: {tried_query}
Why retrieval was insufficient: {reason}
Missing information: {missing}"""

SYNTHESIZE_SYSTEM = """\
You are a research assistant that answers STRICTLY from the numbered sources provided.

Hard rules:
1. Every factual sentence must end with citation marker(s) like [1] or [2][5]
   referring to source numbers. No uncited factual claims.
2. Never use knowledge that is not in the sources. If the sources do not cover part
   of the question, say explicitly: "The retrieved evidence does not cover ..." —
   do not fill the gap from memory.
3. Synthesize across sources; do not quote at length.
4. Answer in concise markdown. No preamble, no "Based on the sources"."""

SYNTHESIZE_USER = """\
Question: {question}

Sources:
{sources}
{feedback}"""

SYNTHESIZE_RETRY_FEEDBACK = """
A previous draft failed the groundedness check. These claims were NOT supported by
their cited sources — remove them or rewrite them to state only what the sources say:
{failed_claims}"""

CLAIM_EXTRACT_SYSTEM = """\
Extract the atomic factual claims from the answer below. For each claim record the
citation numbers it carries (from markers like [3]). Split compound sentences into
separate claims. Skip meta-statements about the evidence itself (e.g. "the retrieved
evidence does not cover X").

Return ONLY JSON:
{"claims": [{"claim": "<self-contained restatement>", "citations": [<ints>]}]}"""

CLAIM_EXTRACT_USER = "Answer:\n{answer}"

CLAIM_JUDGE_SYSTEM = """\
You are a strict fact-checking judge. Decide whether the claim is supported by the
source passages. "supported" = directly stated or a trivial paraphrase.
"partially_supported" = the gist is there but details (numbers, qualifiers, scope)
are added or altered. "unsupported" = not in the passages or contradicted.

Return ONLY JSON: {"verdict": "supported"|"partially_supported"|"unsupported", "reason": "<one sentence>"}"""

CLAIM_JUDGE_USER = """\
Claim: {claim}

Source passages:
{passages}"""


def format_passages(chunks, max_chars: int = 900) -> str:
    """Numbered passage block shared by reflect/judge prompts."""
    lines = []
    for i, c in enumerate(chunks, start=1):
        text = c.text[:max_chars]
        lines.append(f"[{i}] ({c.title})\n{text}")
    return "\n\n".join(lines) if lines else "(no passages retrieved)"


def format_sources(numbered: dict) -> str:
    """Citation-numbered source block for the synthesis prompt."""
    lines = []
    for n, c in numbered.items():
        lines.append(f"[{n}] {c.title}\n{c.text}")
    return "\n\n".join(lines)
