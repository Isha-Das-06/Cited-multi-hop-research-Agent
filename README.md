# Grounded Research Agent

**A cited, multi-hop research agent over a live arXiv corpus that gates its own answers on a groundedness check.**

Ask it a research question. It decomposes the question into sub-queries, runs hybrid retrieval (Postgres full-text + pgvector, fused with reciprocal rank fusion, reranked with a cross-encoder) for each one, reflects on whether the retrieved evidence is actually sufficient, re-retrieves with a reformulated query when it isn't, synthesizes an answer with inline `[n]` citations — and then **fact-checks its own answer claim-by-claim against the sources it cited**. If the answer doesn't clear the groundedness threshold, it retries with targeted feedback; if it still fails, it ships the answer flagged as unverified instead of pretending. If retrieval finds nothing relevant at all, it says *insufficient evidence* rather than hallucinating.

The corpus is not a static folder: a scheduled pipeline pulls newly submitted arXiv papers (cs.CL + cs.IR by default), chunks, embeds, and upserts them on an interval, so the corpus evolves while the service runs.

Every step of the loop streams to the browser over SSE and renders in a **trace viewer** next to the answer — you watch the agent decompose, retrieve, reflect, retry, and gate itself in real time, and every citation chip is clickable back to the exact chunk it came from.

---

## Table of contents

- [Why this isn't "chat with my PDF"](#why-this-isnt-chat-with-my-pdf)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [The agent loop (hand-rolled state machine)](#the-agent-loop-hand-rolled-state-machine)
- [Hybrid retrieval + reranking](#hybrid-retrieval--reranking)
- [The groundedness gate](#the-groundedness-gate)
- [Live ingestion](#live-ingestion)
- [Frontend: streaming + trace viewer](#frontend-streaming--trace-viewer)
- [Eval harness (RAGAS-style, in CI)](#eval-harness-ragas-style-in-ci)
- [API reference](#api-reference)
- [Running it](#running-it)
- [Configuration reference](#configuration-reference)
- [Design decisions](#design-decisions)
- [Limitations & roadmap](#limitations--roadmap)

---

## Why this isn't "chat with my PDF"

Most RAG demos do `embed → cosine top-5 → stuff into prompt`. This project differs on four axes, and each one is real code you can point at:

| Axis | What's implemented | Where |
|---|---|---|
| **Agentic loop** | Hand-rolled state machine: decompose → retrieve → reflect → reformulate → synthesize → groundedness gate, with bounded retries at two levels. No LangChain/LangGraph — the loop is ~200 lines of explicit control flow emitting typed trace events. | `backend/app/agent/loop.py` |
| **Hybrid retrieval + reranking** | Postgres FTS (`ts_rank_cd` over a generated `tsvector` column) and pgvector cosine search run **in parallel**, fused with **reciprocal rank fusion** (k=60), then reranked by a **cross-encoder** (`ms-marco-MiniLM-L-6-v2`). Dense-only is the beginner tell; this is a three-stage pipeline. | `backend/app/retrieval/` |
| **Groundedness gate** | The drafted answer is decomposed into atomic claims; each claim is verified against the chunks it cites by an LLM judge. Mean claim score below the threshold (default 0.8) → re-synthesize with the failed claims fed back; still failing → the answer ships **flagged as not grounded**. Empty retrieval → explicit *insufficient evidence*, no answer fabricated. | `backend/app/agent/grounding.py` |
| **Live ingestion** | APScheduler pulls recent arXiv submissions on an interval (default 60 min), archives raw payloads, chunks sentence-aware with overlap, embeds locally, and upserts idempotently by content hash. Corpus stats (doc/chunk counts, last run) are surfaced in the UI header. | `backend/app/ingest/` |

And the kicker: a **RAGAS-style eval harness** (context precision, context recall, faithfulness, answer relevance — all hand-rolled with an LLM judge) runs the *full agent pipeline* against a curated golden set on every push/PR in GitHub Actions, and **fails the build** if any mean metric drops below its threshold. Retrieval regressions get caught in PR review, not in production.

Scope guard respected: one domain (arXiv paper abstracts), one agent loop, no multi-agent swarm. The depth is in retrieval and evals.

---

## Architecture

```
                                  ┌──────────────────────────────────────────────┐
                                  │                 Next.js (3000)               │
                                  │  question box · streamed answer · trace     │
                                  │  viewer · citation chips · grounding report │
                                  └───────────────┬──────────────────────────────┘
                                                  │ POST /api/research  (SSE stream)
                                                  ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              FastAPI backend (8000)                             │
│                                                                                 │
│  AGENT LOOP (app/agent/loop.py — explicit state machine)                        │
│                                                                                 │
│   DECOMPOSE ──> per sub-query:                                                  │
│                   RETRIEVE ──> REFLECT ──┬─ sufficient ───> next sub-query      │
│                                          └─ insufficient ─> REFORMULATE ─┐      │
│                                                 ▲  (bounded rounds)      │      │
│                                                 └─────────────────────────┘     │
│   ──> assign citation numbers ──> SYNTHESIZE (streamed tokens)                  │
│   ──> GROUNDEDNESS GATE ──┬─ pass ─────────────> final (grounded)               │
│                           ├─ fail + retry left ─> SYNTHESIZE w/ failed claims   │
│                           └─ fail, no retries ──> final (flagged not grounded)  │
│                                                                                 │
│  RETRIEVE = lexical (FTS) ∥ dense (pgvector) → RRF fusion → cross-encoder       │
│                                                                                 │
│  INGESTION (APScheduler, every 60 min):                                         │
│   arXiv API → raw archive → sentence-aware chunking → bge embeddings → upsert   │
└──────────┬──────────────────────────────────────────────────────────────────────┘
           │
           ▼
   Postgres 16 + pgvector
   documents · chunks (tsvector GIN + vector HNSW) · ingest_runs
```

**Models used**

| Role | Model | Runs |
|---|---|---|
| Decompose / reflect / reformulate / synthesize | `claude-sonnet-5` (Anthropic API) | remote |
| Groundedness judge + eval judge | `claude-haiku-4-5` (Anthropic API, cheap) | remote |
| Embeddings (384-dim, L2-normalized) | `BAAI/bge-small-en-v1.5` (sentence-transformers) | local, CPU |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | local, CPU |

Only the reasoning steps hit an API; embedding and reranking are local, so retrieval itself costs nothing per query.

---

## Repository layout

```
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app: SSE endpoint, stats, ingest trigger, lifespan
│   │   ├── config.py                # every knob, env-overridable (pydantic-settings)
│   │   ├── db.py                    # asyncpg pool + pgvector codec + schema applier
│   │   ├── schema.sql               # documents / chunks / ingest_runs (idempotent)
│   │   ├── models.py                # RawDocument, RetrievedChunk, request schemas
│   │   ├── sse.py                   # event dict -> SSE framing
│   │   ├── agent/
│   │   │   ├── loop.py              # THE state machine (async generator of trace events)
│   │   │   ├── grounding.py         # claim extraction + per-claim LLM-judge verification
│   │   │   ├── prompts.py           # every prompt in the system, in one place
│   │   │   └── llm.py               # Anthropic client: complete / lenient-JSON / stream
│   │   ├── retrieval/
│   │   │   ├── lexical.py           # Postgres FTS (websearch_to_tsquery + ts_rank_cd)
│   │   │   ├── dense.py             # pgvector cosine over bge embeddings
│   │   │   ├── fusion.py            # reciprocal rank fusion
│   │   │   ├── rerank.py            # cross-encoder reranking (worker thread)
│   │   │   └── retriever.py         # hybrid orchestrator (single retrieval entry point)
│   │   └── ingest/
│   │       ├── arxiv_source.py      # live source: arXiv Atom API
│   │       ├── chunking.py          # sentence-aware sliding window (220 words, 40 overlap)
│   │       ├── embeddings.py        # local bge encoding (passage vs query prefix)
│   │       ├── pipeline.py          # hash-idempotent upsert + raw archive + run audit
│   │       └── scheduler.py         # APScheduler wiring (startup + interval)
│   ├── evals/
│   │   ├── run_evals.py             # harness: agent -> metrics -> thresholds -> exit code
│   │   ├── metrics.py               # 4 RAGAS-style metrics, hand-rolled LLM judge
│   │   ├── golden_set.jsonl         # 8 curated Q/A pairs (incl. multi-hop)
│   │   ├── thresholds.json          # CI failure thresholds
│   │   └── fixtures/corpus.jsonl    # 12 synthetic paper abstracts (deterministic eval corpus)
│   ├── scripts/
│   │   ├── init_db.py               # python -m scripts.init_db
│   │   └── ingest_once.py           # python -m scripts.ingest_once [--fixture path]
│   ├── requirements.txt
│   └── Dockerfile                   # python:3.11-slim + CPU torch
├── frontend/
│   ├── app/page.tsx                 # main UI: ask, stream, render
│   ├── components/TraceViewer.tsx   # the agent's steps, live
│   ├── components/AnswerView.tsx    # mini markdown renderer w/ clickable [n] citations
│   ├── components/SourceList.tsx    # numbered source cards
│   ├── components/GroundingReport.tsx # score bar + per-claim verdicts
│   ├── lib/sse.ts                   # POST + SSE stream parser (fetch, not EventSource)
│   ├── lib/types.ts                 # mirrors backend event payloads
│   └── Dockerfile                   # standalone Next.js build
├── .github/workflows/evals.yml     # eval gate on push/PR
├── docker-compose.yml               # db + backend + frontend, one command
└── .env.example
```

---

## The agent loop (hand-rolled state machine)

`backend/app/agent/loop.py` — `run_research(question)` is an **async generator**: each state transition yields a typed trace event. The SSE endpoint forwards those events verbatim to the browser, and the eval harness consumes the exact same stream (via the `research()` wrapper that collects the `final` event). One code path, observable everywhere.

### States

1. **DECOMPOSE** — `claude-sonnet-5` decides whether the question is multi-hop (comparisons, causal chains, facts unlikely to co-occur in one passage) and emits 1–4 self-contained, keyword-rich sub-queries. A single-fact question gets exactly one sub-query — the prompt explicitly warns against over-decomposition. On any LLM/parse failure the loop falls back to the raw question, so decomposition can never take the system down.

2. **RETRIEVE** — each sub-query goes through the full hybrid pipeline (next section). Top 6 chunks per query, deduplicated across sub-queries by chunk id (keeping the best rerank score).

3. **REFLECT** — the model judges whether the retrieved passages *actually contain enough information to answer the sub-question*, with a deliberately strict prompt ("partially relevant passages that miss the actual answer are NOT sufficient"). Output: `{sufficient, reason, missing}`.

4. **REFORMULATE** — if reflection says insufficient and retrieval rounds remain (default budget: 2 rounds per sub-query), the model writes one improved query — different vocabulary, the missing concept named explicitly — and the loop returns to RETRIEVE. The budget is hard-bounded: unbounded retries drift off-topic and burn latency.

5. **SYNTHESIZE** — evidence chunks are ranked by rerank score, capped at 12, and assigned citation numbers `[1..n]`. Synthesis streams token-by-token under a hard-rules system prompt: every factual sentence must carry citation markers, no knowledge outside the sources, gaps must be admitted explicitly ("The retrieved evidence does not cover ...").

6. **GROUNDEDNESS GATE** — see [below](#the-groundedness-gate). Fail → one re-synthesis with the unsupported claims quoted back as feedback (`max_synthesis_retries=1`). Fail again → the answer is prefixed with a visible **"Groundedness gate failed"** warning and `grounded: false` in the final event.

7. **Terminal states** — `final` with `grounded: true`, `final` flagged not-grounded, or `final` with `insufficient_evidence: true` when retrieval produced *zero* evidence (the agent refuses to answer from parametric memory).

### Trace events

Everything the loop does is an event; the frontend renders them 1:1:

`start` · `decompose` · `retrieve` (query, round, stage-by-stage candidate counts, chunks) · `reflect` (sufficient/reason/missing) · `reformulate` (new query) · `sources` (citation numbering) · `synthesize_start` · `token` (streamed answer delta) · `synthesize_complete` · `grounding` (score, per-claim verdicts) · `final` · `error`

---

## Hybrid retrieval + reranking

Entry point: `hybrid_retrieve()` in `backend/app/retrieval/retriever.py`. Three stages, recall → recall → precision:

### Stage 1a — lexical (`lexical.py`)

Postgres full-text search over a `tsvector` **generated column** (kept in lockstep with chunk text by the database itself), GIN-indexed, queried with `websearch_to_tsquery` (never throws on free-form user input) and ranked with `ts_rank_cd` (cover-density). Top 30 candidates. This is what catches rare terms, exact names, and identifiers that dense encoders blur away.

### Stage 1b — dense (`dense.py`)

pgvector cosine search (`<=>` operator, HNSW index) over 384-dim `bge-small-en-v1.5` embeddings. Embeddings are **L2-normalized at encoding time**, and queries are embedded with the bge instruction prefix (`"Represent this sentence for searching relevant passages: "`) while passages are embedded bare — the asymmetry the model was trained with, and a silent 2–5 point accuracy loss if you skip it. Top 30 candidates. Both stages run concurrently via `asyncio.gather`.

### Stage 2 — reciprocal rank fusion (`fusion.py`)

BM25-style scores are unbounded and corpus-dependent; cosine similarities live in a narrow band — the raw scores are incomparable, so fusing by score is a calibration trap. RRF fuses by **rank only**:

```
RRF(d) = Σ over rankings r of  1 / (k + rank_r(d)),   k = 60
```

A chunk found by both channels gets credit from both; no per-corpus tuning needed.

### Stage 3 — cross-encoder reranking (`rerank.py`)

First-stage retrievers score query and passage *independently* — that's what makes them fast, and what caps their precision. The cross-encoder (`ms-marco-MiniLM-L-6-v2`) attends **jointly** over each (query, passage) pair and re-scores the fused pool, keeping the top 6. Inference is CPU-bound, so it runs in a worker thread (`asyncio.to_thread`) — the event loop keeps streaming tokens to other clients while reranking runs.

Every stage's candidate counts are reported in the `retrieve` trace event, so the funnel (`30 lexical + 30 dense → ~50 fused → top 6 reranked`) is visible in the UI for every query.

---

## The groundedness gate

`backend/app/agent/grounding.py`. The part interviewers remember: the agent does not trust its own draft.

1. **Claim extraction** — the judge model decomposes the drafted answer into *atomic factual claims*, each with the citation numbers it carries (parsed from the `[n]` markers). Compound sentences are split. Meta-statements ("the retrieved evidence does not cover X") are excluded — penalizing honest abstention would teach the system to bluff.

2. **Per-claim verification** — each claim is judged against **the specific chunks it cites** (a claim with no citations is judged against all sources — it can't dodge the gate by omitting markers). Verdicts: `supported` (stated or trivial paraphrase) = 1.0, `partially_supported` (gist present, details altered) = 0.5, `unsupported` = 0.0. Judge calls run concurrently (semaphore-capped at 4); a failed judge call scores as `unsupported` — errors count against the answer, never for it.

3. **Gate** — groundedness = mean claim score. `score ≥ 0.8` (configurable) → pass. Below → **one retry**: the failed claims are quoted back into the synthesis prompt ("these claims were NOT supported — remove or rewrite them"). Still below → the answer ships with a visible warning block and `grounded: false`; the per-claim report (verdict, cited sources, judge's reason) renders in the UI so the user can see exactly *which* sentences didn't survive verification.

An answer with no extractable factual claims (e.g. an honest "insufficient evidence" response) passes vacuously — abstention is never punished.

---

## Live ingestion

`backend/app/ingest/`. The corpus evolves while the service runs.

- **Source** — the arXiv Atom API, most recently submitted papers in the configured categories (`cs.CL,cs.IR` by default, 50 per cycle). Each paper becomes one document: title + abstract as text; authors and categories as JSONB metadata.
- **Schedule** — APScheduler on the FastAPI event loop: one cycle immediately at startup (a fresh deployment has a corpus within seconds), then every `INGEST_INTERVAL_MINUTES` (default 60). `max_instances=1` + `coalesce` so cycles never overlap or pile up. A manual trigger exists at `POST /api/ingest/run`.
- **Idempotency** — each document's text is content-hashed (sha256). Unchanged hash → skipped. Changed → document row upserted and its chunks **replaced atomically in one transaction** (no window where a document is half-indexed).
- **Raw archive** — every ingested payload is written as JSON to `RAW_DOCS_DIR` before processing (a named volume in Docker; point it at an object-storage mount in production). Re-chunking or re-embedding later never requires re-fetching.
- **Chunking** — sentence-aware sliding window (`chunking.py`): sentences packed greedily to ≤220 words, ~40 words of trailing overlap carried into the next chunk so boundary-straddling facts are retrievable from at least one side.
- **Audit** — every cycle writes an `ingest_runs` row (docs seen/upserted, chunks written, status, error). The latest run shows in the UI header and `GET /api/corpus/stats`.
- **CLI** — `python -m scripts.ingest_once` (live pull) or `--fixture evals/fixtures/corpus.jsonl` (seed the deterministic eval corpus; this is what CI does with `INGEST_ENABLED=false`).

---

## Frontend: streaming + trace viewer

Next.js 14 (app router), zero UI dependencies beyond React — the SSE parsing, markdown rendering, and trace visualization are hand-rolled (`frontend/lib/sse.ts`, `components/`).

- **Streaming** — `EventSource` only supports GET, so the client POSTs the question with `fetch` and parses the SSE byte stream itself, dispatching each event into React state. Tokens append live; a gate-failure retry visibly restarts the draft.
- **Trace viewer** (the demo money-shot) — a sticky side panel rendering the state machine chronologically: sub-queries from decomposition, each retrieval round with its query and candidate-funnel counts, reflection verdicts with reasons, reformulated queries, citation numbering, synthesis attempts, and the gate result — color-coded (green/amber/red).
- **Citations** — `[n]` markers render as clickable chips; clicking scrolls to and expands the exact chunk, with its rerank score, document id, and a link out to the arXiv page.
- **Grounding report** — score bar against the threshold, expandable list of every checked claim with verdict and the judge's reason for anything not fully supported.
- **Corpus header** — live doc/chunk counts and last ingest status, so the "live corpus" claim is visible on screen.

---

## Eval harness (RAGAS-style, in CI)

`backend/evals/`. Hand-rolled, no RAGAS dependency — the metrics are ~150 lines you can read.

### The four metrics (`metrics.py`)

| Metric | Question it answers | How it's computed |
|---|---|---|
| **Context precision** | Did retrieval waste the context window? | LLM judge marks each retrieved chunk relevant/irrelevant to the question → fraction relevant |
| **Context recall** | Did retrieval find what was needed? | Ground-truth answer split into atomic statements → judge marks each attributable to the retrieved chunks → fraction attributable |
| **Faithfulness** | Is the generated answer grounded? | Answer decomposed into claims → each judged against all retrieved chunks (supported=1, partial=0.5, unsupported=0) → mean |
| **Answer relevance** | Does the answer address the question? | Judge scores directness/completeness in [0,1], ignoring factual correctness |

Precision and recall localize **retrieval** failures; faithfulness with high recall localizes **generation** failures; relevance catches evasive padding. Together they turn tuning into regression testing.

### Golden set + fixture corpus

- `golden_set.jsonl` — 8 curated question/ground-truth pairs, including genuinely multi-hop items (e.g. comparing reported gains across two different papers).
- `fixtures/corpus.jsonl` — 12 **synthetic** paper-style abstracts about retrieval/RAG topics (clearly marked `kind: synthetic-fixture`). Evals run against this frozen corpus, not the live arXiv feed — otherwise every metric would move when arXiv does and regressions would be indistinguishable from corpus drift.

### Running

```bash
cd backend
python -m scripts.ingest_once --fixture evals/fixtures/corpus.jsonl
python -m evals.run_evals
```

Per-question metrics print as they complete; means are compared against `thresholds.json` (context precision ≥ 0.5, context recall ≥ 0.6, faithfulness ≥ 0.75, answer relevance ≥ 0.7); full per-item results land in `evals/results.json`; **exit code 1 if any mean is below threshold**.

### CI (`.github/workflows/evals.yml`)

On every push to `main` and every PR: spin up `pgvector/pgvector:pg16` as a service container, install deps (CPU torch), seed the fixture corpus, run the harness, upload `results.json` as an artifact, fail the build on threshold violation. Requires the `ANTHROPIC_API_KEY` repo secret; when it's unavailable (forks), the job no-ops with a notice instead of failing.

---

## API reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/research` | POST `{"question": "..."}` | Runs the agent loop; responds with an SSE stream of trace events |
| `/api/corpus/stats` | GET | Document/chunk counts + last ingest run |
| `/api/ingest/run` | POST | Trigger one arXiv ingest cycle immediately |
| `/api/health` | GET | Liveness + DB round-trip |

**SSE stream** — each message is `event: <type>` + `data: <json>`. The `final` event carries the full result: `answer` (markdown with `[n]` citations), `grounded`, `groundedness` score, `insufficient_evidence`, `sub_queries`, `sources` (numbered chunks with text/title/url/score), and the complete `grounding` report. Payload shapes are mirrored in `frontend/lib/types.ts`.

---

## Running it

### Docker (one command)

```bash
cp .env.example .env        # put your ANTHROPIC_API_KEY in it
docker compose up --build
```

- frontend → http://localhost:3000
- API → http://localhost:8000 (OpenAPI docs at `/docs`)
- Postgres+pgvector → localhost:5432

On first start the backend applies the schema, downloads the embedding + reranker weights into the `model-cache` volume (one-time), and runs an immediate arXiv ingest cycle — the corpus header goes from 0 docs to ~50 within a minute or two.

### Local development

Backend (Python 3.11+; works on Windows/macOS/Linux):

```bash
cd backend
python -m venv .venv && . .venv/Scripts/activate    # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# Postgres with pgvector must be reachable; easiest: docker compose up db
copy ..\.env.example .env                            # set ANTHROPIC_API_KEY + DATABASE_URL
python -m scripts.init_db
python -m scripts.ingest_once                        # first corpus pull
uvicorn app.main:app --reload
```

Frontend:

```bash
cd frontend
npm install
npm run dev          # http://localhost:3000, expects the API on :8000
```

---

## Configuration reference

All settings live in `backend/app/config.py` and are overridable via env vars (or `backend/.env`). The important ones:

| Env var | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | required for all LLM steps |
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/research_agent` | Postgres + pgvector |
| `SYNTHESIS_MODEL` | `claude-sonnet-5` | decompose / reflect / reformulate / synthesize |
| `JUDGE_MODEL` | `claude-haiku-4-5-20251001` | groundedness + eval judging |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | 384-dim; changing dims requires editing `schema.sql` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | second-stage reranker |
| `INGEST_ENABLED` | `true` | set `false` for eval/CI runs against a fixture corpus |
| `INGEST_INTERVAL_MINUTES` | `60` | ingest cadence |
| `ARXIV_CATEGORIES` | `cs.CL,cs.IR` | corpus domain |
| `INGEST_MAX_RESULTS` | `50` | papers per cycle |
| `RAW_DOCS_DIR` | `data/raw` | raw payload archive location |
| `RETRIEVAL_K_LEXICAL` / `RETRIEVAL_K_DENSE` | `30` / `30` | first-stage candidate depth |
| `RRF_K` | `60` | fusion constant |
| `RERANK_TOP_N` | `6` | chunks kept per query after reranking |
| `MAX_SUBQUERIES` | `4` | decomposition cap |
| `MAX_RETRIEVAL_ROUNDS` | `2` | retrieve + reformulated retries per sub-query |
| `MAX_SOURCES` | `12` | chunks handed to synthesis (citation cap) |
| `GROUNDEDNESS_THRESHOLD` | `0.8` | the gate |
| `MAX_SYNTHESIS_RETRIES` | `1` | re-synthesis attempts after a failed gate |
| `CORS_ORIGINS` | `http://localhost:3000` | comma-separated |

---

## Design decisions

- **Hand-rolled loop over a framework.** The loop is an async generator with explicit states and bounded budgets. You can read the entire control flow in one file, every transition is a trace event by construction, and there's no framework abstraction between "what the agent did" and "what the UI shows."
- **Postgres for everything.** FTS and vectors in the same store means hybrid retrieval is two queries against one database — no OpenSearch/Qdrant cluster to run, no sync problems between a lexical index and a vector index, and chunk deletion/replacement is one transaction. At this corpus scale (thousands of docs) pgvector's HNSW is far more than enough.
- **Rank fusion, not score fusion.** `ts_rank_cd` and cosine similarity have incomparable distributions; RRF ignores scores entirely and needs no per-corpus calibration.
- **Local embedding + reranking models.** Retrieval runs offline and free; only reasoning steps (decompose/reflect/synthesize/judge) call the API. The judge uses the cheap model — grounding a single answer fans out into one extraction call plus one call per claim.
- **The gate fails closed.** Judge errors score as unsupported; uncited claims are judged against all sources; honest abstention passes vacuously. Every failure mode is biased against shipping an ungrounded answer, never in favor of it.
- **Frozen fixture corpus for evals.** Evals against the live feed would conflate code regressions with corpus drift. The fixture corpus is synthetic and clearly labeled as such; the golden set is written against it.
- **Bounded everything.** Sub-queries ≤ 4, retrieval rounds ≤ 2 per sub-query, synthesis retries ≤ 1, sources ≤ 12. Agent loops without budgets are latency bombs.

## Limitations & roadmap

- **Abstracts only.** Documents are title + abstract (~1–2 chunks each). Full-text PDF ingestion would exercise chunking harder and make multi-hop retrieval within a single paper meaningful.
- **LLM-judge grounding.** A local NLI cross-encoder could replace the per-claim judge calls to cut cost/latency; the claim-level structure is already in place for a drop-in swap.
- **No conversation memory.** Each question is a fresh run — deliberate scope guard, but follow-up questions with coreference would need query rewriting against history.
- **Eval variance.** LLM-judged metrics have run-to-run noise; thresholds are set with margin. Averaging over multiple judge samples would tighten CI further.
- **Deployment.** Dockerfiles + compose are provided and map directly onto Fly.io/Railway/AWS (managed Postgres with pgvector + two containers + a volume or object store for `RAW_DOCS_DIR` and the model cache); no platform manifests are checked in.
