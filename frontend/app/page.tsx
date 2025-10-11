"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import AnswerView from "../components/AnswerView";
import GroundingReport from "../components/GroundingReport";
import SourceList from "../components/SourceList";
import TraceViewer from "../components/TraceViewer";
import { API_URL, streamResearch } from "../lib/sse";
import type {
  AgentEvent,
  CorpusStats,
  GroundingPayload,
  SourcePayload,
} from "../lib/types";

const SAMPLE_QUESTIONS = [
  "What are the main approaches to reducing hallucination in retrieval-augmented generation?",
  "Compare recent techniques for improving dense retrieval with methods for reranking.",
  "What does recent work say about evaluating faithfulness of LLM-generated answers?",
];

export default function Home() {
  const [question, setQuestion] = useState("");
  const [running, setRunning] = useState(false);
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState<SourcePayload[]>([]);
  const [grounding, setGrounding] = useState<GroundingPayload | null>(null);
  const [grounded, setGrounded] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeSource, setActiveSource] = useState<number | null>(null);
  const [stats, setStats] = useState<CorpusStats | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/api/corpus/stats`)
      .then((r) => r.json())
      .then(setStats)
      .catch(() => setStats(null));
  }, []);

  const run = useCallback(async (q: string) => {
    const trimmed = q.trim();
    if (!trimmed) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setQuestion(trimmed);
    setRunning(true);
    setEvents([]);
    setAnswer("");
    setSources([]);
    setGrounding(null);
    setGrounded(null);
    setError(null);
    setActiveSource(null);

    try {
      await streamResearch(
        trimmed,
        (event) => {
          if (event.type === "token") {
            setAnswer((prev) => prev + event.text);
            return;
          }
          if (event.type === "synthesize_start") {
            setAnswer(""); // retry after a failed gate restarts the draft
          }
          if (event.type === "sources") {
            setSources(event.sources);
          }
          if (event.type === "grounding") {
            setGrounding(event);
          }
          if (event.type === "final") {
            setAnswer(event.answer);
            setSources(event.sources);
            setGrounding(event.grounding);
            setGrounded(event.grounded);
          }
          if (event.type === "error") {
            setError(event.message);
          }
          setEvents((prev) => [...prev, event]);
        },
        controller.signal
      );
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      setRunning(false);
    }
  }, []);

  const onCite = useCallback((n: number) => {
    setActiveSource(n);
    document
      .getElementById(`source-${n}`)
      ?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, []);

  return (
    <main>
      <header>
        <div>
          <h1>Grounded Research Agent</h1>
          <p className="tagline">
            multi-hop retrieval · inline citations · self-gated on groundedness
          </p>
        </div>
        {stats && (
          <div className="corpus-stats">
            <span>{stats.documents} docs</span>
            <span>{stats.chunks} chunks</span>
            {stats.last_ingest && (
              <span>
                last ingest: {stats.last_ingest.status} (
                {stats.last_ingest.docs_upserted} upserted)
              </span>
            )}
          </div>
        )}
      </header>

      <form
        className="ask"
        onSubmit={(e) => {
          e.preventDefault();
          run(question);
        }}
      >
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a research question over the corpus…"
          disabled={running}
        />
        <button type="submit" disabled={running || !question.trim()}>
          {running ? "researching…" : "research"}
        </button>
      </form>

      {!running && events.length === 0 && (
        <div className="samples">
          {SAMPLE_QUESTIONS.map((q) => (
            <button key={q} className="sample" onClick={() => run(q)}>
              {q}
            </button>
          ))}
        </div>
      )}

      <div className="workspace">
        <div className="answer-pane">
          {error && <div className="error-box">error: {error}</div>}
          {grounded !== null && (
            <div className={grounded ? "verdict verdict-ok" : "verdict verdict-bad"}>
              {grounded
                ? "✓ answer passed the groundedness gate"
                : "⚠ answer did NOT pass the groundedness gate"}
            </div>
          )}
          {answer ? (
            <AnswerView markdown={answer} onCite={onCite} activeSource={activeSource} />
          ) : (
            running && <div className="muted">agent is working — watch the trace →</div>
          )}
          {grounding && <GroundingReport grounding={grounding} />}
          <SourceList
            sources={sources}
            activeSource={activeSource}
            onSelect={setActiveSource}
          />
        </div>
        <TraceViewer events={events} />
      </div>
    </main>
  );
}
