"use client";

import React from "react";
import type { AgentEvent } from "../lib/types";

// Chronological rendering of the agent's state machine: decompose →
// retrieve/reflect/reformulate per hop → sources → synthesize → grounding.
// This panel is the "show your work" half of the UI.

function Step({
  label,
  tone,
  children,
}: {
  label: string;
  tone?: "ok" | "warn" | "err";
  children?: React.ReactNode;
}) {
  return (
    <div className={`step step-${tone ?? "neutral"}`}>
      <div className="step-label">{label}</div>
      {children && <div className="step-body">{children}</div>}
    </div>
  );
}

export default function TraceViewer({ events }: { events: AgentEvent[] }) {
  return (
    <aside className="trace">
      <h3>Agent trace</h3>
      {events.length === 0 && <p className="muted">Run a question to see the loop.</p>}
      {events.map((event, i) => {
        switch (event.type) {
          case "start":
            return <Step key={i} label="▶ start" />;
          case "decompose":
            return (
              <Step key={i} label={`decompose → ${event.sub_queries.length} sub-quer${event.sub_queries.length === 1 ? "y" : "ies"}`}>
                <ol>
                  {event.sub_queries.map((q, j) => (
                    <li key={j}>{q}</li>
                  ))}
                </ol>
              </Step>
            );
          case "retrieve":
            return (
              <Step key={i} label={`retrieve (round ${event.round})`}>
                <div className="mono">“{event.query}”</div>
                <div className="muted">
                  {event.stats.lexical_candidates} lexical + {event.stats.dense_candidates} dense
                  → {event.stats.fused_candidates} fused → top {event.stats.returned} reranked
                </div>
                <details>
                  <summary>{event.chunks.length} chunks</summary>
                  <ul>
                    {event.chunks.map((c) => (
                      <li key={c.id}>
                        <span className="mono">{c.score.toFixed(2)}</span> {c.title}
                      </li>
                    ))}
                  </ul>
                </details>
              </Step>
            );
          case "reflect":
            return (
              <Step key={i} label={`reflect → ${event.sufficient ? "sufficient" : "insufficient"}`} tone={event.sufficient ? "ok" : "warn"}>
                <div>{event.reason}</div>
                {!event.sufficient && event.missing && (
                  <div className="muted">missing: {event.missing}</div>
                )}
              </Step>
            );
          case "reformulate":
            return (
              <Step key={i} label="reformulate" tone="warn">
                <div className="mono">“{event.new_query}”</div>
              </Step>
            );
          case "sources":
            return (
              <Step key={i} label={`sources → ${event.sources.length} chunks cited as [1..${event.sources.length}]`} />
            );
          case "synthesize_start":
            return (
              <Step key={i} label={`synthesize (attempt ${event.attempt})`} />
            );
          case "grounding":
            return (
              <Step
                key={i}
                label={`groundedness gate → ${Math.round(event.score * 100)}% ${event.passed ? "PASS" : "FAIL"}`}
                tone={event.passed ? "ok" : "err"}
              >
                <div className="muted">
                  {event.claims.filter((c) => c.verdict === "supported").length}/
                  {event.claims.length} claims fully supported
                </div>
              </Step>
            );
          case "final":
            return (
              <Step
                key={i}
                label={event.insufficient_evidence ? "✕ insufficient evidence" : event.grounded ? "✓ done (grounded)" : "⚠ done (not grounded)"}
                tone={event.grounded ? "ok" : "err"}
              />
            );
          case "error":
            return (
              <Step key={i} label="error" tone="err">
                <div>{event.message}</div>
              </Step>
            );
          default:
            return null;
        }
      })}
    </aside>
  );
}
