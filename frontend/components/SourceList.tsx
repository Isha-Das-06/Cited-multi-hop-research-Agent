"use client";

import React from "react";
import type { SourcePayload } from "../lib/types";

interface Props {
  sources: SourcePayload[];
  activeSource: number | null;
  onSelect: (n: number | null) => void;
}

export default function SourceList({ sources, activeSource, onSelect }: Props) {
  if (!sources.length) return null;
  return (
    <section className="sources">
      <h3>Sources ({sources.length})</h3>
      {sources.map((s) => (
        <div
          key={s.n}
          id={`source-${s.n}`}
          className={`source-card${activeSource === s.n ? " source-active" : ""}`}
          onClick={() => onSelect(activeSource === s.n ? null : s.n)}
        >
          <div className="source-head">
            <span className="source-n">[{s.n}]</span>
            <span className="source-title">{s.title}</span>
            <span className="source-score">rerank {s.score.toFixed(2)}</span>
          </div>
          {activeSource === s.n && (
            <div className="source-detail">
              <p>{s.text}</p>
              <div className="source-meta">
                <span>{s.document_id}</span>
                {s.url && (
                  <a href={s.url} target="_blank" rel="noreferrer">
                    open source ↗
                  </a>
                )}
              </div>
            </div>
          )}
        </div>
      ))}
    </section>
  );
}
