"use client";

import React from "react";
import type { GroundingPayload } from "../lib/types";

const VERDICT_LABEL: Record<string, string> = {
  supported: "supported",
  partially_supported: "partial",
  unsupported: "unsupported",
};

export default function GroundingReport({
  grounding,
}: {
  grounding: GroundingPayload;
}) {
  const pct = Math.round(grounding.score * 100);
  return (
    <section className="grounding">
      <h3>
        Groundedness{" "}
        <span className={grounding.passed ? "badge badge-pass" : "badge badge-fail"}>
          {pct}% · {grounding.passed ? "passed" : "failed"} gate
          {grounding.threshold != null && ` (≥${Math.round(grounding.threshold * 100)}%)`}
        </span>
      </h3>
      <div className="ground-bar">
        <div
          className={`ground-fill ${grounding.passed ? "fill-pass" : "fill-fail"}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      {grounding.claims.length > 0 && (
        <details>
          <summary>{grounding.claims.length} claims checked</summary>
          <ul className="claims">
            {grounding.claims.map((c, i) => (
              <li key={i} className={`claim claim-${c.verdict}`}>
                <span className="claim-verdict">{VERDICT_LABEL[c.verdict] ?? c.verdict}</span>
                <span className="claim-text">
                  {c.claim}
                  {c.citations.length > 0 && (
                    <span className="claim-cites"> [{c.citations.join(", ")}]</span>
                  )}
                </span>
                {c.verdict !== "supported" && c.reason && (
                  <div className="claim-reason">{c.reason}</div>
                )}
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
