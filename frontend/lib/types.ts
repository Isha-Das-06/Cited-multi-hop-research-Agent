// Mirrors the SSE event payloads emitted by backend/app/agent/loop.py.

export interface ChunkPayload {
  id: number;
  document_id: string;
  chunk_index: number;
  text: string;
  title: string;
  url: string | null;
  score: number;
  retrieval_source: string;
}

export interface SourcePayload extends ChunkPayload {
  n: number;
}

export interface ClaimPayload {
  claim: string;
  citations: number[];
  verdict: "supported" | "partially_supported" | "unsupported";
  reason: string;
}

export interface GroundingPayload {
  score: number;
  passed: boolean;
  threshold?: number;
  claims: ClaimPayload[];
}

export type AgentEvent =
  | { type: "start"; question: string }
  | { type: "decompose"; sub_queries: string[] }
  | {
      type: "retrieve";
      sub_query: string;
      query: string;
      round: number;
      stats: Record<string, number>;
      chunks: ChunkPayload[];
    }
  | {
      type: "reflect";
      sub_query: string;
      round: number;
      sufficient: boolean;
      reason: string;
      missing: string;
    }
  | { type: "reformulate"; sub_query: string; new_query: string }
  | { type: "sources"; sources: SourcePayload[] }
  | { type: "synthesize_start"; attempt: number }
  | { type: "token"; text: string; attempt: number }
  | { type: "synthesize_complete"; attempt: number; answer: string }
  | ({ type: "grounding"; attempt: number } & GroundingPayload)
  | {
      type: "final";
      answer: string;
      grounded: boolean;
      groundedness: number;
      insufficient_evidence: boolean;
      sub_queries: string[];
      sources: SourcePayload[];
      grounding: GroundingPayload | null;
    }
  | { type: "error"; message: string };

export interface CorpusStats {
  documents: number;
  chunks: number;
  last_ingest: {
    started_at: string;
    finished_at: string | null;
    status: string;
    docs_upserted: number;
    chunks_written: number;
  } | null;
}
