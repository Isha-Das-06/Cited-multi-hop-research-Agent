-- Idempotent schema, applied automatically on backend startup (app/main.py lifespan)
-- and by scripts/init_db.py.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id           TEXT PRIMARY KEY,                     -- source-native id, e.g. "arxiv:2406.01234v1"
    source       TEXT NOT NULL,                        -- "arxiv" | "fixture" | ...
    title        TEXT NOT NULL,
    url          TEXT,
    published_at TIMESTAMPTZ,
    fetched_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    content_hash TEXT NOT NULL,                        -- sha256 of raw text; unchanged docs are skipped on re-ingest
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    text        TEXT NOT NULL,
    -- dense vector, dimension must match Settings.embedding_dim (bge-small-en-v1.5 = 384)
    embedding   vector(384) NOT NULL,
    -- lexical index kept in lockstep with text via generated column
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

-- audit trail for the scheduled ingestion pipeline
CREATE TABLE IF NOT EXISTS ingest_runs (
    id             BIGSERIAL PRIMARY KEY,
    started_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at    TIMESTAMPTZ,
    source         TEXT NOT NULL,
    docs_seen      INT NOT NULL DEFAULT 0,
    docs_upserted  INT NOT NULL DEFAULT 0,
    chunks_written INT NOT NULL DEFAULT 0,
    status         TEXT NOT NULL DEFAULT 'running',    -- running | succeeded | failed
    error          TEXT
);
