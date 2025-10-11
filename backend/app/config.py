"""Central configuration. Every knob the system exposes lives here and is
overridable via environment variables (or a local `.env` file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- infrastructure ---
    database_url: str = "postgresql://postgres:postgres@localhost:5432/research_agent"
    cors_origins: str = "http://localhost:3000"

    # --- LLM ---
    anthropic_api_key: str = ""
    synthesis_model: str = "claude-sonnet-5"          # decompose / reflect / synthesize
    judge_model: str = "claude-haiku-4-5-20251001"    # groundedness + eval judging (cheap)

    # --- embedding / reranking (both run locally, no API needed) ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"   # 384-dim; must match schema.sql vector(384)
    embedding_dim: int = 384
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- ingestion ---
    ingest_enabled: bool = True
    ingest_interval_minutes: int = 60
    ingest_max_results: int = 50
    arxiv_categories: str = "cs.CL,cs.IR"             # comma-separated arXiv categories
    raw_docs_dir: str = "data/raw"                    # raw payload archive (volume / object storage mount)

    # --- retrieval ---
    retrieval_k_lexical: int = 30                     # BM25/FTS candidates before fusion
    retrieval_k_dense: int = 30                       # dense candidates before fusion
    rrf_k: int = 60                                   # reciprocal-rank-fusion constant
    rerank_top_n: int = 6                             # chunks kept per query after cross-encoder

    # --- agent loop ---
    max_subqueries: int = 4                           # cap on query decomposition
    max_retrieval_rounds: int = 2                     # initial retrieve + (rounds-1) reformulated retries
    max_sources: int = 12                             # cap on chunks handed to synthesis
    groundedness_threshold: float = 0.8               # gate: mean claim-support score required to pass
    max_synthesis_retries: int = 1                    # re-synthesis attempts after a failed gate


@lru_cache
def get_settings() -> Settings:
    return Settings()
