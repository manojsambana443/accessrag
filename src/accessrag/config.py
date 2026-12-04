from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="ACCESSRAG_", extra="ignore")

    env: str = "local"
    log_level: str = "INFO"

    # Auth: HS256 locally. In production point jwt_jwks_url at Entra ID / Okta and use RS256.
    jwt_secret: str = "dev-secret-change-me-use-32-bytes-or-more"
    jwt_algorithm: str = "HS256"
    jwt_audience: str = "accessrag"
    jwt_issuer: str = "accessrag-dev"
    jwt_jwks_url: str | None = None
    admin_group: str = "rag-admins"

    # Object storage (MinIO locally, S3 in AWS)
    aws_region: str = "ap-south-1"
    s3_endpoint_url: str | None = None
    s3_bucket: str = "accessrag-documents"

    # Kafka
    kafka_bootstrap: str = "localhost:9092"
    kafka_topic: str = "documents.events"
    kafka_dlq_topic: str = "documents.events.dlq"
    kafka_group_id: str = "accessrag-ingest"
    ingest_max_attempts: int = 4

    # Postgres + pgvector
    database_url: str = "postgresql://postgres:postgres@localhost:5432/accessrag"

    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 900

    # Models
    embedder: str = "fastembed"  # fastembed | hashing (tests)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker: str = "fastembed"  # fastembed | lexical
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Chunking
    chunk_size_words: int = 180
    chunk_overlap_words: int = 30

    # Retrieval
    candidate_k: int = 30
    top_k: int = 5
    # Below this rerank score a chunk does not count as evidence. Empty = default per reranker
    # (cross-encoder logits: -1.0, lexical overlap: 0.3). Tune it with evals/run_eval.py.
    min_rerank_score: float | None = None

    # LLM (OpenAI compatible endpoints). No key = extractive answers only.
    llm_providers: str = "groq,gemini"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.0-flash"

    # Per-user query rate limit
    rate_limit_per_minute: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
