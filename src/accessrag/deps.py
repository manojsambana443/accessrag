from functools import lru_cache

from redis import Redis

from accessrag.bus import EventBus, KafkaBus
from accessrag.cache import AnswerCache, RateLimiter
from accessrag.config import get_settings
from accessrag.embeddings import build_embedder, build_reranker
from accessrag.qa import QAService
from accessrag.storage import ObjectStore, S3Store
from accessrag.vectorstore import VectorStore


@lru_cache
def get_store() -> VectorStore:
    return VectorStore(get_settings().database_url)


@lru_cache
def get_objects() -> ObjectStore:
    s = get_settings()
    return S3Store(s.s3_bucket, s.aws_region, s.s3_endpoint_url)


@lru_cache
def get_bus() -> EventBus:
    return KafkaBus(get_settings().kafka_bootstrap)


@lru_cache
def get_redis() -> Redis:
    return Redis.from_url(get_settings().redis_url)


@lru_cache
def get_cache() -> AnswerCache:
    return AnswerCache(get_redis(), get_settings().cache_ttl_seconds)


@lru_cache
def get_rate_limiter() -> RateLimiter:
    return RateLimiter(get_redis(), get_settings().rate_limit_per_minute)


@lru_cache
def get_qa() -> QAService:
    s = get_settings()
    return QAService(s, get_store(), build_embedder(s.embedder, s.embedding_model, s.embedding_dim),
                     build_reranker(s.reranker, s.reranker_model))
