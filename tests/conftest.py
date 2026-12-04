import os
import time
import uuid

import fakeredis
import jwt
import pytest

os.environ.setdefault("ACCESSRAG_JWT_SECRET", "test-secret-at-least-32-bytes-long-xx")
os.environ.setdefault("ACCESSRAG_EMBEDDER", "hashing")
os.environ.setdefault("ACCESSRAG_RERANKER", "lexical")

from accessrag.bus import InMemoryBus  # noqa: E402
from accessrag.cache import AnswerCache, RateLimiter  # noqa: E402
from accessrag.config import Settings  # noqa: E402
from accessrag.embeddings import HashingEmbedder, LexicalReranker  # noqa: E402
from accessrag.storage import MemoryStore  # noqa: E402

DB_URL = os.getenv("ACCESSRAG_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="set ACCESSRAG_TEST_DATABASE_URL to a Postgres with pgvector")


@pytest.fixture
def settings() -> Settings:
    return Settings(jwt_secret="test-secret-at-least-32-bytes-long-xx", embedder="hashing", reranker="lexical",
                    database_url=DB_URL or "postgresql://unused", rate_limit_per_minute=5)


def make_token(sub: str, groups: list[str], tenant: str = "acme", exp_in: int = 3600, **extra) -> str:
    claims = {"sub": sub, "tid": tenant, "groups": groups, "aud": "accessrag", "iss": "accessrag-dev",
              "iat": int(time.time()), "exp": int(time.time()) + exp_in, **extra}
    return jwt.encode(claims, "test-secret-at-least-32-bytes-long-xx", algorithm="HS256")


@pytest.fixture
def redis():
    return fakeredis.FakeRedis()


@pytest.fixture
def cache(redis):
    return AnswerCache(redis, ttl=60)


@pytest.fixture
def limiter(redis):
    return RateLimiter(redis, per_minute=5)


@pytest.fixture
def embedder():
    return HashingEmbedder(384)


@pytest.fixture
def reranker():
    return LexicalReranker()


@pytest.fixture
def objects():
    return MemoryStore()


@pytest.fixture
def bus():
    return InMemoryBus()


@pytest.fixture
def store():
    if not DB_URL:
        pytest.skip("no database")
    from accessrag.vectorstore import VectorStore

    vs = VectorStore(DB_URL)
    vs.migrate()
    return vs


@pytest.fixture
def tenant(store):
    t = f"t-{uuid.uuid4().hex[:8]}"
    yield t
    with store.tx() as conn:
        conn.execute("DELETE FROM documents WHERE tenant = %s", (t,))
