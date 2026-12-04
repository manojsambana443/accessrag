"""Redis answer cache and per-user rate limiting.

Cache key = tenant + tenant version + hash(sorted groups) + normalised question.
  * groups are part of the key, so two users with different access never share an answer
  * every successful ingest bumps the tenant version, so stale answers stop being served
    the moment a document changes, without scanning and deleting keys
"""

import hashlib
import json
import re
import time

from redis import Redis

from accessrag.metrics import CACHE, RATE_LIMITED
from accessrag.models import Answer, Principal


def normalise(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", q.lower())).strip()


class AnswerCache:
    def __init__(self, redis: Redis, ttl: int = 900, prefix: str = "accessrag"):
        self.r = redis
        self.ttl = ttl
        self.prefix = prefix

    def _version(self, tenant: str) -> int:
        return int(self.r.get(f"{self.prefix}:ver:{tenant}") or 0)

    def bump_tenant(self, tenant: str) -> None:
        self.r.incr(f"{self.prefix}:ver:{tenant}")

    def _key(self, p: Principal, question: str, top_k: int) -> str:
        groups = hashlib.sha256(",".join(sorted(p.groups)).encode()).hexdigest()[:16]
        q = hashlib.sha256(normalise(question).encode()).hexdigest()[:24]
        return f"{self.prefix}:ans:{p.tenant}:{self._version(p.tenant)}:{groups}:{top_k}:{q}"

    def get(self, p: Principal, question: str, top_k: int) -> Answer | None:
        raw = self.r.get(self._key(p, question, top_k))
        CACHE.labels("hit" if raw else "miss").inc()
        if not raw:
            return None
        ans = Answer.model_validate(json.loads(raw))
        ans.cached = True
        return ans

    def set(self, p: Principal, question: str, top_k: int, ans: Answer) -> None:
        if ans.mode == "refused":
            return  # don't pin a refusal; the document may be uploaded a minute later
        self.r.set(self._key(p, question, top_k), ans.model_dump_json(), ex=self.ttl)


class RateLimiter:
    """Fixed window per user per minute. Good enough to stop one client burning the LLM quota."""

    def __init__(self, redis: Redis, per_minute: int, prefix: str = "accessrag:rl"):
        self.r = redis
        self.limit = per_minute
        self.prefix = prefix

    def allow(self, p: Principal) -> bool:
        window = int(time.time() // 60)
        key = f"{self.prefix}:{p.tenant}:{p.sub}:{window}"
        pipe = self.r.pipeline()
        pipe.incr(key)
        pipe.expire(key, 70)
        count, _ = pipe.execute()
        if count > self.limit:
            RATE_LIMITED.inc()
            return False
        return True
