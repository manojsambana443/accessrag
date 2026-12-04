from prometheus_client import Counter, Histogram

INGEST_EVENTS = Counter("accessrag_ingest_events_total", "Ingest events by type and outcome", ["type", "status"])
INGEST_SECONDS = Histogram("accessrag_ingest_seconds", "Time to process one ingest event",
                           buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60))
QUERIES = Counter("accessrag_queries_total", "Queries by answer mode", ["mode"])
QUERY_SECONDS = Histogram("accessrag_query_seconds", "Query latency by stage", ["stage"],
                          buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10))
CACHE = Counter("accessrag_cache_total", "Answer cache lookups", ["result"])
RATE_LIMITED = Counter("accessrag_rate_limited_total", "Requests rejected by the rate limiter")
LLM_TOKENS = Counter("accessrag_llm_tokens_total", "LLM tokens", ["provider", "kind"])
