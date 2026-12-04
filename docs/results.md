# Measured results

Everything here was measured, and the command and raw output are in the repo.

**Environment (2026-12-04):** 2 vCPU Intel Xeon @ 2.10GHz cloud VM, Python 3.13, PostgreSQL 16 with pgvector 0.6.0 on the same machine.

## Access control fuzz test and retrieval benchmark

```bash
python benchmarks/acl_bench.py --docs 1000 --queries 1000
```

1,000 synthetic documents were spread over 8 groups, with about 20% shared by two groups, across 2 tenants. Personal data (emails, Indian phone numbers, PAN) was planted in them. All went through the real ingest pipeline into Postgres. Then 1,000 queries ran as users with random group memberships, and every returned chunk was checked against the document's real ACL.

| Metric | Result |
|---|---|
| Documents / chunks indexed | 1,000 / 5,037 |
| Chunks returned across 1,000 queries | 9,969 |
| **ACL leaks** (chunk from a document none of the user's groups can read) | **0** |
| **Tenant leaks** (chunk from the other tenant) | **0** |
| PII values redacted at ingest | 3,243 |
| **Stored chunks still containing raw PII** (full scan) | **0** |
| Hybrid search latency p50 / p95 (HNSW + full text + RRF + ACL filter) | 5.0 ms / 8.8 ms |
| Ingest throughput | 80 docs/s |

Raw output: [`benchmarks/results-2026-12-04.json`](../benchmarks/results-2026-12-04.json)

**What this does and doesn't show**
- **It shows the access filter holds.** Across about 10,000 returned chunks from random group combinations, none came from a document the user couldn't read, and none from another tenant. This doesn't depend on the embedding model, because the filter is in the SQL.
- **Latency and ingest speed are database cost only.** The benchmark uses the deterministic hashing embedder, so neither number includes model inference. With `bge-small` on CPU, embedding adds time per chunk at ingest and per query.

## Retrieval eval on the sample documents

```bash
python evals/run_eval.py --embedder hashing --reranker lexical
```

| Metric | Result (22 questions, 6 must be refused) |
|---|---|
| Hit rate / MRR | 1.00 / 1.00 |
| Refusal accuracy | 1.00 |
| ACL leaks | 0 |
| PII leaks | 0 |

The sample set is small, and these are the deterministic test models. CI also runs this eval with the production models (bge-small and the MiniLM cross-encoder) and uploads the results as the `eval-results` artifact.

## Test suite

44 tests, 29 of them against real Postgres with pgvector, plus a Kafka integration test against a real broker. All pass in CI on every push.
