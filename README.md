# AccessRAG

[![ci](https://github.com/manojsambana443/accessrag/actions/workflows/ci.yml/badge.svg)](https://github.com/manojsambana443/accessrag/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![postgres](https://img.shields.io/badge/vector%20store-pgvector-336791)
![kafka](https://img.shields.io/badge/ingestion-Kafka-231f20)

**Permission-aware RAG for internal documents.** Users only get answers from documents their groups are allowed to read.

Most RAG demos index everything into one vector store and let anyone ask anything. In a real company, an engineer asking about salary bands must not get an answer built from the HR compensation sheet. AccessRAG takes each user's groups from a verified JWT, the same `groups` claim Entra ID or Okta issues. It applies them **inside the retrieval SQL**, so restricted chunks are never retrieved, never ranked, and never reach the LLM.

```text
$ python scripts/demo.py
Q: What is the salary band for an L3 senior engineer?
  Priya (HR)            [extractive] ... L3 Senior Engineer: INR 25 to 40 lakh per year. [1]  (sources: compensation-bands-2026)
  Arjun (Engineering)   [refused] I couldn't find this in the documents you have access to.  (sources: -)
  Kavya (Finance)       [refused] I couldn't find this in the documents you have access to.  (sources: -)

Q: How fast must a SEV1 page be acknowledged?
  Priya (HR)            [refused] I couldn't find this in the documents you have access to.  (sources: -)
  Arjun (Engineering)   [extractive] SEV1 pages must be acknowledged within 5 minutes and an incident channel opened within 10 minutes. ...  (sources: oncall-handbook)
  Kavya (Finance)       [refused] I couldn't find this in the documents you have access to.  (sources: -)
```

**Measured:** in a fuzz test of 1,000 documents across 8 groups and 2 tenants, 1,000 queries as users with random group memberships returned 9,969 chunks with **0 ACL leaks and 0 tenant leaks**. A full scan of 5,037 stored chunks found **0 raw PII**. Hybrid search p95 was 8.8 ms. Method and caveats are in [docs/results.md](docs/results.md).

These answers are extractive because no LLM key was set. With a Groq or Gemini key, the answers are generated, and every claim is cited.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        U([uploader]) -->|multipart + acl_groups| API[FastAPI]
        API -->|raw file| S3[(S3 / MinIO)]
        API -->|event key = tenant:doc_id| K[[Kafka<br/>documents.events]]
        K --> W1[ingest worker]
        K --> W2[ingest worker]
        W1 & W2 -->|parse, chunk, redact PII,<br/>embed, swap chunks| PG[(Postgres<br/>pgvector + FTS)]
        W1 & W2 -.->|after retries| DLQ[[documents.events.dlq]]
    end
    subgraph Query
        Q([employee + JWT]) --> API2[FastAPI]
        API2 --> RL{rate limit}
        RL --> C[(Redis cache<br/>scoped by groups)]
        C -->|miss| HS[hybrid search<br/>ACL filter in SQL]
        HS --> PG
        HS --> RR[cross-encoder rerank]
        RR --> ANS[cited answer<br/>or refusal]
    end
```

### The retrieval query

Vector search, keyword search and their fusion run as **one SQL statement**, and both searches are pre-filtered by tenant and ACL:

```sql
WITH vec AS (       -- pgvector HNSW, cosine
  SELECT id, row_number() OVER (ORDER BY embedding <=> $q) AS r
  FROM chunks WHERE tenant = $tenant AND acl_groups && $user_groups
  ORDER BY embedding <=> $q LIMIT 30),
kw AS (             -- Postgres full text, headings weighted higher
  SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, query) DESC) AS r
  FROM chunks, websearch_to_tsquery('english', $text) query
  WHERE tenant = $tenant AND acl_groups && $user_groups AND tsv @@ query
  ORDER BY ts_rank_cd(tsv, query) DESC LIMIT 30)
SELECT ... coalesce(1.0/(60 + vec.r), 0) + coalesce(1.0/(60 + kw.r), 0) AS score   -- reciprocal rank fusion
FROM vec FULL OUTER JOIN kw ...
```

The top candidates are then reranked with a cross-encoder (`ms-marco-MiniLM-L-6-v2`). Anything below the score threshold doesn't count as evidence.

---

## Design decisions

**Security**
- **ACL enforced in SQL, not after retrieval.** Post-filtering in Python means restricted chunks are still loaded and ranked, and one bug away from the prompt. Here they're excluded by the `WHERE` clause. `acl_groups` is copied onto every chunk, so the filter needs no join, and it has its own GIN index.
- **No existence leaks.**
  - A user without access gets the same refusal as for a question that has no answer anywhere.
  - `GET /v1/documents/{id}` returns 404, not 403, for a document you can't see.
- **No group escalation on upload.** Non-admins can only share a document with groups they belong to themselves.
- **PII removed before embedding.**
  - Once a phone number is inside a chunk, anyone with access to that chunk can pull it out with the right question, so redaction happens first.
  - It covers emails, Indian and US phone numbers, PAN, Aadhaar, SSN, IFSC, and card numbers. Card numbers are Luhn checked, so order numbers survive.

**Ingestion**
- **Ordering.** Events are keyed by `tenant:doc_id`. All events for one document land on one partition and are processed in order, so an upsert can never overtake a delete.
- **At-least-once delivery, made safe.**
  - Auto commit is off. The offset is committed only after the Postgres transaction commits.
  - Each event id is inserted into `processed_events` in that same transaction, so a redelivered event is detected and skipped.
- **Content-hash change detection.** Re-uploading identical content skips parsing and embedding, and only syncs the ACL if it changed.
- **Atomic re-index.** A document's old chunks are deleted and new ones inserted in one transaction. Readers see the old version or the new one, never half of each.
- **Failure classes.**
  - Permanent errors (unsupported or corrupt file, no text) go straight to the DLQ topic.
  - Transient errors (database, S3, model) are retried with exponential backoff, then dead-lettered.
  - Either way, the document is marked `failed` with the reason, visible through the API.

**Query path**
- **Cache that can't leak across users.**
  - The key includes the tenant, a hash of the user's sorted groups, and the normalised question.
  - Every successful ingest bumps a per-tenant version that is part of the key, so edited documents never serve stale answers, and no key scanning is needed.
  - Refusals are never cached.
- **Grounded answers.**
  - The model must cite numbered sources, and citations to sources that weren't provided are stripped.
  - An answer that claims to be grounded but cites nothing real is discarded.
  - If the model says the answer isn't grounded, the user gets a refusal.
  - If the LLM fails, the user gets an extractive answer from the best chunk instead.

**Models**
- **Run locally.**
  - `bge-small-en-v1.5` for embeddings and a MiniLM cross-encoder for reranking, both run on CPU through fastembed (ONNX, no PyTorch).
  - Both models are baked into the image: no per-query embedding cost, and no internet egress needed at runtime.

---

## Quick start

```bash
git clone https://github.com/manojsambana443/accessrag && cd accessrag
cp .env.example .env              # optional: free Groq or Gemini key for generated answers
docker compose up --build -d      # API, 2 ingest workers, Redpanda (Kafka API), Postgres+pgvector, Redis, MinIO (S3 API)
python scripts/demo.py            # uploads sample_docs/ with ACLs, asks questions as HR, Engineering and Finance users
```

Get a token for your own requests:

```bash
TOKEN=$(python scripts/mint_token.py --sub me --groups hr,all-employees)
curl -s localhost:8000/v1/query -H "Authorization: Bearer $TOKEN" \
     -H 'content-type: application/json' -d '{"question": "How many leave days can I carry forward?"}'
```

### API

| Method | Path | Who | Purpose |
|---|---|---|---|
| POST | `/v1/documents` | any user | Multipart upload with `acl_groups`. Returns 202, indexing is async |
| GET | `/v1/documents` | any user | Documents you can see, with status, chunk count and PII redaction count |
| GET | `/v1/documents/{id}` | any user | 404 if you can't see it |
| DELETE | `/v1/documents/{id}` | admin | Queues a delete event |
| POST | `/v1/query` | any user | Answer with citations, `mode` (llm, extractive or refused) and `cached` |
| GET | `/healthz`, `/readyz`, `/metrics` | | Probes and Prometheus metrics |

---

## Testing and evaluation

```bash
pip install -r requirements-dev.txt
pytest -q                                                       # unit tests
ACCESSRAG_TEST_DATABASE_URL=postgresql://... pytest -q          # + pipeline and API tests on real Postgres + pgvector
ACCESSRAG_IT_KAFKA=localhost:19092 pytest tests/integration -q  # Kafka ordering and offset commit
python evals/run_eval.py                                        # retrieval eval with the production models
```

**Database tests** run the real schema, HNSW index and hybrid SQL against Postgres with pgvector. They cover:
- ACL isolation across groups and tenants
- PII redaction
- duplicate events
- unchanged re-uploads, including an embed-call counter
- ACL-only changes
- deletes
- DLQ routing for permanent and transient failures
- cache invalidation after a re-index

**The eval set** ([`evals/golden_qa.jsonl`](evals/golden_qa.jsonl)) has 22 questions asked as users with different groups. Six of them must be refused: the answer only exists in a document the user can't read, or nowhere at all.

| Metric | Meaning | CI gate |
|---|---|---|
| hit rate, MRR | expected document is retrieved, and how high | hit rate ≥ 0.9 |
| refusal accuracy | restricted or unanswerable questions are refused | ≥ 0.9 |
| ACL leaks | chunks returned from a document the user can't read | must be 0 |
| PII leaks | raw emails, phone numbers or PAN in returned chunks | must be 0 |

The gated run uses deterministic test models, so CI is reproducible. A second CI step runs the eval with the production models and uploads the results. It's report-only while the cross-encoder threshold is tuned on this set.

---

## Deploying to AWS

`infra/terraform` creates:
- the documents bucket: private, versioned, encrypted, with old versions expiring
- an ECR repository
- an IRSA role, so pods use S3 without static keys

The service runs on an existing EKS cluster, for example the one from [OpsPilot](https://github.com/manojsambana443/opspilot). Pass in that cluster's OIDC provider ARN.

`deploy/helm/accessrag` deploys:
- a pre-upgrade **migration Job**
- the **API**
- the **ingest workers**, scaled by **KEDA on consumer group lag** (capped at the partition count)

For production auth, set `ACCESSRAG_JWT_JWKS_URL` to the Entra ID or Okta JWKS endpoint, and tokens are verified with RS256. Kafka runs in-cluster with Strimzi; Amazon MSK works with only a bootstrap address change.

## Project layout

```text
src/accessrag/
├── api/main.py            upload, list, delete, query, probes
├── auth.py                JWT verification: HS256 locally, RS256 + JWKS for Entra ID / Okta
├── ingest/pipeline.py     ingest steps, idempotency, retries, DLQ
├── ingest/chunker.py      heading-aware chunking with sentence overlap
├── ingest/pii.py          PII redaction
├── ingest/worker.py       Kafka consumer entry point
├── vectorstore.py         hybrid search SQL with the ACL filter, atomic chunk swap
├── qa.py                  rerank, cited answers, refusal, extractive fallback
├── cache.py               group-scoped answer cache, per-user rate limiter
└── bus.py                 Kafka producer (acks=all, idempotent) and consumer (manual commits)
migrations/                schema: HNSW, weighted full text, GIN on ACL groups
evals/                     golden questions and eval runner
sample_docs/               six company documents with different access groups
```

## Next steps

- **Streaming answers** over SSE.
- **Permission sync from Entra ID groups** through Microsoft Graph, instead of ACLs set at upload time.
- **An LLM-judged faithfulness score** in the eval.
