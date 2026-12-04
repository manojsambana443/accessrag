-- AccessRAG schema. Applied by `python -m accessrag.migrate` (idempotent).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    tenant        text        NOT NULL,
    doc_id        text        NOT NULL,
    title         text,
    filename      text,
    s3_key        text,
    acl_groups    text[]      NOT NULL,
    content_hash  text,
    status        text        NOT NULL DEFAULT 'pending',
    chunk_count   int         NOT NULL DEFAULT 0,
    pii_redactions int        NOT NULL DEFAULT 0,
    error         text,
    uploaded_by   text,
    updated_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant, doc_id)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    tenant      text   NOT NULL,
    doc_id      text   NOT NULL,
    ordinal     int    NOT NULL,
    heading     text,
    text        text   NOT NULL,
    -- copied from the document so the ACL filter never needs a join at query time
    acl_groups  text[] NOT NULL,
    embedding   vector(384) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (
                    setweight(to_tsvector('english', coalesce(heading, '')), 'A') ||
                    setweight(to_tsvector('english', text), 'B')) STORED,
    FOREIGN KEY (tenant, doc_id) REFERENCES documents (tenant, doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_acl_gin ON chunks USING gin (acl_groups);
CREATE INDEX IF NOT EXISTS chunks_tenant_doc ON chunks (tenant, doc_id);

-- Kafka is at-least-once. Every event id is recorded in the same transaction as its
-- effect, so a redelivered event is detected and skipped.
CREATE TABLE IF NOT EXISTS processed_events (
    event_id     text PRIMARY KEY,
    processed_at timestamptz NOT NULL DEFAULT now()
);
