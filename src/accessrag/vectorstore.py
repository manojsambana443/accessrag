"""Postgres + pgvector storage: documents, chunks, hybrid search with the ACL filter in SQL.

The access check lives in the WHERE clause of the retrieval query, not in Python after
retrieval. Chunks a user can't see are never read, never ranked and never reach the LLM,
so there is nothing to leak through the prompt.
"""

from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from accessrag.models import Chunk, DocStatus, RetrievedChunk

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"


def vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


# Reciprocal rank fusion of vector and keyword results, both pre-filtered by tenant + ACL.
# k=60 is the constant from the original RRF paper.
HYBRID_SQL = """
WITH vec AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(q)s::vector) AS r
    FROM chunks
    WHERE tenant = %(tenant)s AND acl_groups && %(groups)s
    ORDER BY embedding <=> %(q)s::vector
    LIMIT %(k)s
),
kw AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, query) DESC) AS r
    FROM chunks, websearch_to_tsquery('english', %(text)s) AS query
    WHERE tenant = %(tenant)s AND acl_groups && %(groups)s AND tsv @@ query
    ORDER BY ts_rank_cd(tsv, query) DESC
    LIMIT %(k)s
),
fused AS (
    SELECT coalesce(vec.id, kw.id) AS id,
           coalesce(1.0 / (60 + vec.r), 0) + coalesce(1.0 / (60 + kw.r), 0) AS score
    FROM vec FULL OUTER JOIN kw ON vec.id = kw.id
)
SELECT c.id AS chunk_id, c.doc_id, d.title, c.heading, c.text, f.score
FROM fused f
JOIN chunks c ON c.id = f.id
JOIN documents d ON d.tenant = c.tenant AND d.doc_id = c.doc_id
ORDER BY f.score DESC
LIMIT %(k)s
"""


class VectorStore:
    def __init__(self, dsn: str, min_size: int = 1, max_size: int = 10):
        self.pool = ConnectionPool(dsn, min_size=min_size, max_size=max_size, open=True,
                                   kwargs={"row_factory": dict_row})

    def migrate(self) -> None:
        with self.pool.connection() as conn:
            for f in sorted(MIGRATIONS.glob("*.sql")):
                conn.execute(f.read_text())

    @contextmanager
    def tx(self):
        with self.pool.connection() as conn, conn.transaction():
            yield conn

    # ---------------- ingestion ----------------

    def event_seen(self, conn: psycopg.Connection, event_id: str) -> bool:
        row = conn.execute(
            "INSERT INTO processed_events (event_id) VALUES (%s) ON CONFLICT DO NOTHING RETURNING event_id",
            (event_id,),
        ).fetchone()
        return row is None

    def get_document(self, tenant: str, doc_id: str, conn: psycopg.Connection | None = None) -> dict | None:
        q = "SELECT * FROM documents WHERE tenant = %s AND doc_id = %s"
        if conn is not None:
            return conn.execute(q, (tenant, doc_id)).fetchone()
        with self.pool.connection() as c:
            return c.execute(q, (tenant, doc_id)).fetchone()

    def register_pending(self, tenant: str, doc_id: str, title: str | None, filename: str, s3_key: str,
                         acl_groups: list[str], uploaded_by: str) -> None:
        with self.tx() as conn:
            conn.execute(
                """INSERT INTO documents (tenant, doc_id, title, filename, s3_key, acl_groups, status, uploaded_by)
                   VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s)
                   ON CONFLICT (tenant, doc_id) DO UPDATE SET status = 'pending', title = EXCLUDED.title,
                     filename = EXCLUDED.filename, s3_key = EXCLUDED.s3_key, acl_groups = EXCLUDED.acl_groups,
                     uploaded_by = EXCLUDED.uploaded_by, error = NULL, updated_at = now()""",
                (tenant, doc_id, title, filename, s3_key, acl_groups, uploaded_by),
            )

    def replace_chunks(self, conn: psycopg.Connection, tenant: str, doc_id: str, title: str | None,
                       acl_groups: list[str], content_hash: str, chunks: list[Chunk],
                       embeddings: list[list[float]]) -> None:
        """Swap a document's chunks in one transaction: readers see either the old version or
        the new one, never half of each."""
        conn.execute("DELETE FROM chunks WHERE tenant = %s AND doc_id = %s", (tenant, doc_id))
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (tenant, doc_id, ordinal, heading, text, acl_groups, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s::vector)""",
                [(tenant, doc_id, c.ordinal, c.heading, c.text, acl_groups, vec_literal(e))
                 for c, e in zip(chunks, embeddings, strict=True)],
            )
        conn.execute(
            """UPDATE documents SET status = %s, content_hash = %s, chunk_count = %s, pii_redactions = %s,
                 acl_groups = %s, title = coalesce(%s, title), error = NULL, updated_at = now()
               WHERE tenant = %s AND doc_id = %s""",
            (DocStatus.INDEXED.value, content_hash, len(chunks), sum(c.pii_redactions for c in chunks),
             acl_groups, title, tenant, doc_id),
        )

    def update_acl_only(self, conn: psycopg.Connection, tenant: str, doc_id: str, acl_groups: list[str]) -> bool:
        """Sync ACLs onto existing chunks. Returns True if any chunk's access actually changed."""
        cur = conn.execute("UPDATE chunks SET acl_groups = %s WHERE tenant = %s AND doc_id = %s "
                           "AND acl_groups IS DISTINCT FROM %s", (acl_groups, tenant, doc_id, acl_groups))
        changed = cur.rowcount > 0
        conn.execute("""UPDATE documents SET acl_groups = %s, status = %s, updated_at = now()
                        WHERE tenant = %s AND doc_id = %s""",
                     (acl_groups, DocStatus.UNCHANGED.value, tenant, doc_id))
        return changed

    def mark_status(self, tenant: str, doc_id: str, status: DocStatus, error: str | None = None) -> None:
        with self.tx() as conn:
            conn.execute("UPDATE documents SET status = %s, error = %s, updated_at = now() "
                         "WHERE tenant = %s AND doc_id = %s", (status.value, error, tenant, doc_id))

    def delete_document(self, conn: psycopg.Connection, tenant: str, doc_id: str) -> None:
        conn.execute("DELETE FROM chunks WHERE tenant = %s AND doc_id = %s", (tenant, doc_id))
        conn.execute("UPDATE documents SET status = %s, chunk_count = 0, updated_at = now() "
                     "WHERE tenant = %s AND doc_id = %s", (DocStatus.DELETED.value, tenant, doc_id))

    # ---------------- retrieval ----------------

    def hybrid_search(self, tenant: str, groups: list[str], query_text: str, query_vec: list[float],
                      k: int) -> list[RetrievedChunk]:
        if not groups:
            return []
        with self.pool.connection() as conn:
            # Filtered HNSW search can return fewer than k rows when most rows are filtered out.
            # A wider candidate list makes that less likely.
            conn.execute("SET hnsw.ef_search = 200")
            rows = conn.execute(HYBRID_SQL, {"tenant": tenant, "groups": groups, "text": query_text,
                                             "q": vec_literal(query_vec), "k": k}).fetchall()
        return [RetrievedChunk(**{**r, "score": float(r["score"])}) for r in rows]

    def list_documents(self, tenant: str, groups: list[str] | None) -> list[dict[str, Any]]:
        q = ("SELECT doc_id, title, filename, status, chunk_count, pii_redactions, acl_groups, updated_at, error "
             "FROM documents WHERE tenant = %s")
        params: list[Any] = [tenant]
        if groups is not None:
            q += " AND acl_groups && %s"
            params.append(groups)
        with self.pool.connection() as conn:
            return conn.execute(q + " ORDER BY updated_at DESC LIMIT 200", params).fetchall()

    def ping(self) -> None:
        with self.pool.connection() as conn:
            conn.execute("SELECT 1")
