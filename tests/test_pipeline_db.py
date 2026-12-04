"""Ingestion against a real Postgres with pgvector (skipped without ACCESSRAG_TEST_DATABASE_URL)."""

import uuid

from accessrag.ingest.pipeline import IngestPipeline
from accessrag.models import DocumentEvent, Principal
from accessrag.qa import QAService

LEAVE = b"""# Leave policy
## Annual leave
Every employee gets 24 days of paid annual leave per year. Contact hr@acme.in or +91 98765 43210.
## Carry forward
Up to 10 unused annual leave days can be carried forward to the next year.
"""
SALARY = b"""# Compensation
## Bands
L3 Senior Engineer salary band is INR 25 to 40 lakh per year.
"""


class CountingEmbedder:
    def __init__(self, inner):
        self.inner, self.dim, self.calls = inner, inner.dim, 0

    def embed_documents(self, texts):
        self.calls += 1
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.inner.embed_query(text)


def _upsert(store, objects, tenant, doc_id, data, groups, filename="doc.md"):
    key = f"{tenant}/{doc_id}/{uuid.uuid4().hex[:6]}"
    objects.put(key, data, "text/markdown")
    store.register_pending(tenant, doc_id, doc_id, filename, key, groups, "tester")
    return DocumentEvent(event_id=str(uuid.uuid4()), type="upsert", tenant=tenant, doc_id=doc_id, s3_key=key,
                         filename=filename, acl_groups=groups)


def _pipeline(store, objects, embedder, bus, **kw):
    return IngestPipeline(store, objects, embedder, bus, "dlq", sleep=lambda s: None, **kw)


def test_ingest_redacts_pii_and_indexes(store, objects, bus, embedder, tenant):
    pipe = _pipeline(store, objects, embedder, bus)
    res = pipe.handle(_upsert(store, objects, tenant, "leave", LEAVE, ["all-employees"]))
    assert res.status == "indexed" and res.chunks == 2 and res.redactions == 2
    doc = store.get_document(tenant, "leave")
    assert doc["status"] == "indexed" and doc["pii_redactions"] == 2
    with store.pool.connection() as c:
        texts = [r["text"] for r in c.execute("SELECT text FROM chunks WHERE tenant=%s", (tenant,))]
    assert not any("hr@acme.in" in t or "98765" in t for t in texts)


def test_duplicate_event_is_skipped(store, objects, bus, embedder, tenant):
    pipe = _pipeline(store, objects, embedder, bus)
    ev = _upsert(store, objects, tenant, "leave", LEAVE, ["all-employees"])
    assert pipe.handle(ev).status == "indexed"
    assert pipe.handle(ev).status == "duplicate_event"


def test_same_content_reupload_skips_embedding_but_syncs_acl(store, objects, bus, embedder, tenant):
    counting = CountingEmbedder(embedder)
    pipe = _pipeline(store, objects, counting, bus)
    pipe.handle(_upsert(store, objects, tenant, "salary", SALARY, ["hr"]))
    res = pipe.handle(_upsert(store, objects, tenant, "salary", SALARY, ["hr", "leadership"]))
    assert res.status == "acl_updated" and counting.calls == 1
    with store.pool.connection() as c:
        acls = {tuple(r["acl_groups"]) for r in c.execute("SELECT acl_groups FROM chunks WHERE tenant=%s", (tenant,))}
    assert acls == {("hr", "leadership")}


def test_acl_filter_happens_in_sql(store, objects, bus, embedder, reranker, settings, tenant):
    pipe = _pipeline(store, objects, embedder, bus)
    pipe.handle(_upsert(store, objects, tenant, "leave", LEAVE, ["all-employees"]))
    pipe.handle(_upsert(store, objects, tenant, "salary", SALARY, ["hr"]))
    qa = QAService(settings, store, embedder, reranker, providers=[])
    q = "What is the L3 senior engineer salary band?"
    hr = qa.retrieve(Principal(sub="a", tenant=tenant, groups=["all-employees", "hr"]), q, 5)
    eng = qa.retrieve(Principal(sub="b", tenant=tenant, groups=["all-employees", "engineering"]), q, 5)
    other_tenant = qa.retrieve(Principal(sub="c", tenant="someone-else", groups=["hr"]), q, 5)
    assert hr[0].doc_id == "salary"
    assert all(c.doc_id != "salary" for c in eng)
    assert other_tenant == []
    assert qa.answer(Principal(sub="b", tenant=tenant, groups=["engineering"]), q).mode == "refused"


def test_delete_removes_chunks(store, objects, bus, embedder, tenant):
    pipe = _pipeline(store, objects, embedder, bus)
    pipe.handle(_upsert(store, objects, tenant, "leave", LEAVE, ["all-employees"]))
    res = pipe.handle(DocumentEvent(event_id=str(uuid.uuid4()), type="delete", tenant=tenant, doc_id="leave"))
    assert res.status == "deleted"
    with store.pool.connection() as c:
        assert c.execute("SELECT count(*) AS n FROM chunks WHERE tenant=%s", (tenant,)).fetchone()["n"] == 0


def test_bad_file_goes_to_dlq_without_retries(store, objects, bus, embedder, tenant):
    pipe = _pipeline(store, objects, embedder, bus)
    res = pipe.handle(_upsert(store, objects, tenant, "bin", b"\x00\x01", ["hr"], filename="tool.exe"))
    assert res.status == "dead_lettered"
    assert len(bus.drain("dlq")) == 1
    assert store.get_document(tenant, "bin")["status"] == "failed"


def test_transient_error_retried_then_succeeds(store, objects, bus, embedder, tenant):
    class Flaky:
        dim = 384
        fails = 2

        def embed_documents(self, texts):
            if Flaky.fails:
                Flaky.fails -= 1
                raise ConnectionError("embedding model not ready")
            return embedder.embed_documents(texts)

    pipe = _pipeline(store, objects, Flaky(), bus, max_attempts=4)
    assert pipe.handle(_upsert(store, objects, tenant, "leave", LEAVE, ["hr"])).status == "indexed"
    assert bus.drain("dlq") == []


def test_transient_errors_exhausted_go_to_dlq(store, objects, bus, embedder, tenant):
    class Down:
        dim = 384

        def embed_documents(self, texts):
            raise ConnectionError("down")

    pipe = _pipeline(store, objects, Down(), bus, max_attempts=3)
    assert pipe.handle(_upsert(store, objects, tenant, "leave", LEAVE, ["hr"])).status == "dead_lettered"
    dead = bus.drain("dlq")
    assert len(dead) == 1 and dead[0].attempt == 2
