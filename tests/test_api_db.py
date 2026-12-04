"""API flow against a real Postgres: upload -> event -> ingest -> query as different users."""

import pytest
from fastapi.testclient import TestClient

from accessrag import deps
from accessrag.api.main import app
from accessrag.config import get_settings
from accessrag.ingest.pipeline import IngestPipeline
from accessrag.qa import QAService
from tests.conftest import make_token


@pytest.fixture
def client(store, objects, bus, cache, limiter, embedder, reranker, settings, tenant):
    qa = QAService(settings, store, embedder, reranker, providers=[])
    app.dependency_overrides.update({
        deps.get_store: lambda: store, deps.get_objects: lambda: objects, deps.get_bus: lambda: bus,
        deps.get_cache: lambda: cache, deps.get_rate_limiter: lambda: limiter, deps.get_qa: lambda: qa,
        get_settings: lambda: settings,
    })
    pipeline = IngestPipeline(store, objects, embedder, bus, settings.kafka_dlq_topic, cache=cache)

    def process():
        for ev in bus.drain(settings.kafka_topic):
            pipeline.handle(ev)

    c = TestClient(app)
    c.process = process  # type: ignore[attr-defined]
    c.tenant = tenant  # type: ignore[attr-defined]
    yield c
    app.dependency_overrides.clear()


def H(c, sub, groups):
    return {"Authorization": f"Bearer {make_token(sub, groups, tenant=c.tenant)}"}


SALARY = ("salary.md", b"# Compensation\n## Bands\nL3 Senior Engineer salary band is INR 25 to 40 lakh per year.\n",
          "text/markdown")


def test_upload_index_and_query_with_acl(client):
    admin = H(client, "admin", ["rag-admins"])
    r = client.post("/v1/documents", headers=admin, files={"file": SALARY}, data={"acl_groups": "hr"})
    assert r.status_code == 202
    doc_id = r.json()["doc_id"]
    assert client.get(f"/v1/documents/{doc_id}", headers=admin).json()["status"] == "pending"

    client.process()
    assert client.get(f"/v1/documents/{doc_id}", headers=admin).json()["status"] == "indexed"

    q = {"question": "What is the L3 senior engineer salary band?"}
    hr = client.post("/v1/query", headers=H(client, "priya", ["hr"]), json=q).json()
    eng = client.post("/v1/query", headers=H(client, "arjun", ["engineering"]), json=q).json()
    assert hr["grounded"] and hr["citations"][0]["doc_id"] == doc_id and "25 to 40" in hr["answer"]
    assert eng["mode"] == "refused"
    # an engineer can't even confirm the document exists
    assert client.get(f"/v1/documents/{doc_id}", headers=H(client, "arjun", ["engineering"])).status_code == 404


def test_cannot_share_into_groups_you_are_not_in(client):
    r = client.post("/v1/documents", headers=H(client, "arjun", ["engineering"]), files={"file": SALARY},
                    data={"acl_groups": "hr"})
    assert r.status_code == 403


def test_second_identical_query_served_from_cache_until_reindex(client):
    admin = H(client, "admin", ["rag-admins"])
    client.post("/v1/documents", headers=admin, files={"file": SALARY}, data={"acl_groups": "hr"})
    client.process()
    hdr, q = H(client, "priya", ["hr"]), {"question": "L3 salary band?"}
    assert client.post("/v1/query", headers=hdr, json=q).json()["cached"] is False
    assert client.post("/v1/query", headers=hdr, json=q).json()["cached"] is True
    client.post("/v1/documents", headers=admin, files={"file": ("salary.md", SALARY[1] + b"Updated.\n")},
                data={"acl_groups": "hr", "doc_id": "salary"})
    client.process()
    assert client.post("/v1/query", headers=hdr, json=q).json()["cached"] is False


def test_rate_limit_returns_429(client):
    hdr = H(client, "spammer", ["hr"])
    codes = [client.post("/v1/query", headers=hdr, json={"question": "anything?"}).status_code for _ in range(6)]
    assert codes[-1] == 429


def test_delete_requires_admin_and_removes_answers(client):
    admin = H(client, "admin", ["rag-admins"])
    doc_id = client.post("/v1/documents", headers=admin, files={"file": SALARY}, data={"acl_groups": "hr"}).json()[
        "doc_id"]
    client.process()
    assert client.delete(f"/v1/documents/{doc_id}", headers=H(client, "priya", ["hr"])).status_code == 403
    assert client.delete(f"/v1/documents/{doc_id}", headers=admin).status_code == 202
    client.process()
    ans = client.post("/v1/query", headers=H(client, "priya", ["hr"]), json={"question": "L3 salary band?"}).json()
    assert ans["mode"] == "refused"


def test_unsupported_and_oversized_uploads(client):
    admin = H(client, "admin", ["rag-admins"])
    assert client.post("/v1/documents", headers=admin, files={"file": ("x.exe", b"MZ")},
                       data={"acl_groups": "hr"}).status_code == 415
    big = ("big.txt", b"a" * (10 * 1024 * 1024 + 1))
    r = client.post("/v1/documents", headers=admin, files={"file": big}, data={"acl_groups": "hr"})
    assert r.status_code == 413


def test_missing_token(client):
    assert client.post("/v1/query", json={"question": "hello?"}).status_code == 401
