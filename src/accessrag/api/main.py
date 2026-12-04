import hashlib
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from accessrag.auth import current_principal, require_admin
from accessrag.bus import EventBus
from accessrag.cache import AnswerCache, RateLimiter
from accessrag.config import Settings, get_settings
from accessrag.deps import get_bus, get_cache, get_objects, get_qa, get_rate_limiter, get_store
from accessrag.ingest.parse import SUPPORTED
from accessrag.logsetup import setup_logging
from accessrag.metrics import QUERY_SECONDS
from accessrag.models import Answer, DocumentEvent, Principal, QueryRequest
from accessrag.qa import QAService
from accessrag.storage import ObjectStore
from accessrag.vectorstore import VectorStore

log = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_DOC_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}$")


@asynccontextmanager
async def lifespan(_: FastAPI):
    s = get_settings()
    setup_logging(s.log_level)
    if s.s3_endpoint_url:  # local MinIO: create the bucket on first start
        try:
            get_objects().ensure_bucket()  # type: ignore[attr-defined]
        except Exception:
            log.exception("could not ensure bucket")
    yield


app = FastAPI(title="AccessRAG", version="0.2.0", lifespan=lifespan)

PrincipalDep = Annotated[Principal, Depends(current_principal)]
StoreDep = Annotated[VectorStore, Depends(get_store)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


class UploadAccepted(BaseModel):
    doc_id: str
    event_id: str
    status: str = "pending"


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz(store: StoreDep) -> dict:
    try:
        store.ping()
    except Exception as exc:
        raise HTTPException(503, f"database not ready: {exc}") from exc
    return {"status": "ready"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/documents", status_code=status.HTTP_202_ACCEPTED, response_model=UploadAccepted)
def upload_document(
    p: PrincipalDep,
    store: StoreDep,
    settings: SettingsDep,
    objects: Annotated[ObjectStore, Depends(get_objects)],
    bus: Annotated[EventBus, Depends(get_bus)],
    file: Annotated[UploadFile, File()],
    acl_groups: Annotated[str, Form(description="comma separated groups allowed to read this document")],
    title: Annotated[str | None, Form()] = None,
    doc_id: Annotated[str | None, Form()] = None,
) -> UploadAccepted:
    """Store the file, then hand indexing to the ingest workers through Kafka.

    A non-admin can only share a document with groups they belong to themselves, so nobody
    can publish content into a group they aren't part of.
    """
    groups = sorted({g.strip() for g in acl_groups.split(",") if g.strip()})
    if not groups:
        raise HTTPException(422, "at least one acl group is required")
    if not p.admin and not set(groups) <= set(p.groups):
        raise HTTPException(403, "you can only share documents with groups you belong to")
    filename = file.filename or "upload.txt"
    if not filename.lower().endswith(SUPPORTED):
        raise HTTPException(415, f"supported types: {', '.join(SUPPORTED)}")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file larger than 10 MB")
    if not data:
        raise HTTPException(422, "empty file")

    doc_id = doc_id or re.sub(r"[^a-zA-Z0-9._-]", "-", filename.rsplit(".", 1)[0]).lower()[:100]
    if not _DOC_ID.match(doc_id):
        raise HTTPException(422, "invalid doc_id")
    existing = store.get_document(p.tenant, doc_id)
    if existing and not p.admin and existing["uploaded_by"] != p.sub:
        raise HTTPException(403, "document exists and belongs to someone else")

    digest = hashlib.sha256(data).hexdigest()[:16]
    key = f"{p.tenant}/{doc_id}/{digest}-{filename}"
    objects.put(key, data, file.content_type or "application/octet-stream")
    store.register_pending(p.tenant, doc_id, title, filename, key, groups, p.sub)

    event = DocumentEvent(event_id=str(uuid.uuid4()), type="upsert", tenant=p.tenant, doc_id=doc_id, s3_key=key,
                          filename=filename, acl_groups=groups, title=title, uploaded_by=p.sub)
    bus.publish(settings.kafka_topic, event)
    bus.flush()
    log.info("document accepted", extra={"ctx": {"doc_id": doc_id, "tenant": p.tenant, "bytes": len(data)}})
    return UploadAccepted(doc_id=doc_id, event_id=event.event_id)


@app.delete("/v1/documents/{doc_id}", status_code=status.HTTP_202_ACCEPTED)
def delete_document(doc_id: str, p: Annotated[Principal, Depends(require_admin)], store: StoreDep,
                    settings: SettingsDep, bus: Annotated[EventBus, Depends(get_bus)]) -> dict:
    if store.get_document(p.tenant, doc_id) is None:
        raise HTTPException(404, "document not found")
    event = DocumentEvent(event_id=str(uuid.uuid4()), type="delete", tenant=p.tenant, doc_id=doc_id,
                          uploaded_by=p.sub)
    bus.publish(settings.kafka_topic, event)
    bus.flush()
    return {"doc_id": doc_id, "event_id": event.event_id, "status": "delete_queued"}


@app.get("/v1/documents")
def list_documents(p: PrincipalDep, store: StoreDep) -> list[dict]:
    return store.list_documents(p.tenant, None if p.admin else p.groups)


@app.get("/v1/documents/{doc_id}")
def get_document(doc_id: str, p: PrincipalDep, store: StoreDep) -> dict:
    doc = store.get_document(p.tenant, doc_id)
    # 404 rather than 403 for documents the caller can't see: don't confirm they exist
    if doc is None or (not p.admin and not set(doc["acl_groups"]) & set(p.groups)):
        raise HTTPException(404, "document not found")
    return {k: doc[k] for k in ("doc_id", "title", "filename", "status", "chunk_count", "pii_redactions",
                                "acl_groups", "updated_at", "error")}


@app.post("/v1/query", response_model=Answer)
def query(
    req: QueryRequest,
    p: PrincipalDep,
    qa: Annotated[QAService, Depends(get_qa)],
    cache: Annotated[AnswerCache, Depends(get_cache)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    settings: SettingsDep,
) -> Answer:
    if not limiter.allow(p):
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "60"})
    top_k = req.top_k or settings.top_k
    t0 = time.perf_counter()
    cached = cache.get(p, req.question, top_k)
    if cached:
        return cached
    ans = qa.answer(p, req.question, top_k)
    cache.set(p, req.question, top_k, ans)
    QUERY_SECONDS.labels("total").observe(time.perf_counter() - t0)
    return ans
