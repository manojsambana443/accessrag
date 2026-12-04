"""Turns one DocumentEvent into indexed chunks.

    upsert:  download from S3 -> extract text -> content hash -> (unchanged? stop)
             -> chunk -> redact PII -> embed -> swap chunks in one transaction
    delete:  remove chunks, mark document deleted

Idempotency has two layers:
  * processed_events: the same event delivered twice is skipped
  * content hash: a re-upload of identical content skips embedding, only the ACL is synced
Errors are split into permanent (bad file, nothing to retry) and transient (database or S3
blip), and only transient ones are retried. After the last attempt the event goes to the DLQ
topic with the error attached.
"""

import hashlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from accessrag.bus import EventBus
from accessrag.cache import AnswerCache
from accessrag.embeddings import Embedder
from accessrag.ingest.chunker import chunk_text
from accessrag.ingest.parse import UnsupportedFileType, extract_text
from accessrag.ingest.pii import redact
from accessrag.metrics import INGEST_EVENTS, INGEST_SECONDS
from accessrag.models import Chunk, DocStatus, DocumentEvent
from accessrag.storage import ObjectStore
from accessrag.vectorstore import VectorStore

log = logging.getLogger(__name__)


class PermanentError(Exception):
    """Retrying won't help: unsupported type, empty document, corrupt file."""


@dataclass
class IngestResult:
    status: str
    chunks: int = 0
    redactions: int = 0


class IngestPipeline:
    def __init__(self, store: VectorStore, objects: ObjectStore, embedder: Embedder, bus: EventBus,
                 dlq_topic: str, cache: AnswerCache | None = None, chunk_size: int = 180,
                 chunk_overlap: int = 30, max_attempts: int = 4, sleep: Callable[[float], None] = time.sleep):
        self.store = store
        self.objects = objects
        self.embedder = embedder
        self.bus = bus
        self.dlq_topic = dlq_topic
        self.cache = cache
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_attempts = max_attempts
        self.sleep = sleep

    def handle(self, event: DocumentEvent) -> IngestResult:
        """Process with retries. Never raises: a failed event ends up in the DLQ."""
        ctx = {"event_id": event.event_id, "doc_id": event.doc_id, "tenant": event.tenant, "type": event.type}
        for attempt in range(1, self.max_attempts + 1):
            start = time.perf_counter()
            try:
                result = self._process(event)
                INGEST_EVENTS.labels(event.type, result.status).inc()
                INGEST_SECONDS.observe(time.perf_counter() - start)
                log.info("event processed", extra={"ctx": {**ctx, "status": result.status, "chunks": result.chunks,
                                                           "redactions": result.redactions}})
                if self.cache and result.status in ("indexed", "deleted", "acl_updated"):
                    self.cache.bump_tenant(event.tenant)  # answers may have changed
                return result
            except PermanentError as exc:
                return self._dead_letter(event, f"permanent: {exc}", ctx)
            except Exception as exc:
                log.warning("transient ingest error", extra={"ctx": {**ctx, "attempt": attempt, "error": str(exc)}})
                if attempt == self.max_attempts:
                    return self._dead_letter(event, f"transient, {attempt} attempts: {exc}", ctx)
                self.sleep(min(2 ** attempt, 30))  # 2s, 4s, 8s
        raise AssertionError("unreachable")

    def _dead_letter(self, event: DocumentEvent, reason: str, ctx: dict) -> IngestResult:
        log.error("event sent to DLQ", extra={"ctx": {**ctx, "reason": reason}})
        INGEST_EVENTS.labels(event.type, "dead_lettered").inc()
        try:
            self.store.mark_status(event.tenant, event.doc_id, DocStatus.FAILED, reason[:500])
        except Exception:
            log.exception("could not mark document failed")
        self.bus.publish(self.dlq_topic, event.model_copy(update={"attempt": event.attempt + 1}))
        self.bus.flush()
        return IngestResult("dead_lettered")

    def _process(self, event: DocumentEvent) -> IngestResult:
        if event.type == "delete":
            with self.store.tx() as conn:
                if self.store.event_seen(conn, event.event_id):
                    return IngestResult("duplicate_event")
                self.store.delete_document(conn, event.tenant, event.doc_id)
            return IngestResult("deleted")

        if event.type != "upsert" or not event.s3_key or not event.filename:
            raise PermanentError(f"malformed event: type={event.type}")

        # Heavy work (download, parse, embed) happens outside the transaction so it doesn't
        # hold a database connection while the model runs.
        raw = self.objects.get(event.s3_key)
        try:
            text = extract_text(event.filename, raw)
        except UnsupportedFileType as exc:
            raise PermanentError(f"unsupported file type {exc}") from exc
        except Exception as exc:
            raise PermanentError(f"could not parse file: {exc}") from exc
        if len(text.split()) < 5:
            raise PermanentError("document has no extractable text")

        content_hash = hashlib.sha256(text.encode()).hexdigest()
        existing = self.store.get_document(event.tenant, event.doc_id)
        if existing and existing["content_hash"] == content_hash and existing["chunk_count"] > 0:
            with self.store.tx() as conn:
                if self.store.event_seen(conn, event.event_id):
                    return IngestResult("duplicate_event")
                changed = self.store.update_acl_only(conn, event.tenant, event.doc_id, event.acl_groups)
            return IngestResult("acl_updated" if changed else "unchanged")

        chunks: list[Chunk] = []
        total_redactions = 0
        for i, tc in enumerate(chunk_text(text, self.chunk_size, self.chunk_overlap)):
            clean, n = redact(tc.text)
            total_redactions += n
            chunks.append(Chunk(doc_id=event.doc_id, tenant=event.tenant, ordinal=i, heading=tc.heading,
                                text=clean, acl_groups=event.acl_groups, content_hash=content_hash,
                                pii_redactions=n))
        title = event.title or event.filename
        # The heading and title go into the embedded text: "Leave policy / Carry forward" says
        # a lot about a paragraph that only talks about "unused days".
        embed_inputs = [f"{title} / {c.heading or ''}\n{c.text}" for c in chunks]
        embeddings = self.embedder.embed_documents(embed_inputs)

        with self.store.tx() as conn:
            if self.store.event_seen(conn, event.event_id):
                return IngestResult("duplicate_event")
            self.store.replace_chunks(conn, event.tenant, event.doc_id, title, event.acl_groups,
                                      content_hash, chunks, embeddings)
        return IngestResult("indexed", len(chunks), total_redactions)
