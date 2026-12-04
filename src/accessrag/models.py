from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class DocStatus(StrEnum):
    PENDING = "pending"
    INDEXED = "indexed"
    UNCHANGED = "unchanged"
    DELETED = "deleted"
    FAILED = "failed"


class Principal(BaseModel):
    """Who is asking. Built from verified JWT claims, never from the request body."""

    sub: str
    tenant: str
    groups: list[str]
    admin: bool = False


class DocumentEvent(BaseModel):
    """Message on the Kafka topic. Key is tenant:doc_id so all events for one document land
    on the same partition and are processed in order (an upsert can't overtake a delete)."""

    event_id: str
    type: str  # "upsert" | "delete"
    tenant: str
    doc_id: str
    s3_key: str | None = None
    filename: str | None = None
    acl_groups: list[str] = Field(default_factory=list)
    title: str | None = None
    uploaded_by: str | None = None
    attempt: int = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Chunk(BaseModel):
    doc_id: str
    tenant: str
    ordinal: int
    heading: str | None
    text: str
    acl_groups: list[str]
    content_hash: str
    pii_redactions: int = 0


class RetrievedChunk(BaseModel):
    chunk_id: int
    doc_id: str
    title: str | None
    heading: str | None
    text: str
    score: float
    rerank_score: float | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class Citation(BaseModel):
    ref: int
    doc_id: str
    title: str | None
    heading: str | None
    snippet: str


class Answer(BaseModel):
    answer: str
    grounded: bool
    citations: list[Citation]
    mode: str  # "llm:<provider>" | "extractive" | "refused"
    cached: bool = False
    usage: dict[str, Any] = Field(default_factory=dict)
