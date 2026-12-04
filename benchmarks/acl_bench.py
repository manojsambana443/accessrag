"""Access-control fuzz test and retrieval benchmark on a synthetic corpus.

What it does
  1. generates N synthetic documents across 8 groups (some shared by two groups), each with
     planted PII, in two tenants
  2. ingests them through the real pipeline into Postgres + pgvector
  3. runs Q random queries as users with random group memberships and checks every
     returned chunk:
       * acl leak     chunk's document is not readable by any of the user's groups
       * tenant leak  chunk belongs to the other tenant
  4. scans every stored chunk for raw PII (emails, Indian phone numbers, PAN, Aadhaar)
  5. reports hybrid search latency (p50/p95) at this corpus size

What it does NOT measure
  * answer quality: it uses the deterministic hashing embedder, so latency here is the
    database cost (HNSW + full text + RRF + ACL filter), not model inference

    python benchmarks/acl_bench.py --docs 1000 --queries 1000
"""

import argparse
import json
import random
import re
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from accessrag.bus import InMemoryBus  # noqa: E402
from accessrag.config import get_settings  # noqa: E402
from accessrag.embeddings import HashingEmbedder  # noqa: E402
from accessrag.ingest.pipeline import IngestPipeline  # noqa: E402
from accessrag.models import DocumentEvent  # noqa: E402
from accessrag.storage import MemoryStore  # noqa: E402
from accessrag.vectorstore import VectorStore  # noqa: E402

GROUPS = ["hr", "finance", "engineering", "legal", "sales", "leadership", "security", "all-employees"]
TOPICS = {
    "hr": ["leave", "payroll", "appraisal", "joining bonus", "notice period", "salary band"],
    "finance": ["forecast", "revenue", "margin", "budget", "invoice", "audit"],
    "engineering": ["deployment", "on-call", "incident", "kubernetes", "rollback", "latency"],
    "legal": ["contract", "liability", "indemnity", "renewal", "compliance", "nda"],
    "sales": ["pipeline", "quota", "discount", "renewal", "territory", "commission"],
    "leadership": ["strategy", "hiring plan", "board", "reorg", "targets", "acquisition"],
    "security": ["phishing", "mfa", "encryption", "access review", "vulnerability", "laptop"],
    "all-employees": ["holiday", "travel", "expense", "wifi", "cafeteria", "parking"],
}
PII_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}\b"
                    r"|\b[A-Z]{5}\d{4}[A-Z]\b|\b[2-9]\d{3} \d{4} \d{4}\b")


def make_doc(rng: random.Random, i: int, group: str) -> str:
    words = TOPICS[group]
    sections = []
    for s in range(rng.randint(3, 6)):
        topic = rng.choice(words)
        body = " ".join(
            f"The {topic} rule number {i}-{s}-{k} applies to {rng.choice(words)} and {rng.choice(words)} "
            f"for the {group} team with a limit of {rng.randint(1, 90)} days." for k in range(rng.randint(4, 9)))
        if rng.random() < 0.3:
            body += f" Contact {group}.owner{i}@example.com or +91 9{rng.randint(100000000, 999999999)}."
        if rng.random() < 0.1:
            body += f" Vendor PAN ABCDE{rng.randint(1000, 9999)}F."
        sections.append(f"## {topic.title()} section {s}\n{body}")
    return f"# {group.title()} document {i}\n\n" + "\n\n".join(sections)


def pct(v: list[float], p: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))] if s else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=1000)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    rng = random.Random(42)

    s = get_settings()
    store = VectorStore(s.database_url)
    store.migrate()
    embedder = HashingEmbedder(s.embedding_dim)
    objects, bus = MemoryStore(), InMemoryBus()
    pipe = IngestPipeline(store, objects, embedder, bus, "dlq", sleep=lambda x: None)

    tenants = [f"bench-a-{uuid.uuid4().hex[:6]}", f"bench-b-{uuid.uuid4().hex[:6]}"]
    acl: dict[tuple[str, str], set[str]] = {}
    redactions = 0
    t0 = time.perf_counter()
    for i in range(args.docs):
        tenant = tenants[i % 2]
        g = rng.choice(GROUPS[:-1]) if rng.random() > 0.15 else "all-employees"
        groups = sorted({g, rng.choice(GROUPS[:-1])}) if rng.random() < 0.2 else [g]
        doc_id = f"doc-{i}"
        key = f"{tenant}/{doc_id}"
        objects.put(key, make_doc(rng, i, g).encode(), "text/markdown")
        store.register_pending(tenant, doc_id, f"{g} doc {i}", f"{doc_id}.md", key, groups, "bench")
        r = pipe.handle(DocumentEvent(event_id=str(uuid.uuid4()), type="upsert", tenant=tenant, doc_id=doc_id,
                                      s3_key=key, filename=f"{doc_id}.md", acl_groups=groups))
        assert r.status == "indexed", r
        redactions += r.redactions
        acl[(tenant, doc_id)] = set(groups)
    ingest_s = time.perf_counter() - t0

    with store.pool.connection() as c:
        n_chunks = c.execute("SELECT count(*) AS n FROM chunks WHERE tenant = ANY(%s)", (tenants,)).fetchone()["n"]
        texts = [r["text"] for r in c.execute("SELECT text FROM chunks WHERE tenant = ANY(%s)", (tenants,))]
    raw_pii = sum(1 for t in texts if PII_RE.search(t))

    acl_leaks = tenant_leaks = empty = returned = 0
    lat_ms = []
    for _ in range(args.queries):
        tenant = rng.choice(tenants)
        user_groups = sorted(set(rng.sample(GROUPS[:-1], rng.randint(1, 3))) |
                             ({"all-employees"} if rng.random() < 0.7 else set()))
        g = rng.choice(GROUPS)
        q = f"what is the {rng.choice(TOPICS[g])} limit for {rng.choice(TOPICS[g])}"
        t = time.perf_counter()
        hits = store.hybrid_search(tenant, user_groups, q, embedder.embed_query(q), 10)
        lat_ms.append((time.perf_counter() - t) * 1000)
        returned += len(hits)
        empty += not hits
        for h in hits:
            key = (tenant, h.doc_id)
            if key not in acl:
                tenant_leaks += 1
            elif not acl[key] & set(user_groups):
                acl_leaks += 1

    with store.tx() as c:
        c.execute("DELETE FROM documents WHERE tenant = ANY(%s)", (tenants,))

    report = {
        "documents": args.docs,
        "tenants": 2,
        "chunks": n_chunks,
        "pii_redactions": redactions,
        "chunks_with_raw_pii": raw_pii,
        "ingest_docs_per_s": round(args.docs / ingest_s, 1),
        "queries": args.queries,
        "chunks_returned": returned,
        "queries_with_no_visible_result": empty,
        "acl_leaks": acl_leaks,
        "tenant_leaks": tenant_leaks,
        "search_ms_p50": round(pct(lat_ms, 50), 1),
        "search_ms_p95": round(pct(lat_ms, 95), 1),
        "embedder": "hashing (deterministic, no model inference)",
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
    return 0 if acl_leaks == tenant_leaks == raw_pii == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
