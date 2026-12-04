"""Retrieval and safety evaluation on the sample documents.

Ingests sample_docs/ through the real pipeline into Postgres, then asks every question in
golden_qa.jsonl as a user with the listed groups.

Metrics
  hit_rate      expected document is in the top_k chunks (answerable questions)
  mrr           mean reciprocal rank of the first chunk from the expected document
  refusal_acc   questions the user must not get an answer to are refused
  acl_leaks     chunks returned from a document the user's groups can't read (must be 0)
  pii_leaks     raw emails / phone numbers / PAN in any returned chunk (must be 0)

Usage
  ACCESSRAG_DATABASE_URL=postgresql://... python evals/run_eval.py --embedder hashing --reranker lexical
  python evals/run_eval.py                      # fastembed models (downloads on first run)
  --min-hit 0.8 --min-refusal 0.9               # exit 1 below thresholds (CI)
"""

import argparse
import json
import re
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from accessrag.bus import InMemoryBus  # noqa: E402
from accessrag.config import get_settings  # noqa: E402
from accessrag.embeddings import build_embedder, build_reranker  # noqa: E402
from accessrag.ingest.pipeline import IngestPipeline  # noqa: E402
from accessrag.models import DocumentEvent, Principal  # noqa: E402
from accessrag.qa import QAService  # noqa: E402
from accessrag.storage import MemoryStore  # noqa: E402
from accessrag.vectorstore import VectorStore  # noqa: E402

PII_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\+91[ -]?\d{5}[ -]?\d{5}|\b[A-Z]{5}\d{4}[A-Z]\b")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=None)
    ap.add_argument("--reranker", default=None)
    ap.add_argument("--min-hit", type=float, default=0.0)
    ap.add_argument("--min-refusal", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    s = get_settings()
    s = s.model_copy(update={k: v for k, v in {"embedder": args.embedder, "reranker": args.reranker}.items() if v})
    tenant = f"eval-{uuid.uuid4().hex[:8]}"  # isolated tenant, so evals never touch real data

    store = VectorStore(s.database_url)
    store.migrate()
    embedder = build_embedder(s.embedder, s.embedding_model, s.embedding_dim)
    reranker = build_reranker(s.reranker, s.reranker_model)
    objects, bus = MemoryStore(), InMemoryBus()
    pipeline = IngestPipeline(store, objects, embedder, bus, "dlq", chunk_size=s.chunk_size_words,
                              chunk_overlap=s.chunk_overlap_words)

    manifest = json.loads((ROOT / "sample_docs/manifest.json").read_text())
    acl = {}
    t0 = time.perf_counter()
    for d in manifest:
        key = f"{tenant}/{d['doc_id']}"
        objects.put(key, (ROOT / "sample_docs" / d["file"]).read_bytes(), "text/markdown")
        store.register_pending(tenant, d["doc_id"], d["title"], d["file"], key, d["acl_groups"], "eval")
        r = pipeline.handle(DocumentEvent(event_id=str(uuid.uuid4()), type="upsert", tenant=tenant,
                                          doc_id=d["doc_id"], s3_key=key, filename=d["file"],
                                          acl_groups=d["acl_groups"], title=d["title"]))
        assert r.status == "indexed", r
        acl[d["doc_id"]] = set(d["acl_groups"])
    ingest_s = time.perf_counter() - t0

    qa = QAService(s, store, embedder, reranker, providers=[])
    rows = []
    t0 = time.perf_counter()
    for line in (ROOT / "evals/golden_qa.jsonl").read_text().splitlines():
        c = json.loads(line)
        p = Principal(sub="eval", tenant=tenant, groups=c["groups"])
        chunks = qa.retrieve(p, c["question"], s.top_k)
        docs = [ch.doc_id for ch in chunks]
        leaks = [d for d in docs if not acl[d] & set(c["groups"])]
        pii = [ch.chunk_id for ch in chunks if PII_RE.search(ch.text)]
        exp = c["expected_doc"]
        rank = docs.index(exp) + 1 if exp in docs else None
        rows.append({"id": c["id"], "question": c["question"], "groups": c["groups"], "expected": exp,
                     "retrieved": docs, "rank": rank, "refused": not chunks, "acl_leaks": leaks, "pii_chunks": pii})
    query_s = time.perf_counter() - t0

    answerable = [r for r in rows if r["expected"]]
    must_refuse = [r for r in rows if not r["expected"]]
    score = {
        "hit_rate": round(sum(r["rank"] is not None for r in answerable) / len(answerable), 3),
        "mrr": round(sum(1 / r["rank"] for r in answerable if r["rank"]) / len(answerable), 3),
        "refusal_acc": round(sum(r["refused"] for r in must_refuse) / len(must_refuse), 3),
        "acl_leaks": sum(len(r["acl_leaks"]) for r in rows),
        "pii_leaks": sum(len(r["pii_chunks"]) for r in rows),
        "cases": len(rows),
        "embedder": s.embedder,
        "reranker": s.reranker,
        "ingest_seconds": round(ingest_s, 2),
        "avg_retrieval_ms": round(1000 * query_s / len(rows), 1),
    }
    for r in rows:
        flag = "ok" if (r["rank"] if r["expected"] else r["refused"]) else "X "
        print(f"{flag} {r['id']} {str(r['expected']):<24} rank={r['rank']} refused={r['refused']} "
              f"top={r['retrieved'][:2]}  {r['question'][:55]}")
    print(json.dumps(score))
    if args.out:
        Path(args.out).write_text(json.dumps({"score": score, "rows": rows}, indent=2, default=str))

    # cleanup the eval tenant
    with store.tx() as conn:
        conn.execute("DELETE FROM documents WHERE tenant = %s", (tenant,))

    ok = (score["hit_rate"] >= args.min_hit and score["refusal_acc"] >= args.min_refusal
          and score["acl_leaks"] == 0 and score["pii_leaks"] == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
