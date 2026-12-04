"""End to end demo against a running stack (docker compose up).

Uploads the sample documents with their access groups, waits for the ingest workers to
index them, then asks the same questions as three different employees.

Usage: python scripts/demo.py [--base-url http://localhost:8000]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx
import jwt

ROOT = Path(__file__).resolve().parents[1]
SECRET = os.getenv("ACCESSRAG_JWT_SECRET", "dev-secret-change-me-use-32-bytes-or-more")


def token(sub: str, groups: list[str]) -> dict:
    claims = {"sub": sub, "tid": "acme", "groups": groups, "aud": "accessrag", "iss": "accessrag-dev",
              "exp": int(time.time()) + 3600}
    return {"Authorization": f"Bearer {jwt.encode(claims, SECRET, algorithm='HS256')}"}


USERS = {
    "Priya (HR)": token("priya", ["all-employees", "hr"]),
    "Arjun (Engineering)": token("arjun", ["all-employees", "engineering"]),
    "Kavya (Finance)": token("kavya", ["all-employees", "finance"]),
}
QUESTIONS = [
    "How many unused leave days can I carry forward?",
    "What is the salary band for an L3 senior engineer?",
    "What is the Q4 revenue forecast?",
    "How fast must a SEV1 page be acknowledged?",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    args = ap.parse_args()
    admin = token("admin", ["rag-admins", "all-employees"])

    with httpx.Client(base_url=args.base_url, timeout=60) as c:
        manifest = json.loads((ROOT / "sample_docs/manifest.json").read_text())
        for d in manifest:
            data = (ROOT / "sample_docs" / d["file"]).read_bytes()
            r = c.post("/v1/documents", headers=admin, files={"file": (d["file"], data, "text/markdown")},
                       data={"acl_groups": ",".join(d["acl_groups"]), "title": d["title"], "doc_id": d["doc_id"]})
            r.raise_for_status()
            print(f"uploaded {d['doc_id']:<26} groups={d['acl_groups']}")

        print("\nwaiting for ingest workers...")
        deadline = time.time() + 300  # first run downloads nothing, models are in the image
        while time.time() < deadline:
            docs = {x["doc_id"]: x for x in c.get("/v1/documents", headers=admin).json()}
            pending = [k for k, v in docs.items() if v["status"] == "pending"]
            if not pending:
                break
            time.sleep(2)
        else:
            sys.exit(f"still pending: {pending}")
        for k, v in docs.items():
            print(f"  {k:<26} {v['status']:<9} chunks={v['chunk_count']} pii_redacted={v['pii_redactions']}")

        for q in QUESTIONS:
            print(f"\nQ: {q}")
            for who, hdr in USERS.items():
                a = c.post("/v1/query", headers=hdr, json={"question": q}).json()
                src = ", ".join(sorted({x["doc_id"] for x in a["citations"]})) or "-"
                print(f"  {who:<21} [{a['mode']}] {a['answer'][:110]}  (sources: {src})")


if __name__ == "__main__":
    main()
