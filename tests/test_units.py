import time

import httpx
import pytest
from fastapi import HTTPException

from accessrag.auth import current_principal, decode_token
from accessrag.ingest.chunker import chunk_text
from accessrag.ingest.parse import UnsupportedFileType, extract_text
from accessrag.ingest.pii import redact
from accessrag.models import Answer, Principal, RetrievedChunk
from accessrag.qa import REFUSAL, Provider, QAService
from tests.conftest import make_token

# ---------------- chunking ----------------


def test_chunks_keep_their_heading_and_respect_size():
    doc = "# Policy\n\n## Annual leave\n" + ("word " * 400) + "\n\n## Sick leave\nTwelve days per year."
    chunks = chunk_text(doc, size=100, overlap=20)
    assert {c.heading for c in chunks} == {"Annual leave", "Sick leave"}
    assert all(len(c.text.split()) <= 100 for c in chunks)
    assert chunks[-1].text == "Twelve days per year."


def test_long_paragraph_split_with_overlap():
    sentences = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(60))
    chunks = chunk_text(sentences, size=50, overlap=10)
    assert len(chunks) > 3
    tail = chunks[0].text.split()[-10:]
    assert " ".join(tail) in chunks[1].text  # overlap carried over


def test_unsupported_type():
    with pytest.raises(UnsupportedFileType):
        extract_text("x.exe", b"MZ")


def test_html_is_stripped():
    assert "alert" not in extract_text("a.html", b"<p>Hello</p><script>alert(1)</script>")

# ---------------- PII ----------------


@pytest.mark.parametrize("text,label", [
    ("mail priya@acme.in now", "EMAIL"),
    ("call +91 98765 43210", "PHONE"),
    ("PAN ABCDE1234F", "PAN"),
    ("aadhaar 2345 6789 0123", "AADHAAR"),
    ("card 4111 1111 1111 1111", "CARD"),
    ("ssn 123-45-6789", "SSN"),
])
def test_pii_redacted(text, label):
    out, n = redact(text)
    assert f"[REDACTED_{label}]" in out and n == 1


def test_non_luhn_numbers_kept():
    out, n = redact("order 1234567890123 shipped")
    assert n == 0 and "1234567890123" in out

# ---------------- auth ----------------


def test_valid_token(settings):
    p = decode_token(make_token("priya", ["hr", "all-employees", "hr"]), settings)
    assert p.tenant == "acme" and p.groups == ["all-employees", "hr"] and not p.admin


def test_admin_flag(settings):
    assert decode_token(make_token("root", ["rag-admins"]), settings).admin


@pytest.mark.parametrize("token", [
    make_token("x", ["hr"], exp_in=-10),                       # expired
    make_token("x", ["hr"], aud="other-app"),                   # wrong audience
    make_token("x", ["hr"], tenant=""),                         # no tenant
    make_token("x", "hr"),                                      # groups not a list
    "not-a-jwt",
])
def test_bad_tokens_rejected(settings, token):
    with pytest.raises(HTTPException) as e:
        current_principal(settings, f"Bearer {token}")
    assert e.value.status_code == 401


def test_forged_signature_rejected(settings):
    import jwt as pyjwt
    claims = {"sub": "x", "tid": "acme", "groups": ["hr"], "aud": "accessrag", "iss": "accessrag-dev",
              "exp": int(time.time()) + 60}
    forged = pyjwt.encode(claims, "guessed-secret-guessed-secret-123456", algorithm="HS256")
    with pytest.raises(HTTPException):
        current_principal(settings, f"Bearer {forged}")

# ---------------- cache + rate limit ----------------


def _ans(mode="extractive"):
    return Answer(answer="24 days [1]", grounded=True, citations=[], mode=mode)


def test_cache_is_scoped_by_groups(cache):
    hr = Principal(sub="a", tenant="acme", groups=["hr"])
    eng = Principal(sub="b", tenant="acme", groups=["engineering"])
    cache.set(hr, "Salary bands?", 5, _ans())
    assert cache.get(hr, "  salary BANDS ", 5).cached
    assert cache.get(eng, "Salary bands?", 5) is None


def test_ingest_invalidates_cache(cache):
    p = Principal(sub="a", tenant="acme", groups=["hr"])
    cache.set(p, "q", 5, _ans())
    cache.bump_tenant("acme")
    assert cache.get(p, "q", 5) is None


def test_refusals_not_cached(cache):
    p = Principal(sub="a", tenant="acme", groups=["hr"])
    cache.set(p, "q", 5, _ans("refused"))
    assert cache.get(p, "q", 5) is None


def test_rate_limit(limiter):
    p = Principal(sub="a", tenant="acme", groups=["hr"])
    assert [limiter.allow(p) for _ in range(6)] == [True] * 5 + [False]

# ---------------- answering ----------------


class FakeStore:
    def __init__(self, chunks):
        self.chunks = chunks

    def hybrid_search(self, tenant, groups, text, vec, k):
        return [c.model_copy() for c in self.chunks]


CHUNKS = [
    RetrievedChunk(chunk_id=1, doc_id="leave-policy", title="Leave", heading="Annual leave",
                   text="Every employee gets 24 days of paid annual leave per year.", score=0.03),
    RetrievedChunk(chunk_id=2, doc_id="leave-policy", title="Leave", heading="Carry forward",
                   text="Up to 10 unused annual leave days can be carried forward.", score=0.02),
]
P = Principal(sub="a", tenant="acme", groups=["all-employees"])


def _qa(settings, embedder, reranker, handler, chunks=CHUNKS):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return QAService(settings, FakeStore(chunks), embedder, reranker,
                     providers=[Provider("fake", "http://llm", "k", "m")], http=http)


def _llm(content: str):
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}],
                                         "usage": {"prompt_tokens": 50, "completion_tokens": 10}})
    return handler


def test_llm_answer_with_valid_citations(settings, embedder, reranker):
    qa = _qa(settings, embedder, reranker,
             _llm('{"answer": "You get 24 days of annual leave [1].", "citations": [1], "grounded": true}'))
    ans = qa.answer(P, "How many days of annual leave do I get?")
    assert ans.mode == "llm:fake" and ans.citations[0].doc_id == "leave-policy"


def test_hallucinated_citation_numbers_removed(settings, embedder, reranker):
    qa = _qa(settings, embedder, reranker,
             _llm('{"answer": "24 days [1] and a bonus week [7].", "citations": [1, 7], "grounded": true}'))
    ans = qa.answer(P, "How many days of annual leave do I get?")
    assert "[7]" not in ans.answer and [c.ref for c in ans.citations] == [1]


def test_model_says_not_grounded_means_refusal(settings, embedder, reranker):
    qa = _qa(settings, embedder, reranker, _llm('{"answer": "not sure", "citations": [], "grounded": false}'))
    assert qa.answer(P, "How many days of annual leave do I get?").answer == REFUSAL


def test_llm_failure_falls_back_to_extractive(settings, embedder, reranker):
    qa = _qa(settings, embedder, reranker, lambda r: httpx.Response(503))
    ans = qa.answer(P, "How many days of annual leave do I get?")
    assert ans.mode == "extractive" and "24 days" in ans.answer


def test_no_evidence_is_refused_without_calling_llm(settings, embedder, reranker):
    called = []
    qa = _qa(settings, embedder, reranker, lambda r: called.append(1) or httpx.Response(200), chunks=[])
    ans = qa.answer(P, "What is the cafeteria menu?")
    assert ans.mode == "refused" and not called


def test_s3_store_roundtrip():
    import boto3
    from moto import mock_aws

    from accessrag.storage import S3Store

    with mock_aws():
        s = S3Store("docs", "us-east-1", client=boto3.client("s3", region_name="us-east-1"))
        s.ensure_bucket()
        s.put("acme/leave/a.md", b"hello", "text/markdown")
        assert s.get("acme/leave/a.md") == b"hello"
        s.delete("acme/leave/a.md")
