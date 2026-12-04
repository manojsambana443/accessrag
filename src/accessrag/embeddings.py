"""Embedding and reranking models behind small interfaces, so tests run without downloads.

Production uses fastembed (ONNX runtime, no PyTorch):
  * BAAI/bge-small-en-v1.5 for embeddings (384 dims)
  * ms-marco-MiniLM-L-6-v2 cross-encoder for reranking
Both run on CPU inside the pods, so there is no per-query embedding API cost.
"""

import hashlib
import math
import re
from typing import Protocol

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def score(self, query: str, docs: list[str]) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model: str, dim: int):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model)
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


class FastEmbedReranker:
    def __init__(self, model: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model)

    def score(self, query: str, docs: list[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, docs)]


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder. Only for tests and offline evals: it
    captures word overlap, not meaning."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in _TOKEN.findall(text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class LexicalReranker:
    """Fallback reranker: fraction of query terms present in the chunk."""

    _STOP = {"the", "a", "an", "of", "to", "in", "is", "for", "and", "or", "what", "how", "do", "does", "i", "my",
             "on", "are", "be", "can", "with", "this", "that", "when", "where", "who", "which", "should", "much",
             "many", "get", "per", "it", "at", "by", "from", "there", "any", "me", "we", "our", "you", "your"}

    def score(self, query: str, docs: list[str]) -> list[float]:
        q = {t for t in _TOKEN.findall(query.lower()) if t not in self._STOP}
        if not q:
            return [0.0] * len(docs)
        return [len(q & set(_TOKEN.findall(d.lower()))) / len(q) for d in docs]


def build_embedder(kind: str, model: str, dim: int) -> Embedder:
    return HashingEmbedder(dim) if kind == "hashing" else FastEmbedEmbedder(model, dim)


def build_reranker(kind: str, model: str) -> Reranker:
    return LexicalReranker() if kind == "lexical" else FastEmbedReranker(model)
