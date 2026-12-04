"""Dense, BM25 and hybrid (reciprocal rank fusion) retrieval over the local store."""
from __future__ import annotations

from collections import defaultdict

from .config import RetrievalConfig
from .embeddings import Embedder
from .store import VectorStore


def reciprocal_rank_fusion(rankings: list[list[str]], k: int) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] += 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, cfg: RetrievalConfig) -> None:
        self.store = store
        self.embedder = embedder
        self.cfg = cfg

    def _rank(self, query: str, mode: str) -> list[list[str]]:
        n = self.cfg.candidates
        rankings = []
        if mode in ("dense", "hybrid"):
            qv = self.embedder.embed_query(query)
            rankings.append([cid for cid, _ in self.store.dense_search(qv, n)])
        if mode in ("bm25", "hybrid"):
            rankings.append([cid for cid, _ in self.store.bm25_search(query, n)])
        return rankings

    def search(self, queries: list[str], k: int, mode: str | None = None) -> list[str]:
        """Return the top-k chunk ids for one or more queries (all rankings fused with RRF)."""
        mode = mode or self.cfg.mode
        rankings: list[list[str]] = []
        for q in queries:
            if q and q.strip():
                rankings.extend(self._rank(q, mode))
        if not rankings:
            return []
        if len(rankings) == 1:
            return rankings[0][:k]
        return reciprocal_rank_fusion(rankings, self.cfg.rrf_k)[:k]
