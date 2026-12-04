from rag.embeddings import HashingEmbedder
from rag.retrieval import Retriever, reciprocal_rank_fusion


def test_rrf_prefers_items_ranked_high_in_both():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused[:2] == ["a", "b"] or fused[:2] == ["b", "a"]
    assert set(fused) == {"a", "b", "c", "d"}


def test_bm25_finds_strftime_directive_row(built_index, test_cfg):
    hits = built_index.bm25_search("%V ISO 8601 week number Monday", 5)
    texts = [built_index.get(cid).text for cid, _ in hits]
    assert any("Directive: %V;" in t for t in texts)


def test_hybrid_returns_k_ids(built_index, test_cfg):
    r = Retriever(built_index, HashingEmbedder(), test_cfg.retrieval)
    ids = r.search(["How do I get a file's modification time?"], k=6)
    assert len(ids) == 6 and len(set(ids)) == 6
