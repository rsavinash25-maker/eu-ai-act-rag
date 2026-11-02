"""Unit tests for cross-encoder reranking, with the model replaced by a fake."""
import reranker


class FakeCrossEncoder:
    """Scores a (question, text) pair by how many question words appear in the text."""
    def predict(self, pairs, batch_size=16):
        return [sum(w in text.lower() for w in q.lower().split()) for q, text in pairs]


def test_rerank_orders_by_model_score(monkeypatch, chunks):
    monkeypatch.setattr(reranker, "get_reranker", lambda *a, **k: FakeCrossEncoder())
    out = reranker.rerank("fines turnover", chunks)
    assert out[0]["id"] == "a::0"
    assert [c["rerank_score"] for c in out] == sorted((c["rerank_score"] for c in out), reverse=True)


def test_rerank_keeps_all_candidates_and_their_fields(monkeypatch, chunks):
    monkeypatch.setattr(reranker, "get_reranker", lambda *a, **k: FakeCrossEncoder())
    out = reranker.rerank("deployer", chunks)
    assert {c["id"] for c in out} == {c["id"] for c in chunks}
    assert all("source" in c for c in out)


def test_rerank_empty_list_does_not_load_the_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("model should not load for an empty candidate list")
    monkeypatch.setattr(reranker, "get_reranker", boom)
    assert reranker.rerank("anything", []) == []
