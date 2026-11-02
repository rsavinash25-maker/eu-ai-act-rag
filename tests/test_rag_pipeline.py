"""Integration tests for the RAG pipeline: retrieval routing, fusion and answer generation.

Chroma, the embedding model and the Ollama server are replaced with in-memory fakes, so the
whole retrieve -> build context -> generate path runs in milliseconds without a GPU or network.
"""
import pytest

import rag as rag_module
from rag import RAG


class FakeCollection:
    def __init__(self, chunks):
        self._chunks = chunks

    def get(self, include=None):
        return {
            "ids": [c["id"] for c in self._chunks],
            "documents": [c["text"] for c in self._chunks],
            "metadatas": [{k: v for k, v in c.items() if k not in ("id", "text")} for c in self._chunks],
        }

    def query(self, query_embeddings, n_results):
        # Pretend dense search prefers the definitions chunk, then prohibited practices.
        order = ["c::0", "b::0", "a::0"][:n_results]
        return {"ids": [order], "distances": [[0.1 * (i + 1) for i in range(len(order))]]}


class FakeClient:
    def __init__(self, chunks):
        self.col = FakeCollection(chunks)

    def get_collection(self, name):
        return self.col

    def list_collections(self):
        return ["docs_struct_cs1000_ov100"]


class FakeEmbedder:
    def embed_query(self, text):
        return [0.0, 1.0]


@pytest.fixture
def pipeline(monkeypatch, chunks):
    monkeypatch.setattr(rag_module, "get_client", lambda: FakeClient(chunks))
    monkeypatch.setattr(rag_module, "Embedder", FakeEmbedder)
    return lambda **kw: RAG(collection="docs_struct_cs1000_ov100", **kw)


def test_unknown_retrieval_method_is_rejected(pipeline):
    with pytest.raises(ValueError):
        pipeline(retrieval="magic")


def test_keyword_search_finds_the_fines_article(pipeline):
    r = pipeline(retrieval="keyword", top_k=1)
    assert r.retrieve("maximum fine turnover")[0]["id"] == "a::0"


def test_dense_search_returns_top_k(pipeline):
    r = pipeline(retrieval="dense", top_k=2)
    assert [c["id"] for c in r.retrieve("anything")] == ["c::0", "b::0"]


def test_hybrid_fusion_records_both_ranks(pipeline):
    r = pipeline(retrieval="hybrid", top_k=3)
    out = r.retrieve("fine turnover")
    fines = next(c for c in out if c["id"] == "a::0")
    assert fines["keyword_rank"] == 1 and fines["dense_rank"] == 3
    assert all("rrf" in c for c in out)


def test_rerank_route_uses_the_reranker(monkeypatch, pipeline):
    monkeypatch.setattr(rag_module, "rerank", lambda q, cands: sorted(cands, key=lambda c: c["id"]))
    r = pipeline(retrieval="rerank", top_k=1)
    assert r.retrieve("anything")[0]["id"] == "a::0"


def test_answer_builds_numbered_context_and_calls_the_llm(monkeypatch, pipeline):
    sent = {}

    def fake_chat(model, messages, json_mode=False):
        sent["messages"] = messages
        return {"text": "Up to EUR 35 000 000 [1].", "prompt_tokens": 120, "completion_tokens": 12}

    monkeypatch.setattr(rag_module, "ollama_chat", fake_chat)
    r = pipeline(retrieval="keyword", top_k=2)
    out = r.answer("maximum fine turnover")

    user_msg = sent["messages"][1]["content"]
    assert "[1] (source: Article 99: Penalties)" in user_msg
    assert "Question: maximum fine turnover" in user_msg
    assert sent["messages"][0]["content"] == rag_module.SYSTEM_PROMPT
    assert out["answer"].startswith("Up to EUR 35")
    assert out["prompt_tokens"] == 120 and out["total_s"] >= 0


def test_source_label_falls_back_to_file_and_pages(chunks):
    assert rag_module.source_label(chunks[0]) == "Article 99: Penalties"
    assert rag_module.source_label(chunks[2]) == "c.pdf, p.4-5"


def test_ollama_chat_sends_deterministic_request(monkeypatch):
    captured = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": " hi "}, "prompt_eval_count": 3, "eval_count": 1}

    def fake_post(url, json, timeout):
        captured.update(url=url, json=json)
        return Resp()

    monkeypatch.setattr(rag_module.requests, "post", fake_post)
    out = rag_module.ollama_chat("llama3.1:8b", [{"role": "user", "content": "x"}], json_mode=True)
    assert captured["url"].endswith("/api/chat")
    assert captured["json"]["options"]["temperature"] == 0
    assert captured["json"]["format"] == "json"
    assert out == {"text": "hi", "prompt_tokens": 3, "completion_tokens": 1}
