from __future__ import annotations

from code_rag import CodeRAG, Document, HashingEmbedder, InMemoryVectorStore, RetrievalCase
from code_rag.evaluation import evaluate_retrieval
from code_rag.pipeline import python_syntax_valid


class FixedGenerator:
    def __init__(self):
        self.prompt = ""

    def generate(self, prompt: str) -> str:
        self.prompt = prompt
        return "```python\ndef count_words(text):\n    return len(text.split())\n```"


def make_store() -> InMemoryVectorStore:
    store = InMemoryVectorStore(HashingEmbedder(dimensions=64))
    store.add(
        [
            Document("word-count", "count words sentence split tokens"),
            Document("palindrome", "palindrome reverse normalized string"),
        ]
    )
    return store


def test_retrieval_ranks_lexical_match_first() -> None:
    result = make_store().search("count sentence words", k=1)
    assert result[0].document.id == "word-count"
    assert result[0].score > 0


def test_pipeline_returns_provenance_latency_and_syntax_check() -> None:
    generator = FixedGenerator()
    response = CodeRAG(make_store(), generator, top_k=1).answer("count words")
    assert response.retrieved_ids == ("word-count",)
    assert response.python_syntax_valid is True
    assert response.latency_ms >= 0
    assert "word-count" in generator.prompt


def test_invalid_generated_python_is_detected() -> None:
    assert python_syntax_valid("```python\ndef broken(:\n```") is False


def test_retrieval_evaluation_computes_recall_and_mrr() -> None:
    cases = [RetrievalCase("reverse palindrome", frozenset({"palindrome"}))]
    result = evaluate_retrieval(make_store(), cases, top_k=1)
    assert result.recall_at_k == 1.0
    assert result.mean_reciprocal_rank == 1.0
    assert result.failures == ()


def test_duplicate_document_ids_are_rejected() -> None:
    store = make_store()
    try:
        store.add([Document("word-count", "duplicate")])
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("duplicate id was accepted")
