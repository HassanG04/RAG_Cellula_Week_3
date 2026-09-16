from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from code_rag import CodeRAG, Document, HashingEmbedder, InMemoryVectorStore, RetrievalCase
from code_rag.evaluation import evaluate_retrieval
from code_rag.pipeline import TransformersGenerator, python_syntax_valid
from code_rag.retrieval import SentenceTransformerEmbedder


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


def test_retrieval_evaluation_rejects_invalid_ground_truth() -> None:
    store = make_store()
    with pytest.raises(ValueError, match="at least one relevant"):
        evaluate_retrieval(store, [RetrievalCase("query", frozenset())])
    with pytest.raises(ValueError, match="missing from the corpus"):
        evaluate_retrieval(store, [RetrievalCase("query", frozenset({"absent"}))])
    for value in (True, 0, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            evaluate_retrieval(
                store, [RetrievalCase("query", frozenset({"word-count"}))], top_k=value
            )


def test_transformers_generator_decodes_only_new_tokens_and_loads_once(monkeypatch) -> None:
    tokenizer = Mock(return_value={"input_ids": SimpleNamespace(shape=(1, 2))})
    tokenizer.eos_token_id = 0
    tokenizer.decode.return_value = "def generated():\n    return True"
    model = Mock()
    model.config = SimpleNamespace(is_encoder_decoder=False)
    model.generate.return_value = [[101, 102, 201, 202]]
    tokenizer_factory = Mock(return_value=tokenizer)
    model_factory = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_factory),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=model_factory),
        ),
    )
    generator = TransformersGenerator("local-model", max_new_tokens=8)
    assert generator.generate("first prompt") == "def generated():\n    return True"
    assert generator.generate("second prompt") == "def generated():\n    return True"
    assert tokenizer_factory.call_count == model_factory.call_count == 1
    model.eval.assert_called_once_with()
    tokenizer.decode.assert_called_with([201, 202], skip_special_tokens=True)


def test_transformers_generator_rejects_invalid_token_limits() -> None:
    for value in (True, 0, -1, 1.5, 4097):
        with pytest.raises(ValueError, match="between 1 and 4096"):
            TransformersGenerator(max_new_tokens=value)


def test_sentence_transformer_loads_lazily_with_pinned_settings(monkeypatch) -> None:
    model = Mock()
    model.encode.return_value = SimpleNamespace(tolist=lambda: [[1.0, 0.0]])
    factory = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=factory),
    )
    embedder = SentenceTransformerEmbedder(
        revision="snapshot-sha", cache_folder="model-cache", device="cpu"
    )
    assert factory.call_count == 0
    assert embedder.encode(["first text"]) == [[1.0, 0.0]]
    assert embedder.encode(["second text"]) == [[1.0, 0.0]]
    factory.assert_called_once_with(
        "sentence-transformers/all-MiniLM-L6-v2",
        revision="snapshot-sha",
        cache_folder="model-cache",
        device="cpu",
        trust_remote_code=False,
    )
    assert model.encode.call_count == 2
