from __future__ import annotations

import ast
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .retrieval import InMemoryVectorStore, SearchResult

CODE_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class Generator(Protocol):
    def generate(self, prompt: str) -> str: ...


class TransformersGenerator:
    """Lazy local Hugging Face generator; model loading happens on first request."""

    def __init__(self, model_name: str = "Salesforce/codegen-350M-mono", max_new_tokens: int = 160):
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
            raise ValueError("max_new_tokens must be an integer between 1 and 4096")
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def generate(self, prompt: str) -> str:
        if self._model is None or self._tokenizer is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
            if getattr(self._model.config, "is_encoder_decoder", False):
                raise ValueError("TransformersGenerator requires a decoder-only causal model")
            self._model.eval()
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True)
        outputs = self._model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self._tokenizer.eos_token_id,
        )
        prompt_length = inputs["input_ids"].shape[-1]
        return self._tokenizer.decode(outputs[0][prompt_length:], skip_special_tokens=True)


@dataclass(frozen=True)
class RAGResponse:
    query: str
    generated_text: str
    retrieved_ids: tuple[str, ...]
    retrieval_scores: tuple[float, ...]
    latency_ms: float
    python_syntax_valid: bool | None


def extract_python(text: str) -> str:
    match = CODE_FENCE.search(text)
    return match.group(1).strip() if match else text.strip()


def python_syntax_valid(text: str) -> bool | None:
    code = extract_python(text)
    if not code:
        return None
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def build_prompt(query: str, results: Sequence[SearchResult]) -> str:
    examples = "\n\n".join(
        f"Example {index} ({result.document.id}, score={result.score:.3f}):\n{result.document.text}"
        for index, result in enumerate(results, start=1)
    )
    return (
        "Write a correct Python solution for the task. Use the retrieved examples only when relevant. "
        "Return code in one Python code block and do not invent unavailable APIs.\n\n"
        f"Retrieved examples:\n{examples or '[none]'}\n\nTask:\n{query}"
    )


class CodeRAG:
    def __init__(self, store: InMemoryVectorStore, generator: Generator, top_k: int = 3):
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self.store = store
        self.generator = generator
        self.top_k = top_k

    def answer(self, query: str) -> RAGResponse:
        started = time.perf_counter()
        results = self.store.search(query, k=self.top_k)
        generated = self.generator.generate(build_prompt(query, results))
        return RAGResponse(
            query=query,
            generated_text=generated,
            retrieved_ids=tuple(result.document.id for result in results),
            retrieval_scores=tuple(round(result.score, 6) for result in results),
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            python_syntax_valid=python_syntax_valid(generated),
        )
