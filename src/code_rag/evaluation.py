from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .retrieval import InMemoryVectorStore


@dataclass(frozen=True)
class RetrievalCase:
    query: str
    relevant_ids: frozenset[str]


@dataclass(frozen=True)
class EvaluationResult:
    cases: int
    top_k: int
    recall_at_k: float
    mean_reciprocal_rank: float
    failures: tuple[str, ...]


def evaluate_retrieval(
    store: InMemoryVectorStore, cases: Sequence[RetrievalCase], top_k: int = 3
) -> EvaluationResult:
    if not cases:
        raise ValueError("at least one evaluation case is required")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    for case in cases:
        if not case.relevant_ids:
            raise ValueError("each case must contain at least one relevant document id")
        unknown = case.relevant_ids - store.document_ids
        if unknown:
            raise ValueError(
                f"relevant document ids are missing from the corpus: {sorted(unknown)}"
            )
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    failures: list[str] = []

    for case in cases:
        results = store.search(case.query, k=top_k)
        retrieved = [result.document.id for result in results]
        hits = case.relevant_ids.intersection(retrieved)
        recalls.append(len(hits) / len(case.relevant_ids))
        rank = next(
            (
                index
                for index, document_id in enumerate(retrieved, start=1)
                if document_id in case.relevant_ids
            ),
            None,
        )
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        if not hits:
            failures.append(case.query)

    return EvaluationResult(
        cases=len(cases),
        top_k=top_k,
        recall_at_k=round(sum(recalls) / len(recalls), 4),
        mean_reciprocal_rank=round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
        failures=tuple(failures),
    )
