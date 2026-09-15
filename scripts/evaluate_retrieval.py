from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from code_rag import (
    Document,
    HashingEmbedder,
    InMemoryVectorStore,
    RetrievalCase,
    evaluate_retrieval,
)


def main() -> None:
    source = Path("data/retrieval_evaluation.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    store = InMemoryVectorStore(HashingEmbedder())
    store.add([Document(id=item["id"], text=item["text"]) for item in payload["documents"]])
    cases = [
        RetrievalCase(query=item["query"], relevant_ids=frozenset(item["relevant_ids"]))
        for item in payload["cases"]
    ]
    print(json.dumps(asdict(evaluate_retrieval(store, cases, top_k=2)), indent=2))


if __name__ == "__main__":
    main()
