"""Run the versioned code-task retrieval benchmark with lexical or semantic embeddings."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

# This benchmark intentionally evaluates the PyTorch MiniLM adapter. In a shared ML
# environment, an unrelated TensorFlow/Keras installation must not change that backend.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from code_rag import Document, HashingEmbedder, InMemoryVectorStore, RetrievalCase
from code_rag.evaluation import evaluate_retrieval
from code_rag.retrieval import SentenceTransformerEmbedder

MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/semantic_retrieval.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embedder", choices=("hashing", "minilm"), required=True)
    parser.add_argument("--cache-folder", type=Path, default=Path(".cache/models"))
    args = parser.parse_args()

    source_bytes = args.input.read_bytes()
    payload = json.loads(source_bytes)
    documents = [Document(id=item["id"], text=item["text"]) for item in payload["documents"]]
    cases = [
        RetrievalCase(query=item["query"], relevant_ids=frozenset(item["relevant_ids"]))
        for item in payload["cases"]
    ]
    if args.embedder == "hashing":
        embedder = HashingEmbedder()
        model = {"kind": "hashing", "dimensions": embedder.dimensions}
    else:
        embedder = SentenceTransformerEmbedder(
            MINILM_MODEL,
            revision=MINILM_REVISION,
            cache_folder=str(args.cache_folder),
            device="cpu",
        )
        load_started = time.perf_counter()
        embedder.encode(["model warmup"])
        model = {
            "kind": "sentence-transformer",
            "name": MINILM_MODEL,
            "revision": MINILM_REVISION,
            "device": "cpu",
            "load_seconds": round(time.perf_counter() - load_started, 3),
        }

    started = time.perf_counter()
    store = InMemoryVectorStore(embedder)
    store.add(documents)
    result_at_1 = evaluate_retrieval(store, cases, top_k=1)
    result_at_3 = evaluate_retrieval(store, cases, top_k=3)
    rows = []
    for case in cases:
        retrieved = store.search(case.query, k=3)
        rows.append(
            {
                "query": case.query,
                "relevant_ids": sorted(case.relevant_ids),
                "retrieved": [
                    {"id": item.document.id, "score": round(item.score, 6)} for item in retrieved
                ],
            }
        )
    report = {
        "benchmark": payload["name"],
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "documents": len(documents),
        "cases": len(cases),
        "model": model,
        "metrics": {"at_1": asdict(result_at_1), "at_3": asdict(result_at_3)},
        "evaluation_seconds": round(time.perf_counter() - started, 3),
        "runtime": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "sentence_transformers": package_version("sentence-transformers"),
            "transformers": package_version("transformers"),
            "torch": package_version("torch"),
        },
        "results": rows,
        "limits": (
            "Small authored task-retrieval fixture; not HumanEval generation correctness, "
            "independent model evaluation, or a latency benchmark."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), **report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
