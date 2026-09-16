# Evaluated Code RAG Pipeline

A reusable retrieval-augmented code generation pipeline derived from the original HumanEval/FAISS notebook. The repository now separates document indexing, retrieval, prompt construction, generation, and evaluation so each stage can be tested independently.

## Architecture

```mermaid
flowchart LR
    A[Code examples or HumanEval records] --> B[Embedding adapter]
    B --> C[Vector store]
    Q[Developer task] --> D[Top-k retrieval]
    C --> D
    D --> E[Prompt with source ids and scores]
    E --> F[Generator adapter]
    F --> G[Generated code]
    G --> H[Syntax and latency checks]
```

## Engineering decisions

- `HashingEmbedder` is a deterministic, dependency-free lexical baseline used by tests and CI.
- `SentenceTransformerEmbedder` preserves the semantic MiniLM approach from the notebook and loads the model only when used.
- `TransformersGenerator` keeps generation local and lazy, so importing the package does not download a model.
- The in-memory vector store is appropriate for the small HumanEval-scale experiment. A persistent vector database would add operational complexity without solving a current scale or durability requirement.
- A web API, agent loop, database, and Docker image were intentionally not added. This repository evaluates a pipeline component; it is not yet an inference product.

## Retrieval evaluation

The checked-in evaluation fixture contains four queries with explicit relevant-document ids. The offline lexical baseline produced the following measured result on 15 September 2026:

| Metric | Result |
|---|---:|
| Cases | 4 |
| Recall@2 | 1.0000 |
| Mean reciprocal rank | 1.0000 |
| Queries with no relevant hit | 0 |

This small fixture verifies the evaluation machinery and guards regressions; it is not evidence of HumanEval code-generation correctness.

### Semantic retrieval benchmark

The versioned `small-code-task-retrieval-v1` fixture contains 12 short documents and 24
paraphrased queries. It is deliberately more difficult than the four-case smoke fixture.
Both retrievers were run on the same source checksum; detailed rankings, failures, runtime
versions and limitations are stored in `docs/retrieval-hashing.json` and
`docs/retrieval-minilm.json`.

| Retriever | Recall@1 | Recall@3 | MRR@3 |
|---|---:|---:|---:|
| 256-dimension hashing baseline | 0.6250 | 0.7500 | 0.6736 |
| MiniLM CPU, pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | 0.9583 | 1.0000 | 0.9792 |

MiniLM is the public Apache-2.0
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
model. The measured difference applies only to this small authored fixture; it is not an
independent retrieval benchmark or code-generation score. The benchmark uses the model's
safetensors file, disables remote code, fixes CPU execution and records the exact model
revision and dependency versions. Model caches remain ignored.

Run it with:

```bash
PYTHONPATH=src python scripts/evaluate_retrieval.py
PYTHONPATH=src python scripts/benchmark_retrieval.py --embedder hashing --output artifacts/hashing.json
# after installing the optional ML dependencies; downloads the pinned public model once
PYTHONPATH=src python scripts/benchmark_retrieval.py --embedder minilm --output artifacts/minilm.json
```

## Install

Core retrieval has no third-party runtime dependencies:

```bash
python -m pip install -e ".[dev]"
```

For the MiniLM and Hugging Face adapters used by the original experiment:

```bash
python -m pip install -e ".[ml,dev]"
```

Model weights download on first use. Keep model caches outside Git.

## Example

```python
from code_rag import CodeRAG, Document, HashingEmbedder, InMemoryVectorStore
from code_rag.pipeline import TransformersGenerator

store = InMemoryVectorStore(HashingEmbedder())
store.add([Document("word-count", "Count words with text.split() and len().")])
rag = CodeRAG(store, TransformersGenerator(), top_k=1)
response = rag.answer("Write a Python word-count function")
print(response.retrieved_ids, response.python_syntax_valid, response.generated_text)
```

Every response includes retrieved source ids, similarity scores, end-to-end latency, and a
Python syntax check. The generator enforces a bounded positive output-token budget, accepts
only a decoder-only causal model, uses evaluation mode and decodes only newly generated
tokens rather than echoing the prompt. Syntax validity is a guardrail, not proof that generated
code is semantically correct or safe to execute.

## Test and quality checks

```bash
pytest -q
ruff check src tests scripts
ruff format --check src tests scripts
```

Nine tests cover ranking, duplicate ids, prompt provenance, retrieval metrics, invalid ground
truth, lazy pinned model loading, token budgets, continuation-only decoding and invalid
generated Python. GitHub Actions runs these checks plus both offline hashing evaluations
without requiring model downloads or API keys. The checked-in semantic report comes from an
actual local MiniLM run at the recorded revision; it is not re-downloaded in every CI run.

## Repository map

```text
src/code_rag/retrieval.py     embedders, documents, and vector search
src/code_rag/pipeline.py      prompt, generation adapter, and response metadata
src/code_rag/evaluation.py    Recall@k and MRR evaluation
scripts/evaluate_retrieval.py repeatable evaluation entry point
scripts/benchmark_retrieval.py versioned hashing/MiniLM comparison
data/                         labeled retrieval fixture
docs/                         actual detailed retrieval reports
tests/                        offline test suite
RAG_Pipeline.ipynb            original exploration
```

## Remaining gaps

- Expand the authored semantic fixture into an independently labeled, versioned
  HumanEval-derived relevance set.
- Add sandboxed functional code tests before reporting answer correctness.
- Run and evaluate the public CodeGen generator itself; this overhaul verifies the adapter's
  token boundary and failure contracts but does not report unmeasured generation quality.
