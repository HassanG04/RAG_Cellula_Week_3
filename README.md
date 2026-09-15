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

Run it with:

```bash
PYTHONPATH=src python scripts/evaluate_retrieval.py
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

Every response includes retrieved source ids, similarity scores, end-to-end latency, and a Python syntax check. Syntax validity is a guardrail, not proof that generated code is semantically correct or safe to execute.

## Test and quality checks

```bash
pytest -q
ruff check src tests scripts
ruff format --check src tests scripts
```

Five tests cover ranking, duplicate ids, prompt provenance, retrieval metrics, and invalid generated Python. GitHub Actions runs these checks and the retrieval evaluation without requiring model downloads or API keys.

## Repository map

```text
src/code_rag/retrieval.py     embedders, documents, and vector search
src/code_rag/pipeline.py      prompt, generation adapter, and response metadata
src/code_rag/evaluation.py    Recall@k and MRR evaluation
scripts/evaluate_retrieval.py repeatable evaluation entry point
data/                         labeled retrieval fixture
tests/                        offline test suite
RAG_Pipeline.ipynb            original exploration
```

## Remaining gaps

- Evaluate MiniLM retrieval on a larger, versioned HumanEval-derived relevance set.
- Add sandboxed functional code tests before reporting answer correctness.
- Measure generation latency and quality on explicitly named hardware/model versions.

