# cRAG

Small, modular Retrieval-Augmented Generation (RAG) toolkit for LLM operations (LLMOPS). Designed to help build reproducible pipelines for document ingestion, embedding, retrieval, and context-aware generation.

## Key features
- Ingest documents from files, URLs, and simple data sources
- Pluggable vector stores and embedding providers
- Query-time context assembly and LLM orchestration
- Tools for caching, evaluation, and lightweight testing
- Configuration-driven pipelines for reproducibility

## Quickstart

Prerequisites
- Python 3.10+
- pip

Install (example)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Basic usage
```bash
# ingest documents
python -m crag.ingest --path ./data

# build embeddings
python -m crag.index --store local_vector_store

# run a query
python -m crag.query --q "Summarize the deployment steps"
```

## Configuration
- config/*.yaml — pipeline definitions (ingest, index, retrieval, LLM settings)
- env.sample — environment variables for API keys and stores
Configure vector store, embedding model, and LLM provider in the YAML files.

## Project layout
- crag/ — core modules: ingest, index, retrieval, query, utils
- tests/ — unit and integration tests
- examples/ — small demo pipelines
- docs/ — design notes and architecture diagrams

## Development
- Run linting and tests
```bash
pip install -r dev-requirements.txt
pytest
```
- Follow conventional commits and open PRs for features/bugfixes.

## Contributing
- Fork, branch from main, open PR
- Include tests and update docs
- Keep changes modular and configurable

## License
MIT — see LICENSE file
