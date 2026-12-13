# AI Engineering — Assignment 03

## The Wandering Kettle: Knowledge Assistant Bot

This submission builds a local question-answering assistant over the provided cafe documents. It demonstrates vector search, retrieval-augmented generation (RAG), MCP tool exposure, and a Python ReAct loop.

## Repository contents

- `steps/` — progressive ChromaDB, raw MCP, SDK MCP, and RAG examples
- `part_a/` — baseline/chunked retrieval experiment and observations
- `part_b/` and `part_c/` — MCP and RAG execution logs
- `part_d/` — ReAct implementation, run output, and supplied test log
- `src/` — MCP server, indexer, and client
- `data/documents/` — seven source documents
- `tests/` — automated tests
- `report/A3_Knowledge_Assistant_Report.docx` — assignment report

## Run on Windows

Install Python 3.14, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/). Start Ollama and pull the configured model, then run from this directory:

```powershell
ollama pull qwen3:1.7b
uv sync --python 3.14
$env:OLLAMA_HOST = "http://localhost:11434"
$env:OLLAMA_MODEL = "qwen3:1.7b"

# Part A: retrieval experiments
uv run python steps/01_chromadb.py
uv run python part_a/chunked_retrieval.py

# Part B: MCP examples
uv run python steps/02_mcp_raw.py
uv run python steps/03_mcp_sdk.py

# Part C: RAG
uv run rag-index
uv run python steps/04_rag.py
uv run python -m client.main

# Part D: ReAct agent
uv run python part_d/react_agent.py

# Automated tests
uv run pytest -v
```

The embedding model downloads on first use. Supplied terminal outputs and test logs are included for reference; they are records from the supplied archive, not a fresh run from this GitHub checkout.
