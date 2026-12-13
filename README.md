# The Wandering Kettle - Knowledge Assistant

AI Engineering, Assignment 03 - **Hamza Sheikh**

A local question-answering assistant for a fictional cafe: vector search (ChromaDB + E5),
retrieval exposed through MCP, an LLM (Qwen3 1.7B via Ollama) that answers from the retrieved
text, and an iterative ReAct agent. Runs locally on CPU. No Docker and no paid API.

Demo video: _add your link here_

## How it fits together

```
question -> Python client -> Ollama LLM  (chooses a tool)
                |
                +-- MCP tool call over stdio --> MCP server --> ChromaDB (E5 vectors) --> cafe documents
                |
                +-- passages -> LLM -> answer     (ReAct: repeat the tool step until enough evidence)
```

## What is where

| Part | What | Files |
|---|---|---|
| A | Load, chunk, embed, store, search. Improvement: section chunking + metadata, compared with the baseline | `src/server/indexer.py`, `src/server/chunking.py`, `src/server/embeddings.py`, `part_a/compare_retrieval.py`, `steps/01_chromadb.py` |
| B | MCP server (3 tools), raw JSON-RPC and SDK clients | `src/server/main.py`, `steps/02_mcp_raw.py`, `steps/03_mcp_sdk.py` |
| C | One-shot RAG client with a grounding check | `src/client/main.py`, `src/client/grounding.py`, `steps/04_rag.py` |
| D | ReAct loop (plain Python), Ollama + MCP wiring | `src/client/react.py`, `part_d/react_agent.py` |
| - | Report, tests, demo | `report/`, `tests/`, `demo/` |

MCP tools: `search(query, top_k)`, `list_documents()`, `get_document(name)`.

## Setup (Windows PowerShell)

Install Python 3.14, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/), and start Ollama.

```powershell
ollama pull qwen3:1.7b
uv sync --python 3.14
uv run rag-index          # builds the ChromaDB index (downloads the E5 model on first use)
```

## Run

```powershell
# Part A
uv run python steps/01_chromadb.py
uv run python part_a/compare_retrieval.py

# Part B
uv run python steps/02_mcp_raw.py
uv run python steps/03_mcp_sdk.py

# Part C (interactive; type quit to leave)
uv run python -m client.main

# Part D
uv run python part_d/react_agent.py --challenge   # the cat question
uv run python part_d/react_agent.py               # your own questions

# Everything in the order of the assignment, for the screen recording
uv run python demo/run_demo.py
```

`.\scripts\capture_evidence.ps1` saves the real output of every part into `logs\` for the report.

## Tests

```powershell
uv run pytest -v
```

The tests use a small offline embedding backend (`RAG_EMBEDDINGS=hash`), so they need no model
download. They check the plumbing: chunking, the MCP server (in-process and over real stdio),
the grounding check, and the ReAct loop driven by a scripted LLM. They do **not** measure E5 retrieval
quality or Qwen answer quality; that is what the demo and logs are for. Never use the `hash`
backend for results.

## Notes

- Results in the report and video must come from your own run with E5 and Qwen.
- The small model can still misread a passage. The grounding check and the CONFIRMED / NOT CONFIRMED
  answer format reduce this but do not remove it.

## Credits

- Starter project: [t-ishii66/mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch)
- [ChromaDB](https://docs.trychroma.com/), [Model Context Protocol](https://modelcontextprotocol.io/),
  [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), [Ollama](https://ollama.com/)
