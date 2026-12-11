# Assignment 03 — Knowledge Assistant Bot

This folder contains the Assignment 03 implementation based on the supplied [MCP RAG from scratch starter](https://github.com/t-ishii66/mcp-rag-from-scratch). The assignment work adds overlapping document passages, source-aware retrieval, and an opt-in evidence-based ReAct agent.

## What is included

- `src/` — MCP server, indexing and retrieval, interactive client, and agent mode
- `data/documents/` — cafe knowledge base used by the example
- `tests/` — indexer tests
- `SUBMISSION_REPORT.md` and `output/pdf/Assignment_03_Report.pdf` — editable and PDF reports
- `DEMO_SCRIPT.md` — steps for recording a live run
- `tools/offline_agent_walkthrough.py` — deterministic walkthrough of the real agent controller using explicitly mocked model/tool responses

## Offline walkthrough

From this directory, run:

```powershell
python tools/offline_agent_walkthrough.py
```

This previews agent control flow without Docker, Ollama, or ChromaDB. Its scripted output is not a live RAG result and does not replace the live demo described in `DEMO_SCRIPT.md`.

## Live setup

The project uses Docker Compose to run the app environment and Ollama. Start the services, index the documents, then follow the commands in `DEMO_SCRIPT.md` to run the agent. First-time setup downloads the embedding model and the configured Ollama model. This environment did not have Docker, `uv`, or Ollama available, so the live stack and live demo recording have not been verified here.

## Report

- [PDF report](output/pdf/Assignment_03_Report.pdf)
- [Editable report](SUBMISSION_REPORT.md)
- [Live demo instructions](DEMO_SCRIPT.md)
