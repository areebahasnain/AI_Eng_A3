# Assignment 03 demo recording plan

**Target length:** 5–7 minutes. Record the application terminal and narrate the evidence. Show real output from your machine; do not use the representative request in the report as if it were a captured trace.

## Before recording

1. Install Docker Desktop and ensure it is running.
2. From this project directory, run `docker compose up -d --build`.
3. Run `docker compose exec app uv sync` and `docker compose exec app uv run rag-index`.
4. Pull the configured model once: `docker compose exec ollama ollama pull qwen3:1.7b`.
5. Start the agent with JSON-RPC logging: `docker compose exec app env RAG_DEBUG=1 uv run python -m client.main --agent`.

The first model and embedding downloads can take time. Start recording after setup and indexing finish.

## Recording outline and narration

### 1. Explain the indexed data (about 45 seconds)

Show `data/documents/` and the indexer. Explain that each source text is embedded by `intfloat/multilingual-e5-small` and persisted in ChromaDB. Point out the 900-character passages, 120-character overlap, and source/index metadata. Show actual `rag-index` output and report the actual files and passage count.

### 2. Demonstrate semantic retrieval (about 60 seconds)

Run the standalone ChromaDB step with `docker compose exec app uv run python steps/01_chromadb.py`. Show its “warm drink because it is freezing” query and the actual returned source. Explain that related wording can match without exact keyword overlap, then show distance and top-k behavior.

### 3. Show MCP discovery and a call (about 60 seconds)

In the interactive client startup, point out `initialize`, `tools/list`, and the discovered `search`, `list_documents`, and `get_document` tools. Ask “What time do you close on Friday?” In the debug trace, show `tools/call` with its query and the result with its source. Explain that MCP standardizes tool discovery and invocation; the server and ChromaDB perform retrieval.

### 4. Run five RAG questions (about 90 seconds)

Ask these questions individually, and narrate the actual retrieved sources and answer quality:

1. What time do you close on Friday?
2. Can I bring my dog?
3. What can I order without dairy?
4. What plant-based food can I get?
5. Do you have cat food?

For question 5, check that the answer says the documents do not list cat food. If the model invents an answer, stop and show the prompt/safeguard change you make before recording a corrected run.

### 5. Demonstrate the ReAct challenge (about 2 minutes)

Ask: “I’m planning to visit the cafe with my cat. Can I bring it, what food options are available, and are there any dietary considerations I should know about?” Show at least three distinct agent decisions in the terminal, including tool name, arguments, and returned source passages. Explain that the Python client executes each call and returns its result to the model. The answer should distinguish confirmed dog policy from the missing cat policy, give cited food/dietary details, and mention cross-contact concerns.

### 6. Show a safe stop (about 45 seconds)

Run one unsupported question such as “Is there a cat play area?” Confirm the answer identifies that the corpus does not establish this. Then set a small cap (`RAG_MAX_AGENT_STEPS=1`) in a fresh run to demonstrate the explicit stop message if the model needs another lookup. End by summarizing the loop limit and remaining retrieval/model limitations.

## Capture checklist

- [ ] Actual index output and passage count
- [ ] Five question/result pairs, with source files visible
- [ ] MCP initialize and tools/list
- [ ] At least one real tools/call JSON-RPC request and response
- [ ] Three or more ReAct decisions for the cat challenge
- [ ] Unsupported question answered without an invented policy
- [ ] Step-limit behavior or corrective handling shown
- [ ] Report updated with observed outputs and any deviations

## Offline control-flow preview

For a dependency-free preview before the live environment is available, run python tools/offline_agent_walkthrough.py. It exercises the agent controller with scripted model decisions and mock tool results. The console labels these as offline fixtures; do not present them as live retrieval or model output. This preview does not satisfy the live recording checklist above.
