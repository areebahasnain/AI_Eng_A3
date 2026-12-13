# Demo script (about 10 minutes)

Record your screen, open PowerShell in the project folder, make sure Ollama is running, then:

```powershell
uv run python demo/run_demo.py
```

The runner pauses between steps (press Enter) and prints a **SAY** box with the points to explain.
Numbers in brackets are the assignment's item numbers. Everything else on screen is real output.

| Time | Run | Explain |
|---|---|---|
| 0:00 | (intro) | Cafe assistant, four parts, local Ollama + ChromaDB + MCP. |
| 0:30 | Part A: `steps/01_chromadb.py` | (1,2) files loaded -> E5 embeddings -> ChromaDB -> nearest-vector search. (4) Embedding model, vector DB, similarity search, top-K. |
| 2:00 | Part A: `compare_retrieval.py` | (3) Five questions: what was retrieved, was it relevant. (4) The warm/freezing example: semantic beats keyword. (5) Improvement = section chunking + metadata; compare ranks, say honestly where it did not help. |
| 4:00 | Part B: `steps/02_mcp_raw.py` | (6,7) initialize, notifications/initialized (no id), tools/list (names + schemas), tools/call. |
| 5:00 | Part B: `steps/03_mcp_sdk.py` | (8,9) Server = `src/server/main.py`, client = SDK session, tools = search / list_documents / get_document. (10) Trace one call end to end. (11) MCP is the interface; ChromaDB does the searching. |
| 6:00 | Part C: five questions | (13,14) question -> LLM picks tool -> MCP call -> passages -> LLM answer. Read the grounding-check lines. |
| 7:00 | Part C: EV charging | (15) Not in the documents. Did it say "not specified"? If it made something up: prompt rule, citation rule, Python grounding check. |
| 8:00 | Part D: challenge request | (16-20) Show the PLAN, then each iteration: decision, tool + arguments, observation, next decision. Point at Reason / Act / Observe. Show the TRACE SUMMARY. |
| 9:00 | Part D: Saturday opening time | A case where the agent stops after one tool call and answers. |
| 9:30 | (wrap up) | One-shot vs ReAct. Limitation: the plan check counts calls, not topics, and a 1.7B model can misread a passage. Fix: map each plan item to a call, verify claims against quoted evidence. |

## Before recording

- [ ] `uv run rag-index` has been run, Ollama is running, `uv run pytest -v` passes
- [ ] Terminal font is large; window is wide enough that tables do not wrap
- [ ] You have run `demo/run_demo.py` once already, so model downloads do not appear on screen
