# Assignment 03: Building a Knowledge Assistant Bot

**Project:** The Wandering Kettle RAG assistant

**Implementation:** Python, ChromaDB, `intfloat/multilingual-e5-small`, MCP SDK v2, and Ollama

**Validation status:** Source changes are prepared; live execution and the required video recording remain pending because Docker, `uv`, Ollama, and the project dependencies are unavailable in the current environment. Do not treat the example exchanges below as captured runtime output.

## A. RAG pipeline and retrieval improvement

The source corpus contains seven cafe documents: menu, drinks, allergens, hours and access, FAQ, staff handbook, and story. The indexer reads these UTF-8 text files, prefixes stored text with `passage: ` for the multilingual E5 embedding model, and stores vectors in persistent ChromaDB. Queries are prefixed with `query: `; ChromaDB ranks the query vector against passage vectors using cosine distance (lower means closer). The MCP `search` tool returns source filenames, passage positions, and distances so the answer can be traced to evidence.

The starter project stored each complete file as one vector. I implemented the Part A improvement: 900-character passages with 120 characters of overlap, split near whitespace boundaries. Each indexed passage has an ID derived from its source filename and order, plus `source`, `chunk_index`, and `chunk_count` metadata. `list_documents` now returns unique source filenames, and `get_document` reassembles a source file in passage order. This preserves the existing MCP tools while allowing search to return a focused section rather than an entire long file. The improvement has not been run in this environment; the actual passage count, retrieval quality, and comparison should be recorded from the demo run.

Embeddings let semantically related text match even when the query uses different wording. For example, a query about a warm drink on a cold day may retrieve the drinks passage describing thick drinking chocolate even when those exact query words are absent. A keyword search may miss that relationship. Top-k retrieval controls how many candidates reach the model: a small k is focused but can omit a useful source; a large k increases context and may add irrelevant passages. Chunking can improve focus, but it can also split context, which is why overlap and source metadata are retained.

## B. Retrieval through MCP

The server exposes three tools: `search(query, top_k)`, `list_documents()`, and `get_document(name)`. The client starts the server as a child process over stdio, performs the MCP `initialize` handshake, calls `tools/list` to discover tool descriptions and input schemas, then issues `tools/call` when a tool is needed. MCP standardizes discovery and invocation; it does not perform embedding or retrieval itself. ChromaDB and the server implement that underlying work.

A representative sanitized exchange has the following shape; replace it with the captured `RAG_DEBUG=1` trace during recording:

```json
{
  "jsonrpc": "2.0", "id": 7, "method": "tools/call",
  "params": {
    "name": "search",
    "arguments": {"query": "Can I bring my cat?", "top_k": 5}
  }
}
```

The server responds with a JSON-RPC result containing text passages and metadata such as `source: faq.txt`. The request ID and exact passages are generated at runtime; none are claimed here as observed. In a real exchange, the application receives the result and passes it back to Ollama as tool history.

## C. LLM and RAG

The one-shot RAG path gives Ollama the user question and MCP tool definitions. Ollama may request a tool; the Python client validates the requested function name, calls it through MCP, and sends retrieved text back to Ollama to draft a response. The LLM chooses a tool but does not execute it. For questions with no supporting evidence, the client prompt instructs the model to state what the documents do not establish rather than fill gaps from general knowledge. Because vector retrieval always returns nearest candidates, this behavior must be checked with an out-of-corpus question during the recording.

Suggested five questions for the recorded run are: (1) “What time do you close on Friday?” (`hours_access.txt`); (2) “Can I bring my dog?” (`faq.txt`); (3) “What can I order without dairy?” (`allergens.txt`, with menu details); (4) “What plant-based food can I get?” (`allergens.txt` and `menu_food.txt`); and (5) “Do you have cat food?” (not specified in the cafe documents). A correct answer to the last question should say the documents do not list cat food, not invent a menu item.

## D. Iterative ReAct agent

I added `src/client/agent.py` and an opt-in `--agent` mode to the interactive client. Each step sends the current message history and discovered MCP tools to Ollama. If Ollama proposes a call, Python—not the model—checks the tool against the server-discovered allowlist, parses and validates its arguments, clamps `top_k` to 1–5, and invokes the MCP session. The assistant tool call and tool result are appended to history before the next model decision. Identical calls are not repeated. Invalid arguments and MCP errors are returned to the model as tool feedback. The loop has a five-decision limit by default (`RAG_MAX_AGENT_STEPS` can change it) and returns an explicit incomplete-evidence message at the limit.

The challenge scenario asks whether a visitor may bring a cat, what food is available, and what dietary issues matter. The documents confirm that dogs may use the small terrace and assistance animals are welcome anywhere (`faq.txt`); they do not state a cat policy, so the answer must not assume cats are allowed. Food examples include roasted vegetable and hummus sandwich ($5.60), rice porridge ($5.00), and mushroom toast ($6.60; plant-based if butter is omitted) (`menu_food.txt`, `allergens.txt`). The dietary notes say the rice porridge and roasted vegetable sandwich contain no dairy, and the mushroom toast can be made plant-based without butter. The kitchen cannot guarantee any item is free of traces because food is handled near other ingredients on one preparation surface. Visitors with a serious allergy should confirm directly with staff. These are source-document facts, not runtime model output.

The one-shot flow performs one tool decision and then writes an answer. ReAct keeps the tool call and result in conversation history, allowing a later model decision to request another source or search before answering. The agent still depends on model tool selection and retrieval ranking; its prompt and step limit reduce, but do not eliminate, unsupported answers or missed evidence.

## Run and evidence checklist

From the project root, start Docker Compose, install the project with `uv sync`, index the corpus with `uv run rag-index`, and pull the configured Ollama model (`qwen3:1.7b`). Then run `RAG_DEBUG=1 uv run python -m client.main --agent` inside the app container. Follow [DEMO_SCRIPT.md](DEMO_SCRIPT.md) to capture: a five-question retrieval segment, initialization and tool discovery, a request/result trace, the multi-step cat challenge, an unsupported question, and a stop/recovery case. Include the actual output and screenshots in the final report after running it. At this time no runtime test, retrieval result, or video has been captured, so the report intentionally does not claim otherwise.
