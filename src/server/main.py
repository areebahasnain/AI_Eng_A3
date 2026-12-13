"""
The MCP server

Offers three tools over the cafe documents, spoken over stdio as JSON-RPC 2.0.
MCP only standardises how a client discovers and calls these tools. The actual
searching is done by ChromaDB inside the search() function below.

Debug mode: RAG_DEBUG=1 prints what the server is doing to stderr.
(stdout belongs to the JSON-RPC traffic and must stay clean.)
"""

import os
import sys

os.environ.setdefault("TQDM_DISABLE", "1")

import chromadb
from mcp.server.mcpserver import MCPServer

from server.config import CONFIG
from server.embeddings import embed_query

DEBUG = os.environ.get("RAG_DEBUG", "").lower() in ("1", "true", "yes")


def debug_log(message: str) -> None:
    if DEBUG:
        print(f"[DEBUG] {message}", file=sys.stderr)


mcp = MCPServer("rag-search-server")

_collection = None


def get_collection():
    """Connect to ChromaDB on first use."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CONFIG["chroma_path"]))
        _collection = client.get_collection(CONFIG["collection"])
        debug_log(f"connected to ChromaDB at {CONFIG['chroma_path']}")
    return _collection


def _document_names() -> list[str]:
    return sorted(p.name for p in CONFIG["documents_path"].glob("*.txt"))


@mcp.tool()
def search(query: str, top_k: int = 5) -> str:
    """
    Search the documents of a cafe called The Wandering Kettle.

    Use this to answer questions about the menu, prices, opening hours,
    location, wifi and power sockets, animals, allergies and dietary options,
    the staff handbook, and the history of the shop. Search one topic per call.

    Args:
        query: What to search for, e.g. "opening hours" or "can I bring a dog"
        top_k: How many passages to return (default: 5)

    Returns:
        The best matching passages, each with its source file, section and
        distance score (smaller means closer).
    """
    debug_log(f"search() query={query!r} top_k={top_k}")
    results = get_collection().query(
        query_embeddings=[embed_query(query)],
        n_results=max(1, min(int(top_k), 10)),
    )

    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    dists = results["distances"][0] if results["distances"] else []
    if not docs:
        return "No matching passages were found."

    lines = []
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        lines.append(f"[{i}] source: {meta.get('source', 'unknown')} | section: {meta.get('section', '-')} (distance: {dist:.2f})")
        lines.append(doc)
        lines.append("")
    return "\n".join(lines)


@mcp.tool()
def list_documents() -> str:
    """
    List the names of the document files that can be searched.

    Use this when the question is about what information is available,
    not about the contents of the cafe documents.

    Returns:
        The file names, one per line.
    """
    debug_log("list_documents()")
    return "\n".join(_document_names())


@mcp.tool()
def get_document(name: str) -> str:
    """
    Return one document file in full, by its exact file name.

    Use this when the file name is already known, for example from
    list_documents. To find something by meaning, use search instead.

    Args:
        name: The file name, e.g. "faq.txt"

    Returns:
        The whole text of that file.
    """
    debug_log(f"get_document({name!r})")
    # Only names from the document list are allowed (no paths, no "..").
    if name not in _document_names():
        return f"There is no document named {name}. Available: {', '.join(_document_names())}"
    return (CONFIG["documents_path"] / name).read_text(encoding="utf-8")


if __name__ == "__main__":
    debug_log("MCP server starting")
    mcp.run()
