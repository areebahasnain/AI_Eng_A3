"""Settings. Read from the environment when set, otherwise use a default."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent

CONFIG = {
    # Where the cafe text files live
    "documents_path": Path(os.environ.get("RAG_DOCUMENTS_PATH", PROJECT_ROOT / "data" / "documents")),
    # Where ChromaDB keeps its data
    "chroma_path": Path(os.environ.get("RAG_CHROMA_PATH", PROJECT_ROOT / "chroma_db")),
    # Which model Ollama runs
    "ollama_model": os.environ.get("OLLAMA_MODEL", "qwen3:1.7b"),
    # Embedding model (downloaded from Hugging Face on first use)
    "embedding_model": "intfloat/multilingual-e5-small",
    # Name of the ChromaDB collection used by the indexer and the server
    "collection": "documents",
}
