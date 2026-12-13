"""
Test setup. The tests use the offline hash embedding backend, so they need no
model download and run the same on every machine. They test the plumbing
(chunking, MCP server, agent loop), not the quality of E5 retrieval.
"""

import os
import tempfile
from pathlib import Path

# Must be set before server modules are imported.
_TMP = tempfile.mkdtemp(prefix="kettle_tests_")
os.environ["RAG_EMBEDDINGS"] = "hash"
os.environ["RAG_CHROMA_PATH"] = str(Path(_TMP) / "chroma_db")

import pytest  # noqa: E402

from server.config import CONFIG  # noqa: E402
from server.indexer import index_documents  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def built_index():
    """Build the index once for the whole test run."""
    index_documents(CONFIG["documents_path"], CONFIG["chroma_path"], CONFIG["collection"])
