"""
The indexer

Reads the cafe text files, splits them into section chunks, embeds them and
stores them in ChromaDB (with source / section / chunk_index metadata).

    uv run rag-index
"""

import os
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")

import chromadb

from server.chunking import chunk_document
from server.config import CONFIG
from server.embeddings import embed_passages


def load_text_files(documents_path: Path) -> list[dict]:
    """Read every .txt file in the folder: [{"filename", "content"}, ...]."""
    files = []
    for txt_file in sorted(documents_path.glob("*.txt")):
        content = txt_file.read_text(encoding="utf-8")
        files.append({"filename": txt_file.name, "content": content})
        print(f"  read: {txt_file.name} ({len(content)} chars)")
    return files


def index_documents(documents_path: Path, chroma_path: Path, collection_name: str = "documents") -> int:
    """Chunk, embed and store the files. Returns the number of chunks stored."""
    print("=== Indexing ===")
    print(f"Documents: {documents_path}")
    print(f"ChromaDB:  {chroma_path}")

    print("\n[1] Reading the text files")
    files = load_text_files(documents_path)
    if not files:
        print("Warning: no text files found")
        return 0

    print("\n[2] Splitting into section chunks")
    chunks = []
    for f in files:
        chunks.extend(chunk_document(f["filename"], f["content"]))
    print(f"  -> {len(files)} files became {len(chunks)} chunks")

    print("\n[3] Embedding and storing in ChromaDB")
    client = chromadb.PersistentClient(path=str(chroma_path))
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)  # rebuild from scratch
    # We compute the vectors ourselves, so no embedding function is attached.
    collection = client.create_collection(collection_name, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embed_passages([c["text"] for c in chunks]),
        metadatas=[
            {"source": c["source"], "section": c["section"], "chunk_index": c["chunk_index"]}
            for c in chunks
        ],
    )
    print(f"\n=== Done: {len(chunks)} chunks stored ===")
    return len(chunks)


def main() -> None:
    """Entry point for the rag-index command."""
    index_documents(CONFIG["documents_path"], CONFIG["chroma_path"], CONFIG["collection"])


if __name__ == "__main__":
    main()
