"""
The indexer

Reads the text files, splits them into overlapping passages, and stores them in ChromaDB.
Uses the multilingual embedding model intfloat/multilingual-e5-small.
"""

import os

# Silence the sentence-transformers progress bars.
os.environ["TQDM_DISABLE"] = "1"

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pathlib import Path
from server.config import CONFIG

# E5 expects a marker on stored documents.
EMBEDDING_FUNCTION = SentenceTransformerEmbeddingFunction(
    model_name=CONFIG["embedding_model"]
)
E5_DOCUMENT_PREFIX = "passage: "
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE,
                      overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into bounded, overlapping passages near whitespace boundaries."""
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not text:
        return []
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than it")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        passage = text[start:end].strip()
        if passage:
            chunks.append(passage)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
        while start < len(text) and text[start].isspace():
            start += 1
    return chunks


def load_text_files(documents_path: Path) -> list[dict]:
    """
    Read every .txt file in the given folder.

    Returns:
        [{"filename": "xxx.txt", "content": "..."}, ...]
    """
    files = []

    for txt_file in documents_path.glob("*.txt"):
        content = txt_file.read_text(encoding="utf-8")
        files.append({
            "filename": txt_file.name,
            "content": content,
        })
        print(f"  read: {txt_file.name} ({len(content)} chars)")

    return files


def index_documents(
    documents_path: Path,
    chroma_path: Path,
    collection_name: str = "documents",
) -> int:
    """
    Split the source files into passages and index them in ChromaDB.

    Args:
        documents_path: folder holding the .txt files
        chroma_path: where ChromaDB stores its data
        collection_name: name of the collection

    Returns:
        How many source files were indexed.
    """
    print("=== Indexing ===")
    print(f"Documents: {documents_path}")
    print(f"ChromaDB:  {chroma_path}")

    # 1. Read the files
    print("\n[1] Reading the text files")
    files = load_text_files(documents_path)
    print(f"  -> {len(files)} files read")

    if not files:
        print("Warning: no text files found")
        return 0

    # 2. Open ChromaDB in persistent mode
    print("\n[2] Opening ChromaDB")
    client = chromadb.PersistentClient(path=str(chroma_path))

    # Drop any existing collection and start over. Adding an id that already
    # exists does not overwrite it, so rebuilding in place would not work.
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)
        print(f"  dropped the existing collection '{collection_name}'")

    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION
    )
    print(f"  created collection '{collection_name}'")
    print(f"  embedding model: {CONFIG['embedding_model']}")

    # 3. Store bounded passages with source and position metadata.
    print("\n[3] Indexing")
    records = []
    for f in files:
        chunks = split_into_chunks(f["content"])
        for index, chunk in enumerate(chunks):
            records.append({
                "id": f"{f['filename']}::{index:03d}",
                "document": f"{E5_DOCUMENT_PREFIX}{chunk}",
                "metadata": {
                    "source": f["filename"],
                    "chunk_index": index,
                    "chunk_count": len(chunks),
                },
            })
        print(f"  {f['filename']}: {len(chunks)} passage(s), {len(f['content'])} chars")

    collection.add(
        ids=[record["id"] for record in records],
        documents=[record["document"] for record in records],
        metadatas=[record["metadata"] for record in records],
    )

    print(f"\n=== Done: {len(files)} files split into {len(records)} passages ===")
    return len(files)


def main() -> None:
    """Entry point for the rag-index command."""
    index_documents(
        documents_path=CONFIG["documents_path"],
        chroma_path=CONFIG["chroma_path"],
    )


# When run directly
if __name__ == "__main__":
    main()
