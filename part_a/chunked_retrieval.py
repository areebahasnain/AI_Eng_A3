"""
Part A: Improved RAG retrieval using document chunking.

Compares:
1. Baseline: one complete file = one ChromaDB document.
2. Improved: smaller paragraph-based chunks with source metadata.
"""

import os
os.environ["TQDM_DISABLE"] = "1"

from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

DOCUMENTS_PATH = Path("data/documents")
MODEL = "intfloat/multilingual-e5-small"

DOCUMENT_PREFIX = "passage: "
QUERY_PREFIX = "query: "
CHUNK_SIZE = 550

QUESTIONS = [
    "What time does the cafe close on Friday?",
    "Can I get oat milk in my coffee?",
    "Which drinks are caffeine free?",
    "What food can I eat without dairy?",
    "Are dogs allowed at the cafe?",
]


def load_documents():
    documents = []
    for path in sorted(DOCUMENTS_PATH.glob("*.txt")):
        documents.append((path.name, path.read_text(encoding="utf-8")))
    return documents


def create_chunks(documents):
    """Group paragraphs into chunks, retaining source information."""
    chunks = []

    for filename, content in documents:
        paragraphs = [
            p.strip() for p in content.split("\n\n") if p.strip()
        ]

        current = []
        current_length = 0
        chunk_index = 0

        for paragraph in paragraphs:
            if current and current_length + len(paragraph) > CHUNK_SIZE:
                chunks.append({
                    "id": f"{filename}::chunk_{chunk_index}",
                    "text": "\n\n".join(current),
                    "source": filename,
                    "chunk_index": chunk_index,
                })

                # Keep the previous paragraph as context overlap.
                current = [current[-1]]
                current_length = len(current[0])
                chunk_index += 1

            current.append(paragraph)
            current_length += len(paragraph)

        if current:
            chunks.append({
                "id": f"{filename}::chunk_{chunk_index}",
                "text": "\n\n".join(current),
                "source": filename,
                "chunk_index": chunk_index,
            })

    return chunks


def main():
    print("Loading cafÃ© documents...")
    documents = load_documents()
    print(f"Loaded {len(documents)} source documents.")

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=MODEL
    )

    client = chromadb.Client()

    # BASELINE: one complete file per database document.
    baseline = client.create_collection(
        name="cafe_baseline",
        embedding_function=embedding_function,
    )

    baseline.add(
        ids=[name for name, _ in documents],
        documents=[
            DOCUMENT_PREFIX + content for _, content in documents
        ],
        metadatas=[{"source": name} for name, _ in documents],
    )

    # IMPROVED: smaller chunks with source metadata.
    chunks = create_chunks(documents)

    improved = client.create_collection(
        name="cafe_chunked",
        embedding_function=embedding_function,
    )

    improved.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[
            DOCUMENT_PREFIX + chunk["text"] for chunk in chunks
        ],
        metadatas=[
            {
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
            }
            for chunk in chunks
        ],
    )

    print("\n========== DATABASE COMPARISON ==========")
    print(f"Baseline documents: {baseline.count()}")
    print(f"Improved chunks:    {improved.count()}")

    for number, question in enumerate(QUESTIONS, start=1):
        print(f"\n{'=' * 65}")
        print(f"QUESTION {number}: {question}")

        baseline_result = baseline.query(
            query_texts=[QUERY_PREFIX + question],
            n_results=3,
        )

        improved_result = improved.query(
            query_texts=[QUERY_PREFIX + question],
            n_results=3,
        )

        print("\nBASELINE â€” Whole-document retrieval:")
        for source, distance in zip(
            baseline_result["ids"][0],
            baseline_result["distances"][0],
        ):
            print(f"  {source} | distance={distance:.4f}")

        print("\nIMPROVED â€” Chunk retrieval:")
        for doc, metadata, distance in zip(
            improved_result["documents"][0],
            improved_result["metadatas"][0],
            improved_result["distances"][0],
        ):
            print(
                f"  Source: {metadata['source']} "
                f"| Chunk: {metadata['chunk_index']} "
                f"| distance={distance:.4f}"
            )
            print(f"  Text: {doc[:250].replace(chr(10), ' ')}...")

    print("\n========== EXPERIMENT COMPLETE ==========")


if __name__ == "__main__":
    main()

