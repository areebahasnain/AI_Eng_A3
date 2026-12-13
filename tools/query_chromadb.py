"""
Interactive search: type a question, see the top chunks. Handy for Part A.

    uv run python tools/query_chromadb.py
"""

import chromadb

from server.config import CONFIG
from server.embeddings import embed_query


def main() -> None:
    collection = chromadb.PersistentClient(path=str(CONFIG["chroma_path"])).get_collection(CONFIG["collection"])
    print(f"{collection.count()} chunks loaded. Type a question, or 'quit'.")
    while True:
        try:
            question = input("\nquery> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() == "quit":
            break
        hits = collection.query(query_embeddings=[embed_query(question)], n_results=3)
        for meta, dist, doc in zip(hits["metadatas"][0], hits["distances"][0], hits["documents"][0]):
            print(f"  {dist:.3f}  {meta['source']} / {meta['section']}")
            print(f"         {doc.splitlines()[2][:90]}")


if __name__ == "__main__":
    main()
