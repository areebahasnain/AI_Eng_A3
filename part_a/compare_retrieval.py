"""
Part A: baseline vs improved retrieval.

Baseline : one whole file = one ChromaDB record.
Improved : one section chunk = one record, with source/section metadata.

For every question we know which file (and which section) holds the answer,
so the script can report the RANK of the right result instead of just
printing hits and leaving the judging to the eye.

    uv run python part_a/compare_retrieval.py
"""

import os

os.environ.setdefault("TQDM_DISABLE", "1")

import chromadb

from server.chunking import chunk_document
from server.config import CONFIG
from server.embeddings import embed_passages, embed_query

# (question, file holding the answer, section holding the answer)
QUESTIONS = [
    ("What time does the cafe close on Friday?", "hours_access.txt", "WHEN WE ARE OPEN"),
    ("Can I get oat milk in my coffee?", "allergens.txt", "WITHOUT MILK"),
    ("Which drinks are caffeine free?", "menu_drinks.txt", "TEA AND OTHER THINGS"),
    ("What food can I eat without dairy?", "allergens.txt", "WITHOUT MILK"),
    ("Are dogs allowed at the cafe?", "faq.txt", "ANIMALS"),
]
SEMANTIC = ("I want something warm to drink because it is freezing outside", "menu_drinks.txt", "TEA AND OTHER THINGS")
TOP_K = 3


def build(client, name, ids, texts, metas):
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    col.add(ids=ids, documents=texts, embeddings=embed_passages(texts), metadatas=metas)
    return col


def rank_of(metas, source, section=None):
    """1-based rank of the first result from `source` (and `section`), else None."""
    for i, m in enumerate(metas, start=1):
        if m["source"] == source and (section is None or m.get("section") == section):
            return i
    return None


def show_rank(rank):
    return f"rank {rank}" if rank else f"not in top {TOP_K}"


def main() -> None:
    files = [(p.name, p.read_text(encoding="utf-8")) for p in sorted(CONFIG["documents_path"].glob("*.txt"))]
    chunks = [c for name, text in files for c in chunk_document(name, text)]

    client = chromadb.Client()
    baseline = build(client, "baseline", [n for n, _ in files], [t for _, t in files],
                     [{"source": n} for n, _ in files])
    improved = build(client, "improved", [c["id"] for c in chunks], [c["text"] for c in chunks],
                     [{"source": c["source"], "section": c["section"], "chunk_index": c["chunk_index"]} for c in chunks])

    print("=" * 70)
    print(f"Baseline records: {baseline.count()} whole files")
    print(f"Improved records: {improved.count()} section chunks")
    print(f"Embedding backend: {os.environ.get('RAG_EMBEDDINGS', 'e5 (intfloat/multilingual-e5-small)')}")
    print("=" * 70)

    rows = []
    for question, source, section in QUESTIONS + [SEMANTIC]:
        qv = embed_query(question)
        b = baseline.query(query_embeddings=[qv], n_results=TOP_K)
        i = improved.query(query_embeddings=[qv], n_results=TOP_K)

        b_rank = rank_of(b["metadatas"][0], source)
        i_rank = rank_of(i["metadatas"][0], source, section)

        print(f"\nQUESTION: {question}")
        print(f"  expected answer in: {source} / {section}")
        print("  BASELINE (whole files):")
        for m, d in zip(b["metadatas"][0], b["distances"][0]):
            print(f"    {d:.3f}  {m['source']}")
        print("  IMPROVED (section chunks):")
        for m, d in zip(i["metadatas"][0], i["distances"][0]):
            print(f"    {d:.3f}  {m['source']} / {m['section']}")
        print(f"  -> baseline: {show_rank(b_rank)} | improved: {show_rank(i_rank)}")
        rows.append((question, b_rank, i_rank))

    print("\n" + "=" * 70)
    print(f"{'Question':58} {'Baseline':>9} {'Improved':>9}")
    for q, b, i in rows:
        print(f"{q[:56]:58} {str(b or '-'):>9} {str(i or '-'):>9}")
    for label, idx in (("top-1", 1), ("top-3", 3)):
        nb = sum(1 for _, b, _ in rows if b and b <= idx)
        ni = sum(1 for _, _, i in rows if i and i <= idx)
        print(f"Correct result within {label}: baseline {nb}/{len(rows)}, improved {ni}/{len(rows)}")
    print("(rank '-' = not retrieved in the top 3. Lower is better.)")

    # Semantic search vs keyword matching: the question shares no key words with the answer.
    question, source, section = SEMANTIC
    top = improved.query(query_embeddings=[embed_query(question)], n_results=1)
    text = top["documents"][0][0].lower()
    print(f"\nSEMANTIC vs KEYWORD example: {question!r}")
    print(f"  top chunk: {top['metadatas'][0][0]['source']} / {top['metadatas'][0][0]['section']}")
    for word in ("warm", "freezing", "outside"):
        print(f"  the word {word!r} appears in that chunk: {word in text}")


if __name__ == "__main__":
    main()
