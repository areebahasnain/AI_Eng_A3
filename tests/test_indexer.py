import tempfile
from pathlib import Path

import chromadb

from server.embeddings import embed_query
from server.indexer import index_documents, load_text_files


def test_load_text_files_reads_only_txt():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        (Path(tmp) / "a.txt").write_text("one", encoding="utf-8")
        (Path(tmp) / "b.md").write_text("ignored", encoding="utf-8")
        assert [f["filename"] for f in load_text_files(Path(tmp))] == ["a.txt"]


def test_index_stores_chunks_with_metadata():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        docs, db = Path(tmp) / "docs", Path(tmp) / "db"
        docs.mkdir()
        (docs / "drinks.txt").write_text(
            "Menu\n\nESPRESSO BAR\n\nEspresso and latte.\n\nTEA\n\nChamomile tea is caffeine free.\n", encoding="utf-8")
        assert index_documents(docs, db, "test_col") == 2

        col = chromadb.PersistentClient(path=str(db)).get_collection("test_col")
        hit = col.query(query_embeddings=[embed_query("chamomile caffeine free tea")], n_results=1)
        assert hit["metadatas"][0][0] == {"source": "drinks.txt", "section": "TEA", "chunk_index": 1}
        assert hit["ids"][0][0] == "drinks.txt::1"
        assert not hit["documents"][0][0].startswith("passage:")  # the E5 marker is not stored


def test_empty_folder_indexes_nothing():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        assert index_documents(Path(tmp), Path(tmp) / "db", "test_col") == 0
