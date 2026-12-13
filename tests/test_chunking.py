from pathlib import Path

from server.chunking import chunk_document
from server.config import CONFIG


def test_sections_become_chunks_with_metadata():
    text = "Cafe - Title\n\nOPENING\n\nWe open at eight.\n\nCLOSING\n\nWe close at six.\n"
    chunks = chunk_document("hours.txt", text)
    assert [c["section"] for c in chunks] == ["OPENING", "CLOSING"]
    assert chunks[0]["id"] == "hours.txt::0"
    assert chunks[1]["chunk_index"] == 1
    assert all(c["source"] == "hours.txt" for c in chunks)


def test_chunk_keeps_title_and_heading_so_it_stands_alone():
    chunks = chunk_document("a.txt", "Cafe - Title\n\nANIMALS\n\nDogs are welcome outside.\n")
    assert chunks[0]["text"].startswith("Cafe - Title / ANIMALS")
    assert "Dogs are welcome outside." in chunks[0]["text"]


def test_long_section_is_split_on_paragraphs():
    body = "\n\n".join(f"Paragraph number {i} " + "word " * 40 for i in range(6))
    chunks = chunk_document("long.txt", f"Title\n\nBIG SECTION\n\n{body}", max_chars=500)
    assert len(chunks) > 1
    assert all(c["section"] == "BIG SECTION" for c in chunks)


def test_windows_line_endings_are_handled():
    chunks = chunk_document("w.txt", "Title\r\n\r\nNUTS\r\n\r\nNo peanuts.\r\n")
    assert [c["section"] for c in chunks] == ["NUTS"]


def test_question_marks_in_headings_are_recognised():
    chunks = chunk_document("f.txt", "Title\n\nDO YOU TAKE RESERVATIONS?\n\nNot for two people.\n")
    assert chunks[0]["section"] == "DO YOU TAKE RESERVATIONS?"


def test_real_documents_are_chunked_by_section():
    total = 0
    for path in sorted(CONFIG["documents_path"].glob("*.txt")):
        chunks = chunk_document(path.name, path.read_text(encoding="utf-8"))
        assert chunks, path.name
        total += len(chunks)
    assert total == 35  # 7 files, 35 sections
    faq = chunk_document("faq.txt", Path(CONFIG["documents_path"], "faq.txt").read_text(encoding="utf-8"))
    animals = next(c for c in faq if c["section"] == "ANIMALS")
    assert "Dogs are welcome" in animals["text"]
    assert "cat" not in animals["text"].lower().split()  # the documents never mention cats
