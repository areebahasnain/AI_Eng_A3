"""
Chunking: the retrieval improvement for Part A.

Baseline = one whole file is one record. A whole file mixes many topics, so its
single vector is a blur of all of them.

Improvement = one record per section. Every cafe file is written as short
sections that start with an ALL-CAPS heading ("ANIMALS", "NUTS", ...). Each
chunk keeps its file title and heading in the text, so it still makes sense on
its own, and carries source / section / chunk_index metadata. Sections that are
longer than max_chars are split on blank lines.
"""

import re

HEADING = re.compile(r"^[A-Z][A-Z0-9 ,&'/?-]{2,40}$")


def _paragraphs(block: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", block) if p.strip()]


def chunk_document(filename: str, text: str, max_chars: int = 700) -> list[dict]:
    """Split one file into chunks: [{id, text, source, section, chunk_index}]."""
    text = text.replace("\r\n", "\n").strip()
    paragraphs = _paragraphs(text)
    if not paragraphs:
        return []

    # The first paragraph is the title of the file, unless it is itself a heading.
    title = paragraphs[0] if not HEADING.match(paragraphs[0]) else ""
    if title:
        paragraphs = paragraphs[1:]

    # Group paragraphs into sections: a heading starts a new section.
    sections: list[tuple[str, list[str]]] = []
    for para in paragraphs:
        if HEADING.match(para):
            sections.append((para, []))
        else:
            if not sections:
                sections.append(("INTRO", []))
            sections[-1][1].append(para)

    chunks = []
    for heading, body in sections:
        if not body:
            continue
        # Split an over-long section on paragraph boundaries.
        parts, current = [], []
        for para in body:
            if current and len("\n\n".join(current + [para])) > max_chars:
                parts.append(current)
                current = []
            current.append(para)
        if current:
            parts.append(current)

        for part in parts:
            header = f"{title} / {heading}" if title else heading
            chunks.append({
                "text": f"{header}\n\n" + "\n\n".join(part),
                "source": filename,
                "section": heading,
            })

    for i, chunk in enumerate(chunks):
        chunk["chunk_index"] = i
        chunk["id"] = f"{filename}::{i}"
    return chunks
