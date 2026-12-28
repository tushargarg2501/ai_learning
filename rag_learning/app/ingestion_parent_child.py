"""
Parent-child ingestion for the SBI Credit Card Policy RAG project.

Run from the project root:
    python -u -m app.ingestion_parent_child

Design:
- Parent = one numbered PDF section.
- Child = a smaller paragraph-aware piece of a parent section.
- Only child chunks are embedded and upserted to Pinecone.
- Complete parent sections are saved locally in data/parent_chunks.jsonl.
- Child metadata contains parent_id so retrieval can be expanded to its parent.

This file uses the existing app.embeddings.create_embeddings() and
app.pinecone_db.index. It does not require changes to embeddings.py.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pymupdf

from app.config import PDF_PATH, DATA_DIR, PINECONE_NAMESPACE
from app.embeddings import create_embeddings
from app.pinecone_db import create_index


# Keep child chunks comfortably below BGE's usual 512-token input limit.
# Word count is only an approximation of token count, so we also split
# oversized paragraphs and print a warning for unusually long children.
CHILD_TARGET_WORDS = 300
CHILD_OVERLAP_WORDS = 40
EMBED_BATCH_SIZE = 32

PARENT_FILE = DATA_DIR / "parent_chunks.jsonl"
CHILD_FILE = DATA_DIR / "child_chunks.jsonl"

# Matches headings such as:
# 1. Overview and Definitions
# 2. Finance Charges and Interest Calculation
SECTION_HEADING_RE = re.compile(
    r"(?m)^\s*(\d{1,2})\.\s+([^\n]+?)\s*$"
)

PAGE_MARKER_RE = re.compile(r"<!--\s*PAGE:(\d+)\s*-->")


def stable_id(*parts: str) -> str:
    """Create a deterministic Pinecone-safe ID."""
    raw = "||".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract page text and retain page markers for page attribution."""
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}\n"
            "Check PDF_PATH in app/config.py and confirm the file exists."
        )

    page_texts: list[str] = []
    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            page_texts.append(f"\n<!-- PAGE:{page_number} -->\n{text}")

    return "\n".join(page_texts)


def find_page_numbers(text: str) -> list[int]:
    return [int(value) for value in PAGE_MARKER_RE.findall(text)]


def remove_page_markers(text: str) -> str:
    return PAGE_MARKER_RE.sub("", text).strip()


def split_into_parent_sections(document_text: str) -> list[dict[str, Any]]:
    """
    Split document text at numbered main-section headings.

    Any text before the first numbered heading is preserved as an
    Introduction parent instead of being silently discarded.
    """
    matches = list(SECTION_HEADING_RE.finditer(document_text))
    if not matches:
        raise ValueError(
            "No numbered section headings were detected. "
            "Check the PDF's heading format or update SECTION_HEADING_RE."
        )

    parents: list[dict[str, Any]] = []

    preamble = document_text[:matches[0].start()].strip()
    if remove_page_markers(preamble).strip():
        parents.append({
            "section_number": 0,
            "section_title": "Introduction",
            "raw_text": preamble,
        })

    for position, match in enumerate(matches):
        section_number = int(match.group(1))
        section_title = match.group(2).strip()
        start = match.start()
        end = matches[position + 1].start() if position + 1 < len(matches) else len(document_text)
        section_text = document_text[start:end].strip()

        parents.append({
            "section_number": section_number,
            "section_title": section_title,
            "raw_text": section_text,
        })

    return parents


def split_oversized_paragraph(paragraph: str, max_words: int) -> list[str]:
    """
    Split a single very long paragraph into smaller pieces.
    Prefer sentence boundaries; use word boundaries as a final fallback.
    """
    words = paragraph.split()
    if len(words) <= max_words:
        return [paragraph.strip()]

    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    pieces: list[str] = []
    current: list[str] = []
    current_count = 0

    for sentence in sentences:
        sentence_words = sentence.split()

        # A single sentence can itself be longer than the target.
        if len(sentence_words) > max_words:
            if current:
                pieces.append(" ".join(current))
                current, current_count = [], 0
            for offset in range(0, len(sentence_words), max_words):
                pieces.append(" ".join(sentence_words[offset:offset + max_words]))
            continue

        if current_count + len(sentence_words) > max_words and current:
            pieces.append(" ".join(current))
            current, current_count = [], 0

        current.append(sentence)
        current_count += len(sentence_words)

    if current:
        pieces.append(" ".join(current))

    return pieces


def split_parent_into_children(
    parent_text: str,
    target_words: int = CHILD_TARGET_WORDS,
    overlap_words: int = CHILD_OVERLAP_WORDS,
) -> list[str]:
    """
    Create paragraph-aware child chunks from a parent section.

    Paragraphs are grouped until target_words is reached. A small word
    overlap is carried between adjacent children to reduce boundary loss.
    """
    clean_text = remove_page_markers(parent_text)

    # PyMuPDF normally separates paragraphs with blank lines. Normalize
    # excessive whitespace while preserving blank-line paragraph boundaries.
    clean_text = clean_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_paragraphs = re.split(r"\n\s*\n+", clean_text)

    paragraphs: list[str] = []
    for paragraph in raw_paragraphs:
        paragraph = re.sub(r"[ \t]*\n[ \t]*", " ", paragraph).strip()
        if not paragraph:
            continue
        paragraphs.extend(split_oversized_paragraph(paragraph, target_words))

    if not paragraphs:
        return []

    children: list[str] = []
    current_paragraphs: list[str] = []
    current_words = 0

    for paragraph in paragraphs:
        paragraph_words = paragraph.split()
        paragraph_count = len(paragraph_words)

        if current_paragraphs and current_words + paragraph_count > target_words:
            completed = "\n\n".join(current_paragraphs).strip()
            children.append(completed)

            # Keep a short tail from the previous child as overlap.
            previous_words = completed.split()
            overlap = previous_words[-overlap_words:] if overlap_words > 0 else []
            current_paragraphs = [" ".join(overlap)] if overlap else []
            current_words = len(overlap)

        current_paragraphs.append(paragraph)
        current_words += paragraph_count

    if current_paragraphs:
        children.append("\n\n".join(current_paragraphs).strip())

    return [child for child in children if child]


def page_range_for_text(raw_text: str) -> tuple[int | None, int | None]:
    pages = find_page_numbers(raw_text)
    if not pages:
        return None, None
    return min(pages), max(pages)


def build_parent_and_child_records(
    parent_sections: list[dict[str, Any]],
    source_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parent_records: list[dict[str, Any]] = []
    child_records: list[dict[str, Any]] = []

    for parent in parent_sections:
        raw_parent_text = parent["raw_text"]
        parent_text = remove_page_markers(raw_parent_text)
        section_number = parent["section_number"]
        section_title = parent["section_title"]

        parent_id = stable_id(source_name, str(section_number), section_title, parent_text)
        page_start, page_end = page_range_for_text(raw_parent_text)

        parent_record = {
            "parent_id": parent_id,
            "source_file": source_name,
            "section_number": section_number,
            "section_title": section_title,
            "page_start": page_start,
            "page_end": page_end,
            "word_count": len(parent_text.split()),
            "text": parent_text,
        }
        parent_records.append(parent_record)

        child_texts = split_parent_into_children(parent_text)
        for child_number, child_text in enumerate(child_texts, start=1):
            child_id = stable_id(parent_id, str(child_number), child_text)
            child_records.append({
                "id": child_id,
                "parent_id": parent_id,
                "source_file": source_name,
                "section_number": section_number,
                "section_title": section_title,
                "child_chunk_number": child_number,
                "page_start": page_start,
                "page_end": page_end,
                "word_count": len(child_text.split()),
                "text": child_text,
            })

    return parent_records, child_records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def upsert_child_chunks(child_records: list[dict[str, Any]]) -> None:
    """Embed and upsert child chunks in batches; parents are not embedded."""
    if not child_records:
        raise ValueError("No child chunks were created; nothing to upload.")

    total = len(child_records)
    print(f"\nCreating embeddings for {total} child chunks...")

    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = child_records[start:start + EMBED_BATCH_SIZE]
        texts = [record["text"] for record in batch]

        vectors = create_embeddings(texts)
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"Embedding count mismatch: got {len(vectors)} vectors "
                f"for {len(batch)} child chunks."
            )

        pinecone_records = []
        for record, vector in zip(batch, vectors):
            metadata = {
                "parent_id": record["parent_id"],
                "source_file": record["source_file"],
                "section_number": record["section_number"],
                "section_title": record["section_title"],
                "child_chunk_number": record["child_chunk_number"],
                "page_start": record["page_start"] or 0,
                "page_end": record["page_end"] or 0,
                "word_count": record["word_count"],
                "chunk_text": record["text"],
            }
            pinecone_records.append({
                "id": record["id"],
                "values": vector,
                "metadata": metadata,
            })

        create_index().upsert(
            vectors=pinecone_records,
            namespace=PINECONE_NAMESPACE,
        )
        print(f"Uploaded child chunks {start + 1}–{start + len(batch)} of {total}")

    print(f"Successfully upserted {total} child chunks to namespace '{PINECONE_NAMESPACE}'.")


def ingest() -> None:
    print(f"Reading PDF: {PDF_PATH}")
    document_text = extract_pdf_text(Path(PDF_PATH))

    print("Identifying numbered parent sections...")
    sections = split_into_parent_sections(document_text)

    print("Creating parent and child records...")
    source_name = Path(PDF_PATH).name
    parents, children = build_parent_and_child_records(sections, source_name)

    write_jsonl(PARENT_FILE, parents)
    write_jsonl(CHILD_FILE, children)

    print("\nChunking summary")
    print("----------------")
    print(f"Parent sections: {len(parents)}")
    print(f"Child chunks:    {len(children)}")
    print(f"Parent file:     {PARENT_FILE}")
    print(f"Child file:      {CHILD_FILE}")

    print("\nChildren per parent:")
    for parent in parents:
        related = [
            child for child in children
            if child["parent_id"] == parent["parent_id"]
        ]
        print(
            f"Section {parent['section_number']} - {parent['section_title']}: "
            f"{parent['word_count']} parent words -> {len(related)} child chunks"
        )

    largest_child = max(child["word_count"] for child in children)
    print(f"\nLargest child chunk: {largest_child} words")
    if largest_child > 450:
        print(
            "WARNING: At least one child is relatively large. Word count is only "
            "an estimate of tokens; inspect model truncation if needed."
        )

    upsert_child_chunks(children)


if __name__ == "__main__":
    ingest()
