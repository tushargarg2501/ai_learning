
import json
import hashlib
import re

import pymupdf

from app.config import PDF_PATH, DATA_DIR, PINECONE_NAMESPACE
from app.embeddings import create_embeddings
from app.pinecone_db import create_index


def extract_markdown(pdf_path):
    doc = pymupdf.open(pdf_path)

    markdown = []

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text("text")
        markdown.append(
            f"\n<!-- PAGE:{page_number} -->\n{text}"
        )

    doc.close()

    return "\n".join(markdown)


def split_sections(markdown):
    # Match numbered headings such as:
    # 1. Finance charges and interest rates
    # 2. Interest-free credit period

    pattern = r"(?m)^\s*(\d{1,2})\.\s+(.+?)\s*$"

    matches = list(re.finditer(pattern, markdown))

    sections = []

    for i, match in enumerate(matches):

        start = match.start()
        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(markdown)
        )

        section_text = markdown[start:end].strip()

        sections.append({
            "section_number": match.group(1),
            "section": match.group(2).strip(),
            "text": section_text
        })

    return sections


def create_chunks(sections):

    chunks = []

    for section in sections:

        text = section["text"]

        # Keep each section as one chunk for this small PDF.
        chunk_id = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        pages = [
            int(p)
            for p in re.findall(r"<!-- PAGE:(\d+) -->", text)
        ]

        chunks.append({
            "id": chunk_id,
            "text": text,
            "metadata": {
                "source_file": PDF_PATH.name,
                "bank": "SBI",
                "product": "credit_card",
                "section_number": section["section_number"],
                "section": section["section"],
                "page_start": min(pages) if pages else 1,
                "page_end": max(pages) if pages else 1,
                "chunk_type": "section"
            }
        })

    return chunks


def save_chunks(chunks):

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    path = DATA_DIR / "chunks.jsonl"

    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk) + "\n")

    print(f"Saved {len(chunks)} chunks to {path}")


def upload_chunks(chunks):

    batch_size = 32

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        embeddings = create_embeddings(
            [chunk["text"] for chunk in batch]
        )

        vectors = []

        for chunk, embedding in zip(batch, embeddings):

            vectors.append({
                "id": chunk["id"],
                "values": embedding,
                "metadata": {
                    **chunk["metadata"],
                    "chunk_text": chunk["text"]
                }
            })
        create_index().upsert(
            vectors=vectors,
            namespace=PINECONE_NAMESPACE
        )

    print("Uploaded chunks to Pinecone!")


def ingest():

    print("Extracting PDF...")

    markdown = extract_markdown(PDF_PATH)

    sections = split_sections(markdown)

    chunks = create_chunks(sections)

    print("Sections:", len(sections))
    print("Chunks:", len(chunks))

    save_chunks(chunks)

    upload_chunks(chunks)


if __name__ == "__main__":
    ingest()