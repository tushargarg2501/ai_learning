
import re
import hashlib
from pathlib import Path

import pymupdf


# Main headings: 1. Finance charges and interest rates
SECTION_PATTERN = re.compile(
    r"^\s*(\d{1,2})\.\s+(.+?)\s*$"
)

# Labels inside section 7:
# Overlimit fee: ...
# Payment dishonour: ...
SUBSECTION_PATTERN = re.compile(
    r"^\s*([A-Z][A-Za-z /()\-]{2,45}):\s*(.*)$"
)

# Keep these as separate children inside section 7.
SECTION_7_SUBSECTIONS = {
    "overlimit fee",
    "payment dishonour",
    "foreign currency markup",
    "utility payments",
    "education payments",
    "wallet loading",
    "transportation and fuel",
}


def make_id(value: str) -> str:
    """Create a repeatable ID for the same content."""
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def extract_pdf_pages(pdf_path: Path):
    """
    Extract text line-by-line while retaining page numbers.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = pymupdf.open(pdf_path)

    page_lines = []

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text("text")

        for line in text.splitlines():
            line = line.strip()

            if not line:
                continue

            # Ignore repeated PDF footer/header text.
            if line.startswith("SBI Credit Card Policy – RAG Learning Dataset"):
                continue

            if re.fullmatch(r"Page\s+\d+", line):
                continue

            page_lines.append({
                "text": line,
                "page": page_number
            })

    doc.close()

    return page_lines


def extract_sections(page_lines):
    """
    Identify numbered main sections.

    Example:
        1. Finance charges and interest rates
        2. Interest-free credit period
    """
    sections = []
    current_section = None

    for item in page_lines:
        line = item["text"]
        page = item["page"]

        match = SECTION_PATTERN.match(line)

        if match:
            section_number = match.group(1)
            section_title = match.group(2).strip()

            current_section = {
                "section_number": section_number,
                "section_title": section_title,
                "page_start": page,
                "page_end": page,
                "lines": []
            }

            sections.append(current_section)

        elif current_section is not None:
            current_section["lines"].append({
                "text": line,
                "page": page
            })
            current_section["page_end"] = page

    return sections


def build_paragraphs(lines):
    """
    Convert extracted lines into paragraphs.

    A blank line is already removed during extraction,
    so a practical paragraph boundary is detected from
    line endings and the source PDF's layout.

    For this learning PDF, join wrapped lines into one
    paragraph and separate paragraphs using sentence/
    content boundaries.
    """
    paragraphs = []
    current = []

    for item in lines:
        line = item["text"].strip()

        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue

        current.append(line)

    if current:
        paragraphs.append(" ".join(current))

    return paragraphs


def split_oversized_text(text, max_chars=1800):
    """
    Split oversized content by paragraph, then sentence.

    This is a fallback only. It does not split every
    section into arbitrary fixed-size character windows.
    """
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks = []
    current = ""

    for sentence in sentences:
        if not sentence.strip():
            continue

        candidate = (
            f"{current} {sentence}".strip()
            if current else sentence
        )

        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)

            # Handle an individual sentence longer than max_chars.
            if len(sentence) > max_chars:
                for start in range(0, len(sentence), max_chars):
                    chunks.append(sentence[start:start + max_chars])
                current = ""
            else:
                current = sentence

    if current:
        chunks.append(current)

    return chunks


def extract_section_7_subsections(lines):
    """
    Extract labelled subsections inside section 7.

    Example:
        Overlimit fee:
        Payment dishonour:
        Foreign currency markup:
    """
    subsections = []
    current_subsection = None

    for item in lines:
        line = item["text"]
        page = item["page"]

        match = SUBSECTION_PATTERN.match(line)

        if match:
            possible_title = match.group(1).strip()
            normalized_title = possible_title.lower()

            if normalized_title in SECTION_7_SUBSECTIONS:
                if current_subsection:
                    subsections.append(current_subsection)

                current_subsection = {
                    "subsection_title": possible_title,
                    "page_start": page,
                    "page_end": page,
                    "lines": []
                }

                first_text = match.group(2).strip()

                if first_text:
                    current_subsection["lines"].append(first_text)

                continue

        if current_subsection:
            current_subsection["lines"].append(line)
            current_subsection["page_end"] = page

    if current_subsection:
        subsections.append(current_subsection)

    return subsections


def create_parent_record(section, source_name):
    """
    Create one complete parent record per main section.
    """
    section_text = "\n".join(
        item["text"] for item in section["lines"]
    ).strip()

    parent_id = make_id(
        f"{source_name}:{section['section_number']}"
    )

    return {
        "id": parent_id,
        "text": (
            f"Section {section['section_number']}: "
            f"{section['section_title']}\n"
            f"{section_text}"
        ),
        "metadata": {
            "source_file": source_name,
            "bank": "SBI",
            "product": "credit_card",
            "section_number": section["section_number"],
            "section": section["section_title"],
            "page_start": section["page_start"],
            "page_end": section["page_end"],
            "chunk_type": "parent"
        }
    }


def create_child_records(section, parent_id, source_name,
                         max_chars=1800):
    """
    Create searchable child records.

    Section 7 gets separate children for each labelled
    subsection. Other sections are kept as one child
    unless their content is too large.
    """
    section_number = section["section_number"]
    section_title = section["section_title"]

    child_groups = []

    if section_number == "7":
        subsections = extract_section_7_subsections(
            section["lines"]
        )

        if subsections:
            for subsection in subsections:
                text = "\n".join(
                    subsection["lines"]
                ).strip()

                child_groups.append({
                    "subsection": subsection["subsection_title"],
                    "text": text,
                    "page_start": subsection["page_start"],
                    "page_end": subsection["page_end"]
                })

    # For sections without recognized subsections,
    # use the entire section as one logical group.
    if not child_groups:
        text = "\n".join(
            item["text"] for item in section["lines"]
        ).strip()

        child_groups.append({
            "subsection": None,
            "text": text,
            "page_start": section["page_start"],
            "page_end": section["page_end"]
        })

    children = []

    for group_index, group in enumerate(child_groups, start=1):

        if not group["text"]:
            continue

        pieces = split_oversized_text(
            group["text"],
            max_chars=max_chars
        )

        for piece_index, piece in enumerate(pieces, start=1):

            subsection_title = group["subsection"]

            child_identity = (
                f"{source_name}:"
                f"{section_number}:"
                f"{group_index}:"
                f"{piece_index}:"
                f"{piece}"
            )

            child_id = make_id(child_identity)

            heading = (
                f"Section {section_number}: {section_title}"
            )

            if subsection_title:
                heading += f"\nSubsection: {subsection_title}"

            children.append({
                "id": child_id,
                "parent_id": parent_id,
                "text": f"{heading}\n{piece}",
                "metadata": {
                    "source_file": source_name,
                    "bank": "SBI",
                    "product": "credit_card",
                    "section_number": section_number,
                    "section": section_title,
                    "subsection": subsection_title or "",
                    "page_start": group["page_start"],
                    "page_end": group["page_end"],
                    "parent_id": parent_id,
                    "chunk_type": "child"
                }
            })

    return children


def create_structure_aware_chunks(pdf_path: Path):
    """
    Main entry point.

    Returns parent records and child records separately.
    """
    page_lines = extract_pdf_pages(pdf_path)

    sections = extract_sections(page_lines)

    if not sections:
        raise ValueError(
            "No numbered sections found. "
            "Inspect the PDF heading format."
        )

    parents = []
    children = []

    for section in sections:

        parent = create_parent_record(
            section,
            pdf_path.name
        )

        parents.append(parent)

        section_children = create_child_records(
            section,
            parent["id"],
            pdf_path.name
        )

        children.extend(section_children)

    return parents, children
