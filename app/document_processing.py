from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
from pypdf import PdfReader


@dataclass
class DocumentChunk:
    doc_id: str
    section: str
    text: str


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    abstract: str
    sections: dict[str, str]
    tables: list[str]
    references: list[str]


SECTION_PATTERN = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][A-Za-z\-\s]{2,80})$")
REFERENCE_PATTERN = re.compile(r"^\[\d+\]\s+.+")
METRIC_PATTERN = re.compile(r"\b(?:accuracy|f1|f1-score|precision|recall)\b", re.IGNORECASE)


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_pdf(path: str) -> ParsedDocument:
    pdf_path = Path(path)
    reader = PdfReader(path)
    title = (reader.metadata.title if reader.metadata else None) or pdf_path.stem

    full_text: list[str] = []
    tables: list[str] = []

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text:
                full_text.append(page_text)
            for table in page.extract_tables() or []:
                flattened = " | ".join(" ".join((cell or "").strip() for cell in row) for row in table)
                if flattened.strip():
                    tables.append(_clean_text(flattened))

    merged = "\n".join(full_text)
    lines = [ln.strip() for ln in merged.splitlines() if ln.strip()]

    abstract_lines: list[str] = []
    sections: dict[str, list[str]] = {}
    references: list[str] = []

    current_section = "Introduction"
    sections[current_section] = []

    in_abstract = False
    in_references = False

    for line in lines:
        upper_line = line.upper()

        if upper_line in {"ABSTRACT", "ABSTRACT:"}:
            in_abstract = True
            continue

        if upper_line.startswith("REFERENCES"):
            in_references = True
            in_abstract = False
            current_section = "References"
            sections.setdefault(current_section, [])
            continue

        section_match = SECTION_PATTERN.match(line)
        if section_match and not in_references:
            in_abstract = False
            current_section = section_match.group(2).title()
            sections.setdefault(current_section, [])
            continue

        if in_references or REFERENCE_PATTERN.match(line):
            references.append(line)
            continue

        if in_abstract:
            abstract_lines.append(line)
        else:
            sections.setdefault(current_section, []).append(line)

    compact_sections = {name: _clean_text(" ".join(content)) for name, content in sections.items() if content}

    return ParsedDocument(
        doc_id=pdf_path.name,
        title=_clean_text(title),
        abstract=_clean_text(" ".join(abstract_lines)),
        sections=compact_sections,
        tables=tables,
        references=references,
    )


def chunk_document(doc: ParsedDocument, max_chunk_size: int) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []

    def add_chunk(section: str, text: str) -> None:
        text = _clean_text(text)
        if not text:
            return
        for start in range(0, len(text), max_chunk_size):
            part = text[start : start + max_chunk_size]
            chunks.append(DocumentChunk(doc_id=doc.doc_id, section=section, text=part))

    add_chunk("Title", doc.title)
    if doc.abstract:
        add_chunk("Abstract", doc.abstract)

    for section_name, section_text in doc.sections.items():
        add_chunk(section_name, section_text)

    for idx, table in enumerate(doc.tables, start=1):
        add_chunk(f"Table {idx}", table)

    if doc.references:
        add_chunk("References", " ".join(doc.references))

    return chunks


def extract_metric_sentences(text: str) -> list[str]:
    raw_sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s for s in raw_sentences if METRIC_PATTERN.search(s)]
