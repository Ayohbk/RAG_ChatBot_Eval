"""Load markdown documents and split them into overlapping word windows.

Chunks never cross a heading, and each one remembers its document, section and
status ("current" or "archived"). Chunk ids look like ``billing-and-refunds.md#1``.
They depend on the chunking settings, so evaluation datasets should point at
document names, not chunk ids.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^#{1,3}\s+(.*\S)\s*$")
_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Document:
    path: str  # relative posix path, e.g. "archive/api-v1.md"
    title: str
    status: str
    meta: dict
    body: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    title: str
    section: str
    text: str
    status: str

    @property
    def index_text(self) -> str:
        """Text the retriever indexes: headings help match short queries."""
        return f"{self.title} {self.section} {self.text}"


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Parse a simple ``key: value`` block between two ``---`` lines."""
    if not raw.startswith("---"):
        return {}, raw
    lines = raw.splitlines()
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return {}, raw
    meta = {}
    for line in lines[1:end]:
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, "\n".join(lines[end + 1:]).lstrip("\n")


def load_documents(corpus_dir: str | Path) -> list[Document]:
    root = Path(corpus_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {root}")
    documents = []
    for path in sorted(root.rglob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        title = path.stem
        for line in body.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        documents.append(
            Document(
                path=path.relative_to(root).as_posix(),
                title=title,
                status=meta.get("status", "current"),
                meta=meta,
                body=body,
            )
        )
    if not documents:
        raise FileNotFoundError(f"No .md files found in {root}")
    return documents


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split a markdown body into (heading, text) pairs. Headings are not repeated in text."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in body.splitlines():
        match = _HEADING.match(line)
        if match:
            sections.append((match.group(1), []))
        else:
            sections[-1][1].append(line)
    return [(heading, "\n".join(lines).strip()) for heading, lines in sections if "".join(lines).strip()]


def window_text(text: str, chunk_words: int, overlap: int) -> list[str]:
    """Slide a word window over text, keeping the original line breaks inside each slice."""
    spans = [m.span() for m in _WORD.finditer(text)]
    if not spans:
        return []
    step = chunk_words - overlap
    pieces = []
    start = 0
    while start < len(spans):
        end = min(start + chunk_words, len(spans))
        pieces.append(text[spans[start][0]:spans[end - 1][1]])
        if end == len(spans):
            break
        start += step
    return pieces


def build_chunks(
    corpus_dir: str | Path,
    chunk_words: int = 120,
    chunk_overlap: int = 20,
    include_archived: bool = True,
) -> list[Chunk]:
    if not 0 <= chunk_overlap < chunk_words:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_words")
    chunks: list[Chunk] = []
    for doc in load_documents(corpus_dir):
        if doc.status == "archived" and not include_archived:
            continue
        number = 0
        for heading, text in split_sections(doc.body):
            for piece in window_text(text, chunk_words, chunk_overlap):
                chunks.append(
                    Chunk(
                        id=f"{doc.path}#{number}",
                        doc=doc.path,
                        title=doc.title,
                        section=heading or doc.title,
                        text=piece,
                        status=doc.status,
                    )
                )
                number += 1
    return chunks
