"""Unstructured content: PDF/DOCX ingestion, section-aware chunking, SQLite FTS5 (BM25) search."""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml
from docx import Document
from pypdf import PdfReader

from .models import DocEvidence
from .text_utils import stem_set, terms

SCHEMA = """
DROP TABLE IF EXISTS chunks_fts;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS documents;
DROP TABLE IF EXISTS term_df;
CREATE TABLE term_df (stem TEXT PRIMARY KEY, df INTEGER NOT NULL);
CREATE TABLE documents (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    version TEXT NOT NULL,
    effective_date TEXT NOT NULL,
    owner TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    chunk_key TEXT NOT NULL UNIQUE,  -- stable across rebuilds: links graph entries back to the clause
    document_id INTEGER NOT NULL REFERENCES documents(id),
    locator TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, heading, chunk_id UNINDEXED, tokenize='porter unicode61');
"""

SUPPORTED_SUFFIXES = {".pdf", ".docx"}
MAX_CHUNK_WORDS = 180
CHUNK_OVERLAP_WORDS = 30

_PDF_HEADING = re.compile(r"^Section\s+(\d+)\s*[-:]\s*(.+)$")
_DOCX_HEADING_NUMBER = re.compile(r"^(\d+)\.?\s+(.+)$")


@dataclass
class Section:
    locator: str  # e.g. "p.1, Section 3 Periodic review frequency" or "Section 3 Targets"
    heading: str
    text: str


def _extract_pdf(path: Path) -> list[Section]:
    sections: list[Section] = []
    heading = ""  # carried across pages so a section continuing on the next page keeps its label
    for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
        buffer: list[str] = []

        def flush() -> None:
            if buffer:
                locator = f"p.{page_no}, {heading}" if heading else f"p.{page_no}"
                sections.append(Section(locator, heading, " ".join(buffer)))
                buffer.clear()

        for raw in (page.extract_text() or "").splitlines():
            line = raw.strip()
            match = _PDF_HEADING.match(line)
            if match:
                flush()
                heading = f"Section {match.group(1)} {match.group(2).strip()}"
            elif line:
                buffer.append(line)
        flush()
    return sections


def _extract_docx(path: Path) -> list[Section]:
    doc = Document(str(path))
    sections: list[Section] = []
    heading = ""
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            sections.append(Section(heading or "front matter", heading, " ".join(buffer)))
            buffer.clear()

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower() if paragraph.style is not None else ""
        if style == "title":
            continue  # the title is stored as document metadata
        if style.startswith("heading"):
            flush()
            match = _DOCX_HEADING_NUMBER.match(text)
            heading = f"Section {match.group(1)} {match.group(2)}" if match else text
            continue
        buffer.append(text)
    flush()

    for number, table in enumerate(doc.tables, start=1):
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        if rows:
            # One row per line keeps each row a separate "sentence" for extraction and validation.
            sections.append(Section(f"Table {number}", f"Table {number}", "\n".join(rows)))
    return sections


def _chunk(section: Section) -> list[Section]:
    if "\n" in section.text:  # tables: keep whole
        return [section]
    words = section.text.split()
    if len(words) <= MAX_CHUNK_WORDS:
        return [section]
    parts, start, index = [], 0, 1
    while start < len(words):
        parts.append(Section(f"{section.locator} (part {index})", section.heading, " ".join(words[start : start + MAX_CHUNK_WORDS])))
        if start + MAX_CHUNK_WORDS >= len(words):
            break
        start += MAX_CHUNK_WORDS - CHUNK_OVERLAP_WORDS
        index += 1
    return parts


def chunk_key(source: str, locator: str, text: str) -> str:
    """Stable chunk identity: the same clause in the same place gets the same key on every run."""
    return "km-" + hashlib.sha256(f"{source}{locator}{text}".encode()).hexdigest()[:24]


def load_catalog(documents_dir: Path) -> dict:
    catalog_path = documents_dir / "catalog.yaml"
    return (yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}) if catalog_path.exists() else {}


def list_documents(documents_dir: Path) -> list[Path]:
    return sorted(p for p in documents_dir.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES)


def extract_chunks(path: Path) -> list[Section]:
    sections = _extract_pdf(path) if path.suffix.lower() == ".pdf" else _extract_docx(path)
    if not sections:
        raise ValueError(f"No extractable text in {path.name} (scanned PDFs need OCR first)")
    return [chunk for section in sections for chunk in _chunk(section)]


def build_index(db_path: Path, documents_dir: Path) -> dict[str, int]:
    """(Re)build the document index from every PDF/DOCX in documents_dir."""
    catalog = load_catalog(documents_dir)
    files = list_documents(documents_dir)
    if not files:
        raise FileNotFoundError(f"No PDF/DOCX files found in {documents_dir}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        n_chunks = 0
        skipped: dict[str, str] = {}
        document_frequency: Counter[str] = Counter()
        for path in files:
            meta = catalog.get(path.name, {}) or {}
            try:
                chunks = extract_chunks(path)
            except Exception as exc:  # one unreadable file (scanned, corrupt) must not stop the whole load
                skipped[path.name] = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
                continue
            cursor = conn.execute(
                "INSERT INTO documents(source, title, version, effective_date, owner, sha256, ingested_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    path.name,
                    str(meta.get("title", path.stem.replace("_", " "))),
                    str(meta.get("version", "")),
                    str(meta.get("effective_date", "")),
                    str(meta.get("owner", "")),
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    now,
                ),
            )
            document_id = cursor.lastrowid
            for chunk in chunks:
                chunk_cursor = conn.execute(
                    "INSERT OR IGNORE INTO chunks(chunk_key, document_id, locator, text) VALUES (?, ?, ?, ?)",
                    (chunk_key(path.name, chunk.locator, chunk.text), document_id, chunk.locator, chunk.text),
                )
                if not chunk_cursor.rowcount:
                    continue  # exact duplicate of a chunk already indexed
                conn.execute(
                    "INSERT INTO chunks_fts(text, heading, chunk_id) VALUES (?, ?, ?)",
                    (chunk.text, chunk.heading, chunk_cursor.lastrowid),
                )
                document_frequency.update(stem_set(f"{chunk.heading} {chunk.text}"))
                n_chunks += 1
        if len(skipped) == len(files):
            raise ValueError("No document could be read: " + "; ".join(skipped.values()))
        conn.executemany("INSERT INTO term_df(stem, df) VALUES (?, ?)", document_frequency.items())
        conn.commit()
    finally:
        conn.close()
    return {"documents": len(files) - len(skipped), "chunks": n_chunks, "skipped": skipped}


_EVIDENCE_COLUMNS = "c.chunk_key, c.text, c.locator, d.source, d.title, d.version, d.effective_date"


class DocumentIndex:
    def __init__(self, db_path: Path):
        if not db_path.exists():
            raise FileNotFoundError(f"Document index not found at {db_path}; run `km ingest` first")
        self.conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row
        self.n_chunks = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        self.df = dict(self.conn.execute("SELECT stem, df FROM term_df").fetchall())

    def idf(self, stem: str) -> float:
        """Rare terms weigh more; a term absent from the corpus gets the highest weight."""
        return math.log(1 + self.n_chunks / (self.df.get(stem, 0) + 0.5))

    def search(self, query: str, limit: int = 4) -> list[DocEvidence]:
        """BM25 search. Each hit carries IDF-weighted term coverage: the share of the question's
        term weight found in the chunk. Generic words ("bank", "policy") count little, so a
        question whose specific terms are absent from the corpus scores low and is abstained on."""
        query_terms = terms(query)
        if not query_terms:
            return []
        match = " OR ".join(f'"{t}"' for t in query_terms[:16])
        try:
            rows = self.conn.execute(
                f"""
                SELECT {_EVIDENCE_COLUMNS}, bm25(chunks_fts, 1.0, 0.5) AS score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.chunk_id
                JOIN documents d ON d.id = c.document_id
                WHERE chunks_fts MATCH ?
                ORDER BY score
                LIMIT ?
                """,
                (match, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [self._evidence(row, query, index, float(row["score"])) for index, row in enumerate(rows, start=1)]

    def hydrate(self, keys: list[str], query: str) -> list[DocEvidence]:
        """Original clauses for chunk keys returned by the knowledge graph, in the given order.
        The graph only points at evidence; what gets cited and validated is always this text."""
        if not keys:
            return []
        marks = ",".join("?" * len(keys))
        rows = self.conn.execute(
            f"SELECT {_EVIDENCE_COLUMNS} FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.chunk_key IN ({marks})",
            keys,
        ).fetchall()
        by_key = {row["chunk_key"]: row for row in rows}
        found = [by_key[k] for k in keys if k in by_key]
        return [self._evidence(row, query, index, 0.0, "graph") for index, row in enumerate(found, start=1)]

    def _evidence(self, row: sqlite3.Row, query: str, index: int, score: float, retrieved_by: str = "bm25") -> DocEvidence:
        query_stems = stem_set(query)
        weights = {s: self.idf(s) for s in query_stems}
        chunk_stems = stem_set(f"{row['title']} {row['locator']} {row['text']}")
        coverage = sum(weights[s] for s in query_stems & chunk_stems) / (sum(weights.values()) or 1.0)
        return DocEvidence(
            id=f"D{index}",
            source=row["source"],
            title=row["title"],
            version=row["version"],
            effective_date=row["effective_date"],
            locator=row["locator"],
            text=row["text"],
            score=round(score, 4),
            coverage=round(coverage, 3),
            chunk_key=row["chunk_key"],
            retrieved_by=retrieved_by,
        )

    def close(self) -> None:
        self.conn.close()
