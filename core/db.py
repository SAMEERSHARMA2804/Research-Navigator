"""
Single-file SQLite storage. No server, no Docker, no admin rights needed — just a
.db file sitting next to the app. Embeddings are stored as JSON arrays and loaded
into memory for cosine similarity search (core/vector_store.py). This is the right
tradeoff at demo/portfolio scale (hundreds to a few thousand chunks); a pgvector
version is what you'd reach for beyond that, and this schema maps directly onto it.
"""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass

from core.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_id TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    authors TEXT,
    abstract TEXT,
    published TEXT,
    url TEXT,
    source TEXT DEFAULT 'arxiv',
    citation_count INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding TEXT NOT NULL  -- JSON-encoded list[float]
);

CREATE TABLE IF NOT EXISTS citations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    citing_external_id TEXT NOT NULL,
    cited_external_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trail_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    query TEXT NOT NULL,
    paper_external_id TEXT NOT NULL,
    paper_title TEXT NOT NULL,
    relevance_score REAL NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)


@dataclass
class PaperRow:
    id: int
    external_id: str
    title: str
    authors: str
    abstract: str
    published: str | None
    url: str | None
    citation_count: int


def get_paper_by_external_id(conn: sqlite3.Connection, external_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM papers WHERE external_id = ?", (external_id,)).fetchone()


def insert_paper(conn: sqlite3.Connection, external_id, title, authors, abstract, published, url, source="arxiv") -> int:
    cur = conn.execute(
        "INSERT INTO papers (external_id, title, authors, abstract, published, url, source) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (external_id, title, authors, abstract, published, url, source),
    )
    return cur.lastrowid


def update_citation_count(conn: sqlite3.Connection, external_id: str, count: int) -> None:
    conn.execute("UPDATE papers SET citation_count = ? WHERE external_id = ?", (count, external_id))


def insert_chunk(conn: sqlite3.Connection, paper_id: int, chunk_index: int, text: str, embedding: list[float]) -> None:
    conn.execute(
        "INSERT INTO chunks (paper_id, chunk_index, text, embedding) VALUES (?, ?, ?, ?)",
        (paper_id, chunk_index, text, json.dumps(embedding)),
    )


def insert_citation(conn: sqlite3.Connection, citing_external_id: str, cited_external_id: str) -> None:
    conn.execute(
        "INSERT INTO citations (citing_external_id, cited_external_id) VALUES (?, ?)",
        (citing_external_id, cited_external_id),
    )


def all_chunks_with_papers(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT c.text AS chunk_text, c.embedding AS embedding,
               p.external_id, p.title, p.authors, p.url, p.citation_count
        FROM chunks c JOIN papers p ON c.paper_id = p.id
        """
    ).fetchall()


def citation_edges_among(conn: sqlite3.Connection, external_ids: set[str]) -> list[tuple[str, str]]:
    if not external_ids:
        return []
    placeholders = ",".join("?" * len(external_ids))
    ids = list(external_ids)
    rows = conn.execute(
        f"SELECT citing_external_id, cited_external_id FROM citations "
        f"WHERE citing_external_id IN ({placeholders}) AND cited_external_id IN ({placeholders})",
        ids + ids,
    ).fetchall()
    return [(r["citing_external_id"], r["cited_external_id"]) for r in rows]


def insert_trail_entry(conn: sqlite3.Connection, session_id: str, query: str, paper_external_id: str, paper_title: str, relevance_score: float) -> None:
    conn.execute(
        "INSERT INTO trail_entries (session_id, query, paper_external_id, paper_title, relevance_score) "
        "VALUES (?, ?, ?, ?, ?)",
        (session_id, query, paper_external_id, paper_title, relevance_score),
    )


def get_trail_entries(conn: sqlite3.Connection, session_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM trail_entries WHERE session_id = ? ORDER BY created_at", (session_id,)
    ).fetchall()


def paper_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) AS c FROM papers").fetchone()["c"]
