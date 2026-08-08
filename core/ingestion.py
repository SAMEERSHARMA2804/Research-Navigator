"""
Ingestion: fetch papers (arXiv), chunk, embed, store, and pull citation edges
(Semantic Scholar) among the ingested set so citation_graph.py has edges to rank
with. Synchronous on purpose — Streamlit's script-rerun model doesn't benefit from
async here, and it keeps the code much easier to read/demo.
"""

import sqlite3
import xml.etree.ElementTree as ET

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from core.config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS, SEMANTIC_SCHOLAR_API_KEY
from core.db import get_paper_by_external_id, insert_chunk, insert_citation, insert_paper, update_citation_count
from core.embeddings import embed

ARXIV_API = "http://export.arxiv.org/api/query"
SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}


def chunk_text(text: str, size: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def fetch_arxiv(query: str, max_results: int) -> list[dict]:
    params = {"search_query": f"all:{query}", "start": 0, "max_results": max_results}
    resp = httpx.get(ARXIV_API, params=params, timeout=30)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    papers = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        arxiv_id = entry.find("atom:id", ARXIV_NS).text.strip().split("/abs/")[-1]
        title = entry.find("atom:title", ARXIV_NS).text.strip().replace("\n", " ")
        summary = entry.find("atom:summary", ARXIV_NS).text.strip()
        authors = ", ".join(a.find("atom:name", ARXIV_NS).text for a in entry.findall("atom:author", ARXIV_NS))
        published = entry.find("atom:published", ARXIV_NS).text
        url = entry.find("atom:id", ARXIV_NS).text.strip()
        papers.append(
            {"external_id": arxiv_id, "title": title, "abstract": summary, "authors": authors, "published": published, "url": url}
        )
    return papers


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def fetch_citation_edges(arxiv_id: str) -> tuple[list[str], int]:
    headers = {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}
    url = f"{SEMANTIC_SCHOLAR_API}/arXiv:{arxiv_id}"
    params = {"fields": "citationCount,references.externalIds"}

    resp = httpx.get(url, params=params, headers=headers, timeout=30)
    if resp.status_code == 404:
        return [], 0
    resp.raise_for_status()
    data = resp.json()

    cited_ids = []
    for ref in data.get("references") or []:
        ext_ids = ref.get("externalIds") or {}
        if "ArXiv" in ext_ids:
            cited_ids.append(ext_ids["ArXiv"])
    return cited_ids, data.get("citationCount", 0)


def store_paper(conn: sqlite3.Connection, external_id, title, abstract, authors, published, url, source="arxiv") -> int:
    existing = get_paper_by_external_id(conn, external_id)
    if existing:
        return existing["id"]

    paper_id = insert_paper(conn, external_id, title, authors, abstract, published, url, source)

    pieces = chunk_text(abstract)
    vectors = embed(pieces)
    for idx, (piece, vector) in enumerate(zip(pieces, vectors)):
        insert_chunk(conn, paper_id, idx, piece, vector)

    return paper_id


def ingest_query(conn: sqlite3.Connection, query: str, max_results: int, fetch_citations: bool, progress_cb=None) -> dict:
    raw_papers = fetch_arxiv(query, max_results)

    stored_external_ids = []
    for i, p in enumerate(raw_papers):
        store_paper(conn, p["external_id"], p["title"], p["abstract"], p["authors"], p["published"], p["url"])
        stored_external_ids.append(p["external_id"])
        if progress_cb:
            progress_cb((i + 1) / max(len(raw_papers), 1), f"Stored: {p['title'][:60]}")

    edge_count = 0
    if fetch_citations:
        for external_id in stored_external_ids:
            try:
                cited_ids, citation_count = fetch_citation_edges(external_id)
            except httpx.HTTPError:
                continue
            update_citation_count(conn, external_id, citation_count)
            for cited_id in cited_ids:
                insert_citation(conn, external_id, cited_id)
                edge_count += 1

    chunk_count = sum(len(chunk_text(p["abstract"])) for p in raw_papers)

    return {"ingested_papers": len(stored_external_ids), "ingested_chunks": chunk_count, "citation_edges": edge_count}
