# 🧭 Research Navigator

A citation-aware Retrieval-Augmented Generation (RAG) system for exploring academic research — built to go beyond standard "embed and search" RAG by using the *structure* of research itself to improve retrieval.

## The Problem

Researchers and students spend hours jumping between papers, abstracts, and citations before finding what they actually need. Keyword search misses context, and general-purpose LLMs don't have access to current, sourced research.

## What Makes This Different

Most RAG-over-papers projects stop at: embed abstracts → nearest-neighbor search → stuff into a prompt. That rewards phrasing similarity, not importance — a foundational paper can lose to a shallower paper that just happens to echo the query's wording.

**Research Navigator adds two things on top of that baseline:**

- **Citation-Weighted Retrieval** — after semantic search returns candidates, the system pulls citation edges between those papers, builds a directed graph with `networkx`, and runs PageRank over it. Final ranking blends semantic similarity with citation centrality, with the weighting tunable live via a slider.
- **Research Trail** — every question asked logs which papers were surfaced. On demand, Claude synthesizes the full session into a themed literature-review outline, exportable as Markdown.

## Tech Stack

| Layer | Technology |
|---|---|
| Interface | Streamlit |
| Storage | SQLite |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Similarity search | NumPy (in-memory cosine similarity) |
| Citation ranking | networkx (PageRank) |
| Generation | Claude API (Anthropic) |
| Paper source | arXiv API + Semantic Scholar API |

## Architecture

```
User Query
    │
    ▼
Semantic Search (embeddings + cosine similarity)
    │
    ▼
Citation Graph Re-ranking (PageRank over cited-by relationships)
    │
    ▼
Grounded Answer Generation (Claude, cites sources inline)
    │
    ▼
Research Trail Logging (session-based, exportable)
```

## Getting Started

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Set up your API key**
```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY from console.anthropic.com
```

**3. Run the app**
```bash
streamlit run app.py
```

**4. Try it**
- Click **"Load offline demo dataset"** for an instant demo — 6 real papers with real citation links, no external calls needed
- Or use **"Ingest from arXiv"** to pull live papers by search query
- Ask questions in the **Chat** tab
- Inspect ranking scores directly in **Raw Search**
- Export a synthesized outline in **Research Trail**

## Project Structure

```
research-navigator/
├── app.py                  # Streamlit UI
├── requirements.txt
├── .env.example
├── core/
│   ├── config.py            # Environment-driven settings
│   ├── db.py                 # SQLite schema and queries
│   ├── embeddings.py         # Embedding model (cached)
│   ├── vector_store.py       # Cosine similarity search
│   ├── citation_graph.py     # PageRank re-ranking
│   ├── ingestion.py           # arXiv + Semantic Scholar fetch pipeline
│   ├── llm_client.py          # Claude API integration
│   └── rag_engine.py          # Orchestration layer
└── data/sample_papers.json    # Offline demo dataset
```

## Design Decisions & Trade-offs

- **SQLite + in-memory search over a dedicated vector database** — deliberate simplicity for portfolio/demo scale (hundreds to a few thousand chunks). The schema and ranking logic map directly onto a `pgvector`-backed version if scaling were needed.
- **Size-based chunking, not layout-aware** — no PDF table/figure extraction yet; a natural next step.
- **Citation re-ranking degrades gracefully** — when there's no citation overlap in a candidate set (e.g., a narrow or freshly-ingested query), the system falls back to pure semantic ranking rather than failing.

## What I Learned

Before this project, I viewed RAG as simply combining retrieval with an LLM. Building it end-to-end — chunking strategy, storage design, graceful degradation, and making the output something a researcher can actually keep — showed how much of "AI engineering" is really system design.

---

*Built as a personal project exploring production-minded RAG system design.*

## Quality checks

[![Python CI](https://github.com/SAMEERSHARMA2804/Research-Navigator/actions/workflows/ci.yml/badge.svg)](https://github.com/SAMEERSHARMA2804/Research-Navigator/actions/workflows/ci.yml)

Run the lightweight unit tests with `pip install pytest` followed by `pytest -q`. The GitHub Actions workflow installs the project dependencies, compiles the Python sources, and runs the test suite.
