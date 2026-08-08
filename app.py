"""
Research Navigator — Streamlit edition.

Run with:  streamlit run app.py

No Docker, no Postgres, no separate backend process. SQLite file storage +
in-memory cosine similarity search, re-ranked by a citation-graph PageRank score
(core/citation_graph.py) — that re-ranking is the project's differentiator, see
README.md for the full rationale.
"""

import json
import uuid
from pathlib import Path

import streamlit as st

from core.config import ANTHROPIC_API_KEY, BASE_DIR
from core.db import get_conn, init_db, paper_count
from core.ingestion import ingest_query, store_paper
from core.rag_engine import answer_chat, citation_weighted_search, export_trail
from core.db import insert_citation

st.set_page_config(page_title="Research Navigator", page_icon="🧭", layout="wide")
init_db()

if "session_id" not in st.session_state:
    st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []


def seed_demo_data():
    data_path = BASE_DIR / "data" / "sample_papers.json"
    payload = json.loads(Path(data_path).read_text())
    with get_conn() as conn:
        for p in payload["papers"]:
            store_paper(
                conn,
                external_id=p["external_id"],
                title=p["title"],
                abstract=p["abstract"],
                authors=p["authors"],
                published=p.get("published"),
                url=p.get("url"),
                source="offline-demo",
            )
        for citing, cited in payload["citations"]:
            insert_citation(conn, citing, cited)


# ---------------------------------------------------------------- Sidebar ----
with st.sidebar:
    st.title("🧭 Research Navigator")
    st.caption("Citation-weighted RAG over research papers")

    if not ANTHROPIC_API_KEY:
        st.warning("ANTHROPIC_API_KEY not set — add it to .env to enable chat and trail export.")

    with get_conn() as conn:
        n_papers = paper_count(conn)
    st.metric("Papers ingested", n_papers)

    st.divider()
    st.subheader("Load data")

    if st.button("📦 Load offline demo dataset", use_container_width=True):
        with st.spinner("Seeding demo papers..."):
            seed_demo_data()
        st.success("Loaded 6 demo papers with citation links.")
        st.rerun()

    with st.form("ingest_form"):
        query = st.text_input("arXiv search query", placeholder="retrieval augmented generation")
        max_results = st.slider("Max papers", 1, 30, 10)
        fetch_citations = st.checkbox("Fetch citation edges (Semantic Scholar)", value=True)
        submitted = st.form_submit_button("🔍 Ingest from arXiv", use_container_width=True)

    if submitted and query:
        progress_bar = st.progress(0.0)
        status = st.empty()

        def progress_cb(frac, msg):
            progress_bar.progress(frac)
            status.caption(msg)

        with get_conn() as conn:
            try:
                result = ingest_query(conn, query, max_results, fetch_citations, progress_cb)
                st.success(
                    f"Ingested {result['ingested_papers']} papers, "
                    f"{result['citation_edges']} citation edges."
                )
            except Exception as e:
                st.error(f"Ingestion failed: {e}")
        st.rerun()

    st.divider()
    alpha = st.slider(
        "Semantic ↔ Citation weight (alpha)",
        0.0, 1.0, 0.65, 0.05,
        help="1.0 = pure semantic similarity. 0.0 = pure citation centrality (most-cited wins).",
    )
    top_k = st.slider("Results to retrieve", 2, 12, 6)

    if st.button("🔄 New session", use_container_width=True):
        st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

    st.caption(f"Session: `{st.session_state.session_id}`")


# ------------------------------------------------------------------ Tabs ----
tab_chat, tab_search, tab_trail = st.tabs(["💬 Chat", "🔎 Raw Search", "📝 Research Trail"])

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for s in msg["sources"]:
                        st.markdown(f"- **{s['title']}** — [{s['external_id']}]({s['url'] or '#'})")

    if prompt := st.chat_input("Ask about your ingested papers..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving + generating..."):
                try:
                    with get_conn() as conn:
                        answer, results = answer_chat(conn, st.session_state.session_id, prompt, top_k, alpha)
                    st.markdown(answer)
                    sources = [{"title": r.title, "external_id": r.external_id, "url": r.url} for r in results]
                    if sources:
                        with st.expander("Sources"):
                            for s in sources:
                                st.markdown(f"- **{s['title']}** — [{s['external_id']}]({s['url'] or '#'})")
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                except Exception as e:
                    st.error(f"Error: {e}")

with tab_search:
    st.caption("Inspect raw citation-weighted ranking scores, no LLM generation involved.")
    search_query = st.text_input("Search query", key="raw_search_query")
    if search_query:
        with get_conn() as conn:
            ranked = citation_weighted_search(conn, search_query, top_k, alpha)
        if not ranked:
            st.info("No results — ingest papers first.")
        for r in ranked:
            with st.container(border=True):
                st.markdown(f"**{r.title}**  \n{r.authors}")
                c1, c2, c3 = st.columns(3)
                c1.metric("Semantic", f"{r.semantic_score:.3f}")
                c2.metric("Citation centrality", f"{r.centrality_score:.3f}")
                c3.metric("Final score", f"{r.final_score:.3f}")
                st.caption(r.chunk_text[:400] + ("..." if len(r.chunk_text) > 400 else ""))

with tab_trail:
    st.caption("Every paper surfaced in this session feeds an auto-generated literature-review outline.")
    if st.button("📄 Export literature review"):
        with st.spinner("Synthesizing trail..."):
            try:
                with get_conn() as conn:
                    markdown = export_trail(conn, st.session_state.session_id)
                st.markdown(markdown)
                st.download_button("Download as .md", markdown, file_name="research_trail.md")
            except Exception as e:
                st.error(f"Error: {e}")
