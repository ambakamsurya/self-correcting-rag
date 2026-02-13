"""
Self-Correcting RAG System
===========================
A demo-ready Retrieval-Augmented Generation system with visual Streamlit UI.
Uploads PDFs, chunks/embeds into ChromaDB, retrieves relevant chunks,
uses Claude to score relevance, and self-corrects by reformulating queries
when relevance is low.
"""

import json
import os
import tempfile
import time

import chromadb
import streamlit as st
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ──────────────────────────────────────────────
# 1. Configuration & Constants
# ──────────────────────────────────────────────

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
RELEVANCE_THRESHOLD = 7
MAX_ATTEMPTS = 3
SCORING_MODEL = "claude-sonnet-4-20250514"
ANSWER_MODEL = "claude-sonnet-4-20250514"

SCORE_COLORS = {
    "high": "#28a745",   # green  >= 7
    "medium": "#ffc107", # yellow 4-6
    "low": "#dc3545",    # red    < 4
}

CUSTOM_CSS = """
<style>
    .score-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        color: white;
        font-weight: 600;
        font-size: 0.85em;
    }
    .score-high   { background-color: #28a745; }
    .score-medium { background-color: #ffc107; color: #333; }
    .score-low    { background-color: #dc3545; }
    .pipeline-step {
        padding: 8px 16px;
        margin: 4px 0;
        border-radius: 8px;
        border-left: 4px solid;
    }
    .step-done    { border-left-color: #28a745; background: #f0fff4; }
    .step-active  { border-left-color: #0d6efd; background: #f0f4ff; }
    .step-pending { border-left-color: #6c757d; background: #f8f9fa; }
</style>
"""


def score_css_class(score: int) -> str:
    if score >= 7:
        return "score-high"
    elif score >= 4:
        return "score-medium"
    return "score-low"


# ──────────────────────────────────────────────
# 2. Session State Initialization
# ──────────────────────────────────────────────

def init_session_state():
    defaults = {
        "chroma_client": None,
        "collection": None,
        "chunk_count": 0,
        "pdf_processed": False,
        "pdf_name": None,
        "results": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ──────────────────────────────────────────────
# 3. ChromaDB Setup
# ──────────────────────────────────────────────

def get_chroma_collection():
    """Return (or create) an ephemeral ChromaDB collection for this session."""
    if st.session_state.chroma_client is None:
        st.session_state.chroma_client = chromadb.Client()

    ef = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    collection = st.session_state.chroma_client.get_or_create_collection(
        name="rag_documents",
        embedding_function=ef,
    )
    st.session_state.collection = collection
    return collection


# ──────────────────────────────────────────────
# 4. PDF Processing Pipeline
# ──────────────────────────────────────────────

def process_pdf(uploaded_file) -> int:
    """Load a PDF, chunk it, and embed chunks into ChromaDB. Returns chunk count."""
    # Write uploaded file to a temp path so PyPDFLoader can read it
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        chunks = splitter.split_documents(pages)

        if not chunks:
            return 0

        collection = get_chroma_collection()

        # Clear previous documents
        existing = collection.get()
        if existing["ids"]:
            collection.delete(ids=existing["ids"])

        # Add chunks
        documents = [c.page_content for c in chunks]
        metadatas = [
            {"page": c.metadata.get("page", 0), "source": uploaded_file.name}
            for c in chunks
        ]
        ids = [f"chunk_{i}" for i in range(len(chunks))]

        collection.add(documents=documents, metadatas=metadatas, ids=ids)

        st.session_state.chunk_count = len(chunks)
        st.session_state.pdf_processed = True
        st.session_state.pdf_name = uploaded_file.name
        return len(chunks)
    finally:
        os.unlink(tmp_path)


# ──────────────────────────────────────────────
# 5. Retrieval
# ──────────────────────────────────────────────

def retrieve_chunks(query: str, n_results: int = TOP_K) -> list[dict]:
    """Query ChromaDB and return top-k chunks with distances."""
    collection = st.session_state.collection
    if collection is None:
        return []

    results = collection.query(query_texts=[query], n_results=n_results)

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "distance": results["distances"][0][i] if results["distances"] else None,
            "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
        })
    return chunks


# ──────────────────────────────────────────────
# 6. Relevance Scoring (Claude)
# ──────────────────────────────────────────────

def score_chunks(llm: ChatAnthropic, question: str, chunks: list[dict]) -> list[dict]:
    """Ask Claude to score each chunk's relevance to the question (0-10)."""
    scored = []
    for chunk in chunks:
        prompt = (
            "You are a relevance scoring assistant. Score how well the following "
            "text chunk answers or is relevant to the user's question.\n\n"
            f"**Question:** {question}\n\n"
            f"**Chunk:**\n{chunk['text']}\n\n"
            "Return ONLY valid JSON (no markdown fences): "
            '{"score": <int 0-10>, "reason": "<brief explanation>"}'
        )
        try:
            response = llm.invoke(prompt)
            content = response.content.strip()
            # Handle possible markdown code fences
            if content.startswith("```"):
                content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            parsed = json.loads(content)
            chunk["score"] = int(parsed.get("score", 0))
            chunk["reason"] = parsed.get("reason", "")
        except Exception:
            chunk["score"] = 0
            chunk["reason"] = "Scoring failed"
        scored.append(chunk)
    return scored


def average_score(chunks: list[dict]) -> float:
    scores = [c.get("score", 0) for c in chunks]
    return sum(scores) / len(scores) if scores else 0.0


# ──────────────────────────────────────────────
# 7. Query Reformulation (Claude)
# ──────────────────────────────────────────────

def reformulate_query(llm: ChatAnthropic, original_query: str,
                      chunks: list[dict], avg: float) -> str:
    """Ask Claude to reformulate the query for better retrieval."""
    chunk_summaries = "\n".join(
        f"- (score {c['score']}/10) {c['text'][:150]}..." for c in chunks
    )
    prompt = (
        "You are a search query optimizer. The user asked a question but the "
        "retrieved document chunks scored poorly for relevance.\n\n"
        f"**Original question:** {original_query}\n"
        f"**Average relevance score:** {avg:.1f}/10\n\n"
        f"**Retrieved chunks:**\n{chunk_summaries}\n\n"
        "Reformulate the question into a better search query that will find "
        "more relevant chunks in the same document collection. "
        "Return ONLY the reformulated query text, nothing else."
    )
    response = llm.invoke(prompt)
    return response.content.strip()


# ──────────────────────────────────────────────
# 8. Answer Generation (Claude)
# ──────────────────────────────────────────────

def generate_answer(llm: ChatAnthropic, question: str,
                    chunks: list[dict]) -> str:
    """Generate a final answer grounded in the best chunks."""
    context = "\n\n---\n\n".join(
        f"[Chunk {i+1} | Relevance: {c['score']}/10]\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    prompt = (
        "You are a helpful assistant. Answer the user's question based ONLY on "
        "the provided context chunks. If the context doesn't contain enough "
        "information, say so honestly.\n\n"
        f"**Question:** {question}\n\n"
        f"**Context:**\n{context}\n\n"
        "Provide a clear, well-structured answer."
    )
    response = llm.invoke(prompt)
    return response.content


# ──────────────────────────────────────────────
# 9. Self-Correcting RAG Pipeline
# ──────────────────────────────────────────────

def run_rag_pipeline(api_key: str, question: str) -> dict:
    """
    Execute the full self-correcting RAG pipeline.

    Returns a dict with:
      - attempts: list of {query, chunks, avg_score}
      - final_answer: str
      - best_attempt_idx: int
    """
    llm = ChatAnthropic(
        model=SCORING_MODEL,
        api_key=api_key,
        max_tokens=1024,
    )

    attempts = []
    current_query = question

    status = st.status("Running RAG pipeline...", expanded=True)

    for attempt_num in range(1, MAX_ATTEMPTS + 1):
        status.update(label=f"Attempt {attempt_num}/{MAX_ATTEMPTS}...")

        # Retrieve
        status.write(f"**Attempt {attempt_num}:** Retrieving chunks for: _{current_query}_")
        chunks = retrieve_chunks(current_query)

        if not chunks:
            attempts.append({
                "query": current_query,
                "chunks": [],
                "avg_score": 0.0,
            })
            status.write("No chunks retrieved.")
            break

        # Score
        status.write(f"Scoring {len(chunks)} chunks with Claude...")
        scored_chunks = score_chunks(llm, question, chunks)
        avg = average_score(scored_chunks)

        attempts.append({
            "query": current_query,
            "chunks": scored_chunks,
            "avg_score": avg,
        })

        status.write(f"Average relevance score: **{avg:.1f}/10**")

        if avg >= RELEVANCE_THRESHOLD:
            status.write("Score meets threshold — proceeding to answer generation.")
            break

        if attempt_num < MAX_ATTEMPTS:
            status.write(
                f"Score below threshold ({RELEVANCE_THRESHOLD}). Reformulating query..."
            )
            current_query = reformulate_query(llm, question, scored_chunks, avg)
            status.write(f"New query: _{current_query}_")

    # Pick the best attempt
    best_idx = max(range(len(attempts)), key=lambda i: attempts[i]["avg_score"])
    best_chunks = attempts[best_idx]["chunks"]

    # Generate answer
    status.write("Generating final answer from best chunks...")
    answer_llm = ChatAnthropic(
        model=ANSWER_MODEL,
        api_key=api_key,
        max_tokens=2048,
    )
    final_answer = generate_answer(answer_llm, question, best_chunks)

    status.update(label="Pipeline complete!", state="complete", expanded=False)

    return {
        "attempts": attempts,
        "final_answer": final_answer,
        "best_attempt_idx": best_idx,
    }


# ──────────────────────────────────────────────
# 10. UI Rendering Helpers
# ──────────────────────────────────────────────

def render_attempt(attempt: dict, attempt_num: int, is_best: bool):
    """Render a single retrieval attempt inside an expander."""
    label = f"Retrieval Attempt {attempt_num}"
    if is_best:
        label += "  (Best)"

    with st.expander(label, expanded=(attempt_num == 1)):
        st.markdown(f"**Query:** {attempt['query']}")

        avg = attempt["avg_score"]
        css = score_css_class(int(avg))
        st.markdown(
            f'Average score: <span class="score-badge {css}">{avg:.1f}/10</span>',
            unsafe_allow_html=True,
        )

        if not attempt["chunks"]:
            st.warning("No chunks retrieved for this query.")
            return

        for i, chunk in enumerate(attempt["chunks"]):
            score = chunk.get("score", 0)
            css = score_css_class(score)
            page = chunk.get("metadata", {}).get("page", "?")

            st.markdown(
                f'**Chunk {i+1}** (page {page}) — '
                f'<span class="score-badge {css}">{score}/10</span>',
                unsafe_allow_html=True,
            )
            st.caption(chunk.get("reason", ""))
            st.code(chunk["text"][:500] + ("..." if len(chunk["text"]) > 500 else ""),
                     language=None)


def render_pipeline_steps(results: dict):
    """Show a step-by-step pipeline visualization."""
    st.markdown("#### Pipeline Steps")

    num_attempts = len(results["attempts"])
    steps = [
        ("PDF Chunked & Embedded", "done"),
        (f"Retrieved top-{TOP_K} chunks", "done"),
        (f"Scored with Claude ({SCORING_MODEL})", "done"),
    ]

    if num_attempts > 1:
        for i in range(1, num_attempts):
            steps.append((f"Reformulated query (attempt {i+1})", "done"))
            steps.append((f"Re-scored chunks (attempt {i+1})", "done"))

    steps.append(("Generated final answer", "done"))

    for label, state in steps:
        icon = {"done": ":white_check_mark:", "active": ":hourglass_flowing_sand:",
                "pending": ":white_circle:"}.get(state, ":white_circle:")
        st.markdown(f"{icon}  {label}")


# ──────────────────────────────────────────────
# 11. Main Streamlit App
# ──────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Self-Correcting RAG",
        page_icon=":mag:",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    # ── Sidebar ──────────────────────────────
    with st.sidebar:
        st.header("Configuration")

        api_key = st.text_input(
            "Anthropic API Key",
            type="password",
            value=os.environ.get("ANTHROPIC_API_KEY", ""),
            help="Enter your Anthropic API key or set ANTHROPIC_API_KEY env var.",
        )

        st.divider()
        st.header("Document Upload")

        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

        if uploaded_file is not None:
            # Only process if it's a new file
            if st.session_state.pdf_name != uploaded_file.name:
                with st.spinner("Processing PDF..."):
                    count = process_pdf(uploaded_file)
                st.success(f"Processed **{uploaded_file.name}**")
                st.metric("Chunks created", count)
            else:
                st.info(f"**{uploaded_file.name}** already loaded.")
                st.metric("Chunks", st.session_state.chunk_count)

        st.divider()
        st.caption("Self-Correcting RAG Demo")
        st.caption(f"Scoring model: `{SCORING_MODEL}`")
        st.caption(f"Relevance threshold: {RELEVANCE_THRESHOLD}/10")
        st.caption(f"Max retrieval attempts: {MAX_ATTEMPTS}")

    # ── Main Area ────────────────────────────
    st.title(":mag: Self-Correcting RAG System")
    st.markdown(
        "Upload a PDF in the sidebar, then ask a question. The system retrieves "
        "relevant chunks, scores them with Claude, and **automatically reformulates** "
        "the query if relevance is too low."
    )

    # Question input
    question = st.text_input(
        "Your question",
        placeholder="e.g. What are the key findings of this paper?",
    )

    col_btn, col_info = st.columns([1, 4])
    with col_btn:
        ask = st.button("Ask", type="primary", disabled=not question)
    with col_info:
        if not api_key:
            st.warning("Enter your API key in the sidebar.")
        elif not st.session_state.pdf_processed:
            st.info("Upload a PDF to get started.")

    # ── Run pipeline ─────────────────────────
    if ask and question and api_key and st.session_state.pdf_processed:
        results = run_rag_pipeline(api_key, question)
        st.session_state.results = results

    # ── Display results ──────────────────────
    results = st.session_state.results
    if results:
        st.divider()

        # Metrics row
        best = results["best_attempt_idx"]
        best_avg = results["attempts"][best]["avg_score"]
        num_attempts = len(results["attempts"])
        num_chunks = len(results["attempts"][best]["chunks"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence Score", f"{best_avg:.1f}/10")
        m2.metric("Retrieval Attempts", num_attempts)
        m3.metric("Chunks Used", num_chunks)

        # Attempt expanders
        st.markdown("### Retrieval Details")
        for i, attempt in enumerate(results["attempts"]):
            render_attempt(attempt, i + 1, is_best=(i == best))

        # Final answer
        st.markdown("### Final Answer")
        st.success(results["final_answer"])

        # Pipeline visualization
        with st.expander("Pipeline Visualization"):
            render_pipeline_steps(results)


if __name__ == "__main__":
    main()
