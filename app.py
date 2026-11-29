"""
RAG Assistant — AI Engineering Knowledge Base
Built with Streamlit + ChromaDB + sentence-transformers + Groq
"""

# ── sqlite3 compatibility patch for Streamlit Cloud ──────────────────────────
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from rag.chunker import chunk_documents
from rag.llm import build_context, get_answer
from rag.loaders import load_file
from rag.vectorstore import VectorStore, get_embedding_model

load_dotenv()

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="RAG Assistant: AI Knowledge Base",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading embedding model…")
def get_vector_store() -> VectorStore:
    """Singleton VectorStore — cached for the full session."""
    get_embedding_model()   # pre-load model while spinner is visible
    return VectorStore(persist_dir="./chroma_db")


def load_banned_words(path: str = "banned_words.txt") -> set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, "r") as f:
        return {line.strip().lower() for line in f if line.strip()}


def contains_banned(text: str, banned: set[str]) -> str | None:
    """Return the first banned word found, or None."""
    text_lower = text.lower()
    for word in banned:
        if word in text_lower:
            return word
    return None


BANNED_WORDS = load_banned_words()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
if "messages" not in st.session_state:
    st.session_state.messages = []          # [{role, content}]
if "last_chunks" not in st.session_state:
    st.session_state.last_chunks = []       # retrieved chunks from last query
if "ingest_log" not in st.session_state:
    st.session_state.ingest_log = []        # list of ingest result strings

vs = get_vector_store()

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — Upload + Ingest + Knowledge Base Table
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("RAG Assistant")
    st.caption("AI Engineering Knowledge Base")
    st.divider()

    # ── API Key check ─────────────────────────────────────────────────────────
    if not GROQ_API_KEY:
        st.error("⚠️ GROQ_API_KEY not found. Add it to your .env file or Streamlit Secrets.")
    else:
        st.success("✅ Groq API key loaded")

    st.divider()

    # ── File Upload ───────────────────────────────────────────────────────────
    st.subheader("📤 Upload Documents")
    st.caption("Supported: PDF, DOCX, TXT, MD, CSV")

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    col1, col2 = st.columns(2)
    ingest_clicked = col1.button("⚡ Ingest", use_container_width=True, type="primary")
    clear_kb = col2.button("🗑️ Clear KB", use_container_width=True)

    if clear_kb:
        vs.client.delete_collection("knowledge_base")
        vs.collection = vs.client.get_or_create_collection(
            "knowledge_base", metadata={"hnsw:space": "cosine"}
        )
        st.session_state.ingest_log = []
        st.session_state.last_chunks = []
        st.success("Knowledge base cleared.")
        st.rerun()

    # ── Ingest Logic ──────────────────────────────────────────────────────────
    if ingest_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one file first.")
        else:
            for uf in uploaded_files:
                ext = os.path.splitext(uf.name)[1].lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(uf.read())
                    tmp_path = tmp.name

                try:
                    with st.spinner(f"Ingesting {uf.name}…"):
                        docs = load_file(tmp_path)
                        # Restore original filename in metadata
                        for d in docs:
                            d["source"] = uf.name
                        chunks = chunk_documents(docs, chunk_size=800, overlap=150)
                        count = vs.ingest(chunks)
                        msg = f"✅ **{uf.name}** — {len(docs)} section(s) → {count} chunks ingested"
                        st.session_state.ingest_log.append(msg)
                        st.success(msg)
                except Exception as e:
                    err = f"❌ **{uf.name}** — Error: {e}"
                    st.session_state.ingest_log.append(err)
                    st.error(err)
                finally:
                    os.unlink(tmp_path)

    # ── Ingest Log ────────────────────────────────────────────────────────────
    if st.session_state.ingest_log:
        with st.expander("📋 Ingest log", expanded=False):
            for log in st.session_state.ingest_log[-10:]:
                st.markdown(log)

    st.divider()

    # ── Knowledge Base Table ──────────────────────────────────────────────────
    st.subheader("Knowledge Base")
    kb_info = vs.get_collection_info()
    if not kb_info:
        st.info("No documents ingested yet. Upload files and click Ingest.")
    else:
        st.caption(f"**{vs.total_chunks()} total chunks** across {len(kb_info)} file(s)")
        st.dataframe(
            kb_info,
            use_container_width=True,
            hide_index=True,
            column_config={
                "File": st.column_config.TextColumn("File"),
                "Type": st.column_config.TextColumn("Type", width="small"),
                "Chunks": st.column_config.NumberColumn("Chunks", width="small"),
            },
        )

    st.divider()
    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_chunks = []
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN AREA — Chat (left) + Retrieved Chunks (right)
# ══════════════════════════════════════════════════════════════════════════════
st.title("🧠 RAG Assistant: AI Engineering Knowledge Base")
st.caption("Ask questions about your uploaded documents. The assistant only answers from your files.")
st.divider()

chat_col, chunks_col = st.columns([3, 2])

# ── Chat Column ───────────────────────────────────────────────────────────────
with chat_col:
    st.subheader("Chat")

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input
    if question := st.chat_input("Ask a question about your documents…"):

        # 1. Banned word check on the QUESTION
        bad_word = contains_banned(question, BANNED_WORDS)
        if bad_word:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                refusal = f"⚠️ Your question contains a restricted term (*{bad_word}*). Please rephrase and try again."
                st.warning(refusal)
            st.session_state.messages.append({"role": "user", "content": question})
            st.session_state.messages.append({"role": "assistant", "content": refusal})
            st.stop()

        # 2. Need documents ingested
        if vs.total_chunks() == 0:
            st.warning("📂 Please upload and ingest documents first (use the sidebar).")
            st.stop()

        # 3. Need API key
        if not GROQ_API_KEY:
            st.error("🔑 GROQ_API_KEY is not set. Add it to .env or Streamlit Secrets.")
            st.stop()

        # 4. Show user message
        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.messages.append({"role": "user", "content": question})

        # 5. Retrieve + generate
        with st.chat_message("assistant"):
            with st.spinner("Searching documents…"):
                chunks = vs.query(question, n_results=3, threshold=0.30)
                st.session_state.last_chunks = chunks

            with st.spinner("Generating answer…"):
                try:
                    answer = get_answer(question, chunks, GROQ_API_KEY)
                except Exception as e:
                    answer = f"❌ LLM error: {e}"

            # 6. Banned word check on the ANSWER
            bad_word_ans = contains_banned(answer, BANNED_WORDS)
            if bad_word_ans:
                answer = "⚠️ The generated response contained a restricted term and was blocked. Please rephrase your question."

            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

# ── Retrieved Chunks Column ───────────────────────────────────────────────────
with chunks_col:
    st.subheader("Retrieved Chunks")

    if not st.session_state.last_chunks:
        st.info("Ask a question to see the retrieved document chunks here.")
    else:
        st.caption(f"Top **{len(st.session_state.last_chunks)}** relevant chunk(s) used to generate the answer.")
        for i, chunk in enumerate(st.session_state.last_chunks, start=1):
            source = chunk.get("source", "unknown")
            location = chunk.get("location", "")
            similarity = chunk.get("similarity", 0)
            file_type = chunk.get("file_type", "")
            text = chunk.get("text", "")

            with st.expander(
                f"**[{i}] {source}** — {location} | similarity: {similarity:.0%}",
                expanded=(i == 1),
            ):
                st.caption(f"📄 {file_type} file")
                st.markdown(f"> {text[:600]}{'…' if len(text) > 600 else ''}")
