"""
STEP 2 - Streamlit chat app.   Run with:  streamlit run app.py
(Run ingestion_pipeline.py once before this.)
"""
import os
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from config import DOCS_PATH, PERSIST_DIR, get_db, get_llm
from rag_engine import prepare, stream_answer, source_name

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="centered")
st.title("🤖 RAG Chatbot")
st.caption("Ask questions about the company documents. Embeddings: HuggingFace | Answers: Groq")

# ── Safety checks ────────────────────────────────────────────
if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY not found. Add it to your .env file and restart the app.")
    st.stop()

if not os.path.exists(PERSIST_DIR):
    st.error("Database not found. Run `python ingestion_pipeline.py` first, then restart the app.")
    st.stop()


# ── Load the heavy things only ONCE (this is what makes the app fast) ──
@st.cache_resource(show_spinner="Loading embedding model and database (first time only)...")
def load_resources():
    return get_db(), get_llm()


db, llm = load_resources()

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    k = st.slider("Chunks to retrieve (k)", min_value=2, max_value=8, value=4)
    use_multi_query = st.checkbox(
        "Smart search (multi-query + RRF)",
        value=False,
        help="Groq rewrites your question 3 ways and the results are merged. "
             "Better coverage, but one extra AI call, so a bit slower.",
    )
    show_sources = st.checkbox("Show retrieved chunks", value=True)

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Documents")
    if os.path.isdir(DOCS_PATH):
        for name in sorted(os.listdir(DOCS_PATH)):
            if name.lower().endswith(".txt"):
                st.write(f"• {name}")

# ── Chat history (kept in session_state) ─────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []


def to_langchain_history(messages):
    return [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in messages
    ]


def render_sources(sources, chunks):
    if sources:
        st.caption("Sources: " + ", ".join(sources))
    if show_sources and chunks:
        with st.expander("Retrieved chunks"):
            for i, text in enumerate(chunks, 1):
                st.markdown(f"**Chunk {i}**")
                st.text(text)


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_sources(m.get("sources"), m.get("chunks"))

# ── New question ─────────────────────────────────────────────
question = st.chat_input("Ask about Google, Microsoft, Nvidia, SpaceX or Tesla...")

if question:
    history = to_langchain_history(st.session_state.messages)  # history BEFORE this question
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                prep = prepare(question, history, db, llm, k=k, use_multi_query=use_multi_query)

            if prep["search_question"] != question:
                st.caption(f"Searched for: {prep['search_question']}")
            if prep["variations"]:
                st.caption("Query variations: " + " | ".join(prep["variations"]))

            answer = st.write_stream(stream_answer(llm, prep["messages"]))
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

        sources = sorted({source_name(d) for d in prep["docs"]})
        chunks = [d.page_content for d in prep["docs"]]
        render_sources(sources, chunks)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "chunks": chunks}
    )
