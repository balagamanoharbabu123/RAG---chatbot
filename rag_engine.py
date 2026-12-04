"""
The brain of the project. Used by both app.py (Streamlit) and chat_cli.py (terminal).

Flow for every question:
  1. rewrite      - make a follow-up question standalone using the chat history
  2. retrieve     - find the best chunks (normal search, or multi-query + RRF)
  3. build prompt - put the chunks and the question into one prompt
  4. generate     - Groq writes the answer from those chunks only
"""
import re
from collections import defaultdict
from langchain_core.messages import HumanMessage, SystemMessage

MAX_HISTORY_MESSAGES = 6  # remember only the last 6 messages (keeps it fast and cheap)

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using only the provided documents "
    "and the conversation history. Be clear and concise."
)


# ──────────────────────────────────────────────────────────────
# 1. Rewrite the question (history-aware)
# ──────────────────────────────────────────────────────────────
def rewrite_question(llm, question, chat_history):
    """'What about its revenue?' -> 'What is Tesla's revenue?'"""
    if not chat_history:
        return question

    messages = (
        [SystemMessage(content="Given the chat history, rewrite the new question to be standalone "
                               "and searchable. Return ONLY the rewritten question.")]
        + chat_history[-MAX_HISTORY_MESSAGES:]
        + [HumanMessage(content=f"New question: {question}")]
    )
    rewritten = (llm.invoke(messages).content or "").strip()
    return rewritten or question


# ──────────────────────────────────────────────────────────────
# 2. Retrieval: multi-query + Reciprocal Rank Fusion
# ──────────────────────────────────────────────────────────────
def parse_query_lines(text, n=3):
    """Turn the LLM reply (one query per line) into a clean list."""
    queries = []
    for line in (text or "").split("\n"):
        cleaned = re.sub(r"^\s*(\d+[.)]|[-•*])\s*", "", line).strip()
        if cleaned:
            queries.append(cleaned)
    return queries[:n]


def generate_query_variations(llm, question, n=3):
    prompt = f"""Generate {n} different variations of this query that would help retrieve relevant documents:

Original query: {question}

Return {n} alternative queries that rephrase or approach the same question from different angles.
Return ONLY the {n} queries, one per line, with no numbering and no extra text."""
    return parse_query_lines(llm.invoke(prompt).content, n)


def reciprocal_rank_fusion(doc_lists, k=60):
    """Score of a chunk = sum of 1 / (k + position) over every list it appears in."""
    scores = defaultdict(float)
    unique_docs = {}
    for docs in doc_lists:
        for position, doc in enumerate(docs, 1):
            scores[doc.page_content] += 1 / (k + position)
            unique_docs[doc.page_content] = doc
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(unique_docs[text], score) for text, score in ranked]


def retrieve(db, question, k=4, llm=None, use_multi_query=False):
    """Return (chunks, query_variations)."""
    if not use_multi_query or llm is None:
        return db.similarity_search(question, k=k), []

    variations = generate_query_variations(llm, question)
    all_queries = [question] + variations
    result_lists = [db.similarity_search(q, k=k + 2) for q in all_queries]
    fused = reciprocal_rank_fusion(result_lists)
    return [doc for doc, _ in fused[:k]], variations


# ──────────────────────────────────────────────────────────────
# 3. Build the prompt
# ──────────────────────────────────────────────────────────────
def source_name(doc):
    """'docs\\Tesla.txt' or 'Tesla.txt' -> 'Tesla.txt'"""
    return re.split(r"[\\/]", doc.metadata.get("source", "unknown"))[-1]


def build_messages(question, docs, chat_history):
    context = "\n\n".join(f"[Source: {source_name(d)}]\n{d.page_content}" for d in docs)
    user_prompt = f"""Based on the following documents, please answer this question: {question}

Documents:
{context}

Answer using only the information from these documents. If the answer is not in the documents, say "I don't have enough information to answer that question based on the provided documents.\""""
    return (
        [SystemMessage(content=SYSTEM_PROMPT)]
        + chat_history[-MAX_HISTORY_MESSAGES:]
        + [HumanMessage(content=user_prompt)]
    )


# ──────────────────────────────────────────────────────────────
# 4. Put it all together
# ──────────────────────────────────────────────────────────────
def prepare(question, chat_history, db, llm, k=4, use_multi_query=False):
    """Steps 1-3. Returns everything needed to generate (and show) the answer."""
    search_question = rewrite_question(llm, question, chat_history)
    docs, variations = retrieve(db, search_question, k=k, llm=llm, use_multi_query=use_multi_query)
    return {
        "search_question": search_question,
        "variations": variations,
        "docs": docs,
        "messages": build_messages(question, docs, chat_history),
    }


def stream_answer(llm, messages):
    """Step 4. Yields the answer piece by piece, so the user sees it appear instantly."""
    for chunk in llm.stream(messages):
        if chunk.content:
            yield chunk.content
