"""Simple RAG: retrieve chunks, then Groq answers using only those chunks."""
from config import get_db, get_llm

db = get_db()
llm = get_llm()

query = "Who founded Microsoft?"

# Step 1: find relevant chunks
docs = db.as_retriever(search_kwargs={"k": 5}).invoke(query)

# Step 2: build the prompt with the chunks as context
context = "\n\n".join(doc.page_content for doc in docs)
prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say "I don't have enough information."

Context:
{context}

Question: {query}
"""

# Step 3: ask Groq
response = llm.invoke(prompt)
print(f"Question: {query}\n")
print(f"Answer: {response.content}")
