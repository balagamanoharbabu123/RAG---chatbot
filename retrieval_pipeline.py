"""Simple retrieval test: finds the 5 most similar chunks for one question."""
from config import get_db

db = get_db()

query = "Who founded Microsoft?"

retriever = db.as_retriever(search_kwargs={"k": 5})
relevant_docs = retriever.invoke(query)

print(f"User Query: {query}")
print("--- Context ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"\nDocument {i} (source: {doc.metadata.get('source')}):\n{doc.page_content}")
