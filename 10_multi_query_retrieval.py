import re
from config import get_db, get_llm

db = get_db()
llm = get_llm(temperature=0)

# Original query (use a Tesla question after you add Tesla.txt to docs)
original_query = "How does Google make money?"
print(f"Original Query: {original_query}\n")

# ──────────────────────────────────────────────────────────────────
# Step 1: Generate multiple query variations with Groq
# ──────────────────────────────────────────────────────────────────
prompt = f"""Generate 3 different variations of this query that would help retrieve relevant documents:

Original query: {original_query}

Return 3 alternative queries that rephrase or approach the same question from different angles.
Return ONLY the 3 queries, one per line, with no numbering and no extra text."""

response = llm.invoke(prompt)

# Turn the reply into a clean list (removes any "1." or "-" the model adds)
query_variations = []
for line in response.content.split("\n"):
    cleaned = re.sub(r"^\s*(\d+[.)]|[-•*])\s*", "", line).strip()
    if cleaned:
        query_variations.append(cleaned)
query_variations = query_variations[:3]

print("Generated Query Variations:")
for i, variation in enumerate(query_variations, 1):
    print(f"{i}. {variation}")

print("\n" + "=" * 60)

# ──────────────────────────────────────────────────────────────────
# Step 2: Search with each variation and store the results
# ──────────────────────────────────────────────────────────────────
retriever = db.as_retriever(search_kwargs={"k": 5})
all_retrieval_results = []

for i, query in enumerate(query_variations, 1):
    print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")

    docs = retriever.invoke(query)
    all_retrieval_results.append(docs)

    print(f"Retrieved {len(docs)} documents:\n")

    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content[:150]}...\n")

    print("-" * 50)

print("\n" + "=" * 60)
print("Multi-Query Retrieval Complete!")

# all_retrieval_results looks like this:
# [
#     [Doc1, Doc2, Doc3, Doc4, Doc5],   <- Query 1 results
#     [Doc2, Doc1, Doc6, Doc7, Doc3],   <- Query 2 results
#     [Doc8, Doc2, Doc9, Doc10, Doc11]  <- Query 3 results
# ]
