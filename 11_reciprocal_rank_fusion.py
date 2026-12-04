import re
from collections import defaultdict
from config import get_db, get_llm

db = get_db()
llm = get_llm(temperature=0)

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
print("Notice how different query variations retrieved different documents.")


# ──────────────────────────────────────────────────────────────────
# Step 3: Reciprocal Rank Fusion (RRF)
# Score of a chunk = sum of 1 / (k + position) over every list it appears in
# ──────────────────────────────────────────────────────────────────
def reciprocal_rank_fusion(chunk_lists, k=60, verbose=True):
    if verbose:
        print("\n" + "=" * 60)
        print("APPLYING RECIPROCAL RANK FUSION")
        print("=" * 60)
        print(f"\nUsing k={k}")
        print("Calculating RRF scores...\n")

    rrf_scores = defaultdict(float)   # {chunk_text: score}
    all_unique_chunks = {}            # {chunk_text: chunk_object}
    chunk_id_map = {}                 # {chunk_text: "Chunk_1"} (for printing)
    chunk_counter = 1

    for query_idx, chunks in enumerate(chunk_lists, 1):
        if verbose:
            print(f"Processing Query {query_idx} results:")

        for position, chunk in enumerate(chunks, 1):  # position starts at 1
            chunk_content = chunk.page_content

            if chunk_content not in chunk_id_map:
                chunk_id_map[chunk_content] = f"Chunk_{chunk_counter}"
                chunk_counter += 1

            chunk_id = chunk_id_map[chunk_content]
            all_unique_chunks[chunk_content] = chunk

            position_score = 1 / (k + position)
            rrf_scores[chunk_content] += position_score

            if verbose:
                print(f"  Position {position}: {chunk_id} +{position_score:.4f} (running total: {rrf_scores[chunk_content]:.4f})")
                print(f"    Preview: {chunk_content[:80]}...")

        if verbose:
            print()

    # Sort by RRF score, highest first
    sorted_chunks = sorted(
        [(all_unique_chunks[text], score) for text, score in rrf_scores.items()],
        key=lambda x: x[1],
        reverse=True,
    )

    if verbose:
        print(f"RRF complete. Processed {len(sorted_chunks)} unique chunks from {len(chunk_lists)} queries.")

    return sorted_chunks


fused_results = reciprocal_rank_fusion(all_retrieval_results, k=60, verbose=True)

# ──────────────────────────────────────────────────────────────────
# Step 4: Show the final fused ranking
# ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL RRF RANKING")
print("=" * 60)

print(f"\nTop {min(10, len(fused_results))} documents after RRF fusion:\n")

for rank, (doc, rrf_score) in enumerate(fused_results[:10], 1):
    print(f"RANK {rank} (RRF Score: {rrf_score:.4f})")
    print(f"{doc.page_content[:200]}...")
    print("-" * 50)

print(f"\nFused {len(fused_results)} unique documents from {len(query_variations)} query variations.")
print("\nKey benefits:")
print("   - Chunks that appear in several queries get a higher score")
print("   - Higher positions contribute more to the final score")
print("   - k=60 keeps the position penalty gentle")
