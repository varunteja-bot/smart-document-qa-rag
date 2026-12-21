import chromadb

from sentence_transformers import SentenceTransformer

from reranker import rerank


# ==================================================
# 1. LOAD EMBEDDING MODEL
# ==================================================

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==================================================
# 2. CONNECT TO CHROMADB
# ==================================================

chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents"
)


# ==================================================
# 3. QUESTION
# ==================================================

question = "What problem does RAG solve?"


# ==================================================
# 4. CONVERT QUESTION TO EMBEDDING
# ==================================================

query_embedding = model.encode(
    question
)


# ==================================================
# 5. CHROMADB RETRIEVAL
# ==================================================

results = collection.query(
    query_embeddings=[
        query_embedding.tolist()
    ],
    n_results=5
)


chunks = results["documents"][0]
distances = results["distances"][0]


# ==================================================
# 6. DISPLAY CHROMADB RESULTS
# ==================================================

print("\n" + "=" * 70)
print("CHROMADB RESULTS")
print("=" * 70)

for i in range(len(chunks)):

    print(f"\nRank {i + 1}")
    print(f"Distance: {distances[i]:.4f}")
    print(f"Chunk:\n{chunks[i]}")


# ==================================================
# 7. RERANK THE SAME CANDIDATES
# ==================================================

ranked_results = rerank(
    question,
    chunks
)


# ==================================================
# 8. DISPLAY RERANKER RESULTS
# ==================================================

print("\n" + "=" * 70)
print("RERANKER RESULTS")
print("=" * 70)

for i, (score, chunk) in enumerate(
    ranked_results,
    1
):

    print(f"\nRank {i}")
    print(f"Reranker Score: {score:.4f}")
    print(f"Chunk:\n{chunk}")


# ==================================================
# 9. CHECK WHERE THE CORRECT CHUNK APPEARS
# ==================================================

keyword = "hallucinations"

print("\n" + "=" * 70)
print("CORRECT CHUNK ANALYSIS")
print("=" * 70)


chroma_rank = None

for i, chunk in enumerate(
    chunks,
    1
):

    if keyword.lower() in chunk.lower():

        chroma_rank = i
        break


reranker_rank = None

for i, (score, chunk) in enumerate(
    ranked_results,
    1
):

    if keyword.lower() in chunk.lower():

        reranker_rank = i
        break


print(
    f"\nChromaDB correct chunk rank: "
    f"{chroma_rank}"
)

print(
    f"Reranker correct chunk rank: "
    f"{reranker_rank}"
)


# ==================================================
# 10. FINAL INTERPRETATION
# ==================================================

if chroma_rank is None:

    print(
        "\nThe correct chunk was NOT found "
        "in ChromaDB's top 5."
    )

elif reranker_rank == 1:

    print(
        "\nThe correct chunk was retrieved "
        "and ranked #1 by the reranker."
    )

elif reranker_rank is not None:

    print(
        "\nThe correct chunk was retrieved by "
        "ChromaDB but the reranker ranked it "
        f"#{reranker_rank}."
    )