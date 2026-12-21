import chromadb

from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder


# ==================================================
# 1. LOAD EMBEDDING MODEL
# ==================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==================================================
# 2. LOAD ALTERNATIVE RERANKER
# ==================================================

alternative_reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-12-v2"
)


# ==================================================
# 3. CONNECT TO CHROMADB
# ==================================================

chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents"
)


# ==================================================
# 4. QUESTION
# ==================================================

question = "What problem does RAG solve?"


# ==================================================
# 5. VECTOR RETRIEVAL
# ==================================================

query_embedding = embedding_model.encode(
    question
)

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
# 7. CREATE QUERY-CHUNK PAIRS
# ==================================================

pairs = []

for chunk in chunks:

    pairs.append(
        [question, chunk]
    )


# ==================================================
# 8. SCORE WITH ALTERNATIVE RERANKER
# ==================================================

scores = alternative_reranker.predict(
    pairs
)


ranked_results = sorted(
    zip(scores, chunks),
    reverse=True
)


# ==================================================
# 9. DISPLAY RESULTS
# ==================================================

print("\n" + "=" * 70)
print("ALTERNATIVE RERANKER RESULTS")
print("=" * 70)

for i, (score, chunk) in enumerate(
    ranked_results,
    1
):

    print(f"\nRank {i}")
    print(f"Reranker Score: {score:.4f}")
    print(f"Chunk:\n{chunk}")


# ==================================================
# 10. FIND ANSWER-BEARING CHUNK
# ==================================================

keyword = "hallucinations"

correct_rank = None

for i, (score, chunk) in enumerate(
    ranked_results,
    1
):

    if keyword.lower() in chunk.lower():

        correct_rank = i
        break


# ==================================================
# 11. FINAL RESULT
# ==================================================

print("\n" + "=" * 70)
print("ALTERNATIVE RERANKER ANALYSIS")
print("=" * 70)

print(
    f"\nAnswer-bearing chunk rank: "
    f"{correct_rank}"
)

if correct_rank == 1:

    print(
        "\nSUCCESS: The alternative reranker "
        "ranked the answer-bearing chunk #1."
    )

elif correct_rank is not None:

    print(
        "\nThe alternative reranker ranked "
        f"the answer-bearing chunk #{correct_rank}."
    )

else:

    print(
        "\nThe answer-bearing chunk was not "
        "found in the reranked results."
    )