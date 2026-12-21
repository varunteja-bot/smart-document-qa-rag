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
# 4. EVALUATION QUESTIONS
# ==================================================

evaluation_questions = [

    {
        "question":
        "What is the minimum CGPA required for campus placement?",
        "keyword":
        "7.0"
    },

    {
        "question":
        "What topics are included in the technical interview?",
        "keyword":
        "Data Structures and Algorithms"
    },

    {
        "question":
        "What problem does RAG solve?",
        "keyword":
        "hallucinations"
    },

    {
        "question":
        "What are the main stages of a RAG system?",
        "keyword":
        "document ingestion"
    },

    {
        "question":
        "What features should a basic RAG project contain?",
        "keyword":
        "PDF Upload"
    },

    {
        "question":
        "What is the purpose of PDF upload?",
        "keyword":
        "documents"
    },

    {
        "question":
        "What RAG problem can occur when retrieved context is irrelevant?",
        "keyword":
        "hallucinations"
    },

    {
        "question":
        "What is discussed in the technical interview at TechNova Solutions?",
        "keyword":
        "technical interview"
    },

    {
        "question":
        "How long is the TechNova Solutions internship?",
        "keyword":
        "six-month"
    },

    {
        "question":
        "What are the selection stages at TechNova Solutions?",
        "keyword":
        "online coding assessment"
    }

]


# ==================================================
# 5. METRICS
# ==================================================

hit_at_1 = 0
hit_at_3 = 0
hit_at_5 = 0


# ==================================================
# 6. RUN EVALUATION
# ==================================================

for number, item in enumerate(
    evaluation_questions,
    1
):

    question = item["question"]
    keyword = item["keyword"]


    print("\n" + "=" * 70)

    print(
        f"Question {number}: "
        f"{question}"
    )


    # ----------------------------------------------
    # Create query embedding
    # ----------------------------------------------

    query_embedding = embedding_model.encode(
        question
    )


    # ----------------------------------------------
    # Retrieve same top 5 candidates
    # ----------------------------------------------

    results = collection.query(

        query_embeddings=[
            query_embedding.tolist()
        ],

        n_results=5

    )


    chunks = results["documents"][0]


    # ----------------------------------------------
    # Create query-chunk pairs
    # ----------------------------------------------

    pairs = []

    for chunk in chunks:

        pairs.append(
            [
                question,
                chunk
            ]
        )


    # ----------------------------------------------
    # Alternative reranker
    # ----------------------------------------------

    scores = alternative_reranker.predict(
        pairs
    )


    ranked_results = sorted(
        zip(scores, chunks),
        reverse=True
    )


    # ----------------------------------------------
    # Find correct chunk
    # ----------------------------------------------

    correct_rank = None


    for rank, (score, chunk) in enumerate(
        ranked_results,
        1
    ):

        if keyword.lower() in chunk.lower():

            correct_rank = rank

            break


    # ----------------------------------------------
    # Display result
    # ----------------------------------------------

    if correct_rank is not None:

        print(
            f"Correct chunk rank: "
            f"{correct_rank}"
        )

    else:

        print(
            "Correct chunk not found "
            "in top 5."
        )


    # ----------------------------------------------
    # Calculate Hit@K
    # ----------------------------------------------

    if correct_rank == 1:

        hit_at_1 += 1


    if (
        correct_rank is not None
        and correct_rank <= 3
    ):

        hit_at_3 += 1


    if (
        correct_rank is not None
        and correct_rank <= 5
    ):

        hit_at_5 += 1


# ==================================================
# 7. FINAL RESULTS
# ==================================================

total = len(
    evaluation_questions
)


print("\n" + "=" * 70)

print(
    "ALTERNATIVE RERANKER EVALUATION"
)

print("=" * 70)


print(
    f"\nTotal Questions: "
    f"{total}"
)


print(
    f"Hit@1: "
    f"{(hit_at_1 / total) * 100:.1f}%"
)


print(
    f"Hit@3: "
    f"{(hit_at_3 / total) * 100:.1f}%"
)


print(
    f"Hit@5: "
    f"{(hit_at_5 / total) * 100:.1f}%"
)


# ==================================================
# 8. COMPARISON
# ==================================================

print("\n" + "=" * 70)

print(
    "COMPARISON WITH CURRENT RERANKER"
)

print("=" * 70)


print(
    "\nCurrent Reranker:"
)

print(
    "Hit@1: 90.0%"
)

print(
    "Hit@3: 100.0%"
)

print(
    "Hit@5: 100.0%"
)


print(
    "\nAlternative Reranker:"
)

print(
    f"Hit@1: "
    f"{(hit_at_1 / total) * 100:.1f}%"
)

print(
    f"Hit@3: "
    f"{(hit_at_3 / total) * 100:.1f}%"
)

print(
    f"Hit@5: "
    f"{(hit_at_5 / total) * 100:.1f}%"
)