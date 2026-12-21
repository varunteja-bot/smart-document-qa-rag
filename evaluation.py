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
# 3. EVALUATION QUESTIONS
# ==================================================
#
# Ground truth is based on the SECTION that contains
# the correct information, not the chunk ID.
#
# This is important because chunk IDs can change
# when we improve chunking.
# ==================================================

questions = [

    {
        "question":
            "What is the minimum CGPA required for campus placement?",
        "expected_section":
            "1. Placement Eligibility"
    },

    {
        "question":
            "What topics are included in the technical interview?",
        "expected_section":
            "2. Technical Interview Preparation"
    },

    {
        "question":
            "What stages should a basic RAG application contain?",
        "expected_section":
            "3. RAG Project Requirements"
    },

    {
        "question":
            "What features should the RAG application have?",
        "expected_section":
            "4. Recommended RAG Project Features"
    },

    {
        "question":
            "What is the purpose of PDF Upload in the RAG application?",
        "expected_section":
            "4. Recommended RAG Project Features"
    },

    {
        "question":
            "What is the purpose of Text Extraction?",
        "expected_section":
            "4. Recommended RAG Project Features"
    },

    {
        "question":
            "What is Vector Search used for?",
        "expected_section":
            "4. Recommended RAG Project Features"
    },

    {
        "question":
            "What is the interview process at TechNova Solutions?",
        "expected_section":
            "6. Sample Company Information"
    },

    {
        "question":
            "How long is the TechNova Solutions internship?",
        "expected_section":
            "6. Sample Company Information"
    },

    {
        "question":
            "What are the selection stages at TechNova Solutions?",
        "expected_section":
            "6. Sample Company Information"
    }

]


# ==================================================
# 4. HELPER FUNCTION
# ==================================================

def section_matches(
    metadata,
    expected_section
):
    return (
        metadata
        and metadata.get("section", "").strip()
        == expected_section
    )


# ==================================================
# 5. EVALUATION
# ==================================================

chroma_hit_1 = 0
chroma_hit_3 = 0
chroma_hit_5 = 0

reranker_hit_1 = 0
reranker_hit_3 = 0
reranker_hit_5 = 0


print()
print("RAG RETRIEVAL EVALUATION")
print("=" * 60)


for index, item in enumerate(
    questions,
    start=1
):

    question = item["question"]
    expected_section = item["expected_section"]

    print()
    print(f"Question {index}: {question}")
    print(f"Expected Section: {expected_section}")

    # ------------------------------------------------
    # Create query embedding
    # ------------------------------------------------

    query_embedding = model.encode(
        question
    )

    # ------------------------------------------------
    # ChromaDB retrieval
    # ------------------------------------------------

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=5
    )

    retrieved_chunks = (
        results["documents"][0]
    )

    retrieved_metadata = (
        results["metadatas"][0]
    )

    # ------------------------------------------------
    # ChromaDB section ranking
    # ------------------------------------------------

    chroma_sections = [
        metadata.get("section", "")
        if metadata
        else ""
        for metadata in retrieved_metadata
    ]

    print()
    print("ChromaDB ranking:")

    for rank, section in enumerate(
        chroma_sections,
        start=1
    ):
        print(
            f"  Rank {rank}: {section}"
        )

    chroma_hit_position = None

    for rank, metadata in enumerate(
        retrieved_metadata,
        start=1
    ):

        if section_matches(
            metadata,
            expected_section
        ):

            chroma_hit_position = rank
            break

    if chroma_hit_position == 1:
        chroma_hit_1 += 1

    if (
        chroma_hit_position is not None
        and chroma_hit_position <= 3
    ):
        chroma_hit_3 += 1

    if (
        chroma_hit_position is not None
        and chroma_hit_position <= 5
    ):
        chroma_hit_5 += 1

    # ------------------------------------------------
    # Reranking
    # ------------------------------------------------

    ranked_results = rerank(
        question,
        retrieved_chunks
    )

    # ------------------------------------------------
    # Match reranked chunks back to metadata
    # ------------------------------------------------

    reranked_metadata = []

    for score, chunk in ranked_results:

        matched_metadata = None

        for metadata, original_chunk in zip(
            retrieved_metadata,
            retrieved_chunks
        ):

            if original_chunk == chunk:

                matched_metadata = metadata
                break

        reranked_metadata.append(
            matched_metadata
        )

    print()
    print("Reranker ranking:")

    for rank, (
        score,
        chunk
    ) in enumerate(
        ranked_results,
        start=1
    ):

        metadata = (
            reranked_metadata[rank - 1]
        )

        section = (
            metadata.get("section", "")
            if metadata
            else ""
        )

        print(
            f"  Rank {rank}: "
            f"{section} "
            f"(score={score:.4f})"
        )

    reranker_hit_position = None

    for rank, metadata in enumerate(
        reranked_metadata,
        start=1
    ):

        if section_matches(
            metadata,
            expected_section
        ):

            reranker_hit_position = rank
            break

    if reranker_hit_position == 1:
        reranker_hit_1 += 1

    if (
        reranker_hit_position is not None
        and reranker_hit_position <= 3
    ):
        reranker_hit_3 += 1

    if (
        reranker_hit_position is not None
        and reranker_hit_position <= 5
    ):
        reranker_hit_5 += 1


# ==================================================
# 6. FINAL RESULTS
# ==================================================

total_questions = len(
    questions
)

print()
print("=" * 60)
print("OVERALL EVALUATION RESULTS")
print("=" * 60)

print()
print(
    f"Total Questions: "
    f"{total_questions}"
)

print()
print(
    f"{'Metric':<15}"
    f"{'ChromaDB':<15}"
    f"{'Reranker':<15}"
)

print(
    f"{'Hit@1':<15}"
    f"{(chroma_hit_1 / total_questions) * 100:.1f}%"
    f"{'':<8}"
    f"{(reranker_hit_1 / total_questions) * 100:.1f}%"
)

print(
    f"{'Hit@3':<15}"
    f"{(chroma_hit_3 / total_questions) * 100:.1f}%"
    f"{'':<8}"
    f"{(reranker_hit_3 / total_questions) * 100:.1f}%"
)

print(
    f"{'Hit@5':<15}"
    f"{(chroma_hit_5 / total_questions) * 100:.1f}%"
    f"{'':<8}"
    f"{(reranker_hit_5 / total_questions) * 100:.1f}%"
)

print()
print("EVALUATION COMPLETE")
