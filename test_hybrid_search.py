import chromadb

from sentence_transformers import SentenceTransformer

from rank_bm25 import BM25Okapi

from reranker import rerank


# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# CONNECT TO CHROMADB
# ==========================================

chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents"
)


# ==========================================
# GET ALL DOCUMENT CHUNKS
# ==========================================

all_data = collection.get(
    include=["documents", "metadatas"]
)

all_ids = all_data["ids"]

all_chunks = all_data["documents"]


# ==========================================
# CREATE BM25 INDEX
# ==========================================

tokenized_chunks = [
    chunk.lower().split()
    for chunk in all_chunks
]

bm25 = BM25Okapi(
    tokenized_chunks
)


# ==========================================
# EVALUATION QUESTIONS
# ==========================================

evaluation_questions = [

    {
        "question": "What is the minimum CGPA required for campus placement?",
        "expected_chunk_id": "rag_sample_document.pdf_0"
    },

    {
        "question": "What topics are included in the technical interview?",
        "expected_chunk_id": "rag_sample_document.pdf_1"
    },

    {
        "question": "What stages are included in a RAG application?",
        "expected_chunk_id": "rag_sample_document.pdf_2"
    },

    {
        "question": "What features should a RAG application have?",
        "expected_chunk_id": "rag_sample_document.pdf_2"
    },

    {
        "question": "What is the purpose of PDF upload?",
        "expected_chunk_id": "rag_sample_document.pdf_2"
    },

    {
        "question": "What is the purpose of text extraction?",
        "expected_chunk_id": "rag_sample_document.pdf_3"
    },

    {
        "question": "What is vector search used for?",
        "expected_chunk_id": "rag_sample_document.pdf_3"
    },

    {
        "question": "What is the interview process at TechNova Solutions?",
        "expected_chunk_id": "rag_sample_document.pdf_5"
    },

    {
        "question": "How long is the TechNova Solutions internship?",
        "expected_chunk_id": "rag_sample_document.pdf_5"
    },

    {
        "question": "What are the stages of the TechNova Solutions selection process?",
        "expected_chunk_id": "rag_sample_document.pdf_5"
    }

]


# ==========================================
# COUNTERS
# ==========================================

vector_hit1 = 0
hybrid_hit1 = 0


# ==========================================
# EVALUATE EACH QUESTION
# ==========================================

for item in evaluation_questions:

    question = item["question"]

    expected_chunk_id = item["expected_chunk_id"]


    print("\n==========================================")
    print("Question:", question)
    print("Expected:", expected_chunk_id)
    print("==========================================")


    # ======================================
    # VECTOR SEARCH
    # ======================================

    query_embedding = model.encode(
        question
    )

    vector_results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=5
    )

    vector_ids = vector_results["ids"][0]

    vector_chunks = vector_results["documents"][0]


    # ======================================
    # CURRENT SYSTEM
    #
    # VECTOR SEARCH → RERANKER
    # ======================================

    reranked_vector = rerank(
        question,
        vector_chunks
    )

    vector_ranked_ids = []

    for score, chunk in reranked_vector:

        for chunk_id, original_chunk in zip(
            vector_ids,
            vector_chunks
        ):

            if chunk == original_chunk:

                vector_ranked_ids.append(
                    chunk_id
                )

                break


    if (
        len(vector_ranked_ids) > 0
        and vector_ranked_ids[0] == expected_chunk_id
    ):

        vector_hit1 += 1

        print("Current System Hit@1: ✅")

    else:

        print("Current System Hit@1: ❌")


    # ======================================
    # BM25 KEYWORD SEARCH
    # ======================================

    tokenized_query = question.lower().split()

    bm25_scores = bm25.get_scores(
        tokenized_query
    )

    top_bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:5]


    bm25_ids = [
        all_ids[i]
        for i in top_bm25_indices
    ]

    bm25_chunks = [
        all_chunks[i]
        for i in top_bm25_indices
    ]


    # ======================================
    # COMBINE VECTOR + BM25
    # ======================================

    combined = {}

    for chunk_id, chunk in zip(
        vector_ids,
        vector_chunks
    ):

        combined[chunk_id] = chunk


    for chunk_id, chunk in zip(
        bm25_ids,
        bm25_chunks
    ):

        combined[chunk_id] = chunk


    combined_ids = list(
        combined.keys()
    )

    combined_chunks = list(
        combined.values()
    )


    # ======================================
    # HYBRID → RERANKER
    # ======================================

    reranked_hybrid = rerank(
        question,
        combined_chunks
    )


    hybrid_ranked_ids = []

    for score, chunk in reranked_hybrid:

        for chunk_id, original_chunk in zip(
            combined_ids,
            combined_chunks
        ):

            if chunk == original_chunk:

                hybrid_ranked_ids.append(
                    chunk_id
                )

                break


    # ======================================
    # HYBRID HIT@1
    # ======================================

    if (
        len(hybrid_ranked_ids) > 0
        and hybrid_ranked_ids[0] == expected_chunk_id
    ):

        hybrid_hit1 += 1

        print("Hybrid Search Hit@1: ✅")

    else:

        print("Hybrid Search Hit@1: ❌")


# ==========================================
# FINAL RESULTS
# ==========================================

total = len(evaluation_questions)

print("\n")
print("==========================================")
print("HYBRID SEARCH EVALUATION")
print("==========================================")

print(
    "\nCurrent Vector + Reranker Hit@1:",
    f"{(vector_hit1 / total) * 100:.1f}%"
)

print(
    "Hybrid + Reranker Hit@1:",
    f"{(hybrid_hit1 / total) * 100:.1f}%"
)