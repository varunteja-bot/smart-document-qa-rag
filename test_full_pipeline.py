import chromadb

from sentence_transformers import SentenceTransformer

from reranker import rerank

from llm import generate_answer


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
# DISTANCE THRESHOLD
# ==========================================

DISTANCE_THRESHOLD = 1.5


# ==========================================
# UNANSWERABLE QUESTIONS
# ==========================================

questions = [

    "Who is the CEO of TechNova Solutions?",

    "What is the annual revenue of TechNova Solutions?",

    "Where is TechNova Solutions headquarters located?",

    "How many employees does TechNova Solutions have?",

    "What programming language does the CEO of TechNova Solutions use?"

]


# ==========================================
# TEST EACH QUESTION
# ==========================================

for question in questions:

    print("\n")
    print("===================================")
    print("QUESTION")
    print("===================================")

    print(question)


    # ======================================
    # CREATE QUERY EMBEDDING
    # ======================================

    query_embedding = model.encode(
        question
    )


    # ======================================
    # CHROMADB RETRIEVAL
    # ======================================

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=5
    )


    retrieved_chunks = (
        results["documents"][0]
    )

    distances = (
        results["distances"][0]
    )


    # ======================================
    # APPLY DISTANCE THRESHOLD
    # ======================================

    filtered_chunks = []

    filtered_distances = []

    for chunk, distance in zip(
        retrieved_chunks,
        distances
    ):

        if distance <= DISTANCE_THRESHOLD:

            filtered_chunks.append(
                chunk
            )

            filtered_distances.append(
                distance
            )


    print("\nRetrieved chunks:", len(retrieved_chunks))

    print(
        "Chunks passing threshold:",
        len(filtered_chunks)
    )


    # ======================================
    # IF NOTHING PASSES THRESHOLD
    # ======================================

    if len(filtered_chunks) == 0:

        print("\nFINAL RESULT:")

        print(
            "I couldn't find this information "
            "in the uploaded documents."
        )

        continue


    # ======================================
    # RERANK FILTERED CHUNKS
    # ======================================

    ranked_results = rerank(
        question,
        filtered_chunks
    )


    # ======================================
    # KEEP TOP 3
    # ======================================

    final_results = ranked_results[:3]


    # ======================================
    # BUILD CONTEXT
    # ======================================

    context = ""

    for score, chunk in final_results:

        context += chunk
        context += "\n\n"


    # ======================================
    # GENERATE GROUNDED ANSWER
    # ======================================

    answer = generate_answer(
        question,
        context,
        []
    )


    # ======================================
    # PRINT RESULTS
    # ======================================

    print("\nTop reranked chunks:")

    for rank, (score, chunk) in enumerate(
        final_results,
        start=1
    ):

        print("\nRank:", rank)

        print(
            "Reranker Score:",
            score
        )

        print(
            "Chunk:",
            chunk
        )


    print("\nFINAL ANSWER:")

    print(answer)