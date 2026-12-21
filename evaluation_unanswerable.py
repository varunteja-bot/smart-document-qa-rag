import chromadb

from sentence_transformers import SentenceTransformer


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
# QUESTIONS THAT SHOULD NOT BE ANSWERABLE
# ==========================================

unanswerable_questions = [

    "Who is the CEO of TechNova Solutions?",

    "What is the annual revenue of TechNova Solutions?",

    "Where is TechNova Solutions headquarters located?",

    "How many employees does TechNova Solutions have?",

    "What programming language does the CEO of TechNova Solutions use?"
]


# ==========================================
# EVALUATE EACH QUESTION
# ==========================================

for question in unanswerable_questions:

    print("\n===================================")
    print("Question:", question)
    print("===================================")


    # ======================================
    # CREATE QUERY EMBEDDING
    # ======================================

    query_embedding = model.encode(
        question
    )


    # ======================================
    # RETRIEVE TOP 5 CHUNKS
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
    # SHOW RETRIEVED RESULTS
    # ======================================

    for rank, (distance, chunk) in enumerate(
        zip(distances, retrieved_chunks),
        start=1
    ):

        print("\nRank:", rank)

        print(
            "Distance:",
            round(distance, 4)
        )

        print(
            "Threshold:",
            DISTANCE_THRESHOLD
        )

        if distance <= DISTANCE_THRESHOLD:

            print(
                "Status: ⚠️ PASSES THRESHOLD"
            )

        else:

            print(
                "Status: ✅ REJECTED BY THRESHOLD"
            )


    # ======================================
    # CHECK WHETHER ANY RESULT PASSES
    # THE THRESHOLD
    # ======================================

    relevant_results = [

        distance

        for distance in distances

        if distance <= DISTANCE_THRESHOLD

    ]


    if len(relevant_results) == 0:

        print(
            "\nFINAL RESULT: ✅ Correctly rejected"
        )

        print(
            "No retrieved chunk passed the threshold."
        )

    else:

        print(
            "\nFINAL RESULT: ⚠️ Relevant candidates found"
        )

        print(
            "Number of candidates:",
            len(relevant_results)
        )