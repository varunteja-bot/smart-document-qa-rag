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
# THRESHOLDS WE WANT TO TEST
# ==========================================

thresholds = [
    1.2,
    1.3,
    1.4,
    1.5,
    1.6,
    1.7
]


# ==========================================
# ANSWERABLE QUESTIONS
#
# These questions have answers
# inside our documents.
# ==========================================

answerable_questions = [

    {
        "question": "What is the minimum CGPA required for campus placement?",
        "expected_keyword": "Placement Eligibility"
    },

    {
        "question": "What topics are included in the technical interview?",
        "expected_keyword": "Technical Interview Preparation"
    },

    {
        "question": "What problem does RAG solve?",
        "expected_keyword": "RAG Project Requirements"
    },

    {
        "question": "What stages are included in a RAG application?",
        "expected_keyword": "RAG Project Requirements"
    },

    {
        "question": "What features should a RAG application have?",
        "expected_keyword": "Recommended RAG Project Features"
    },

    {
        "question": "What is the purpose of PDF upload?",
        "expected_keyword": "Recommended RAG Project Features"
    },

    {
        "question": "What problem can be asked in a RAG interview?",
        "expected_keyword": "Sample Interview Questions"
    },

    {
        "question": "What is the interview process at TechNova Solutions?",
        "expected_keyword": "Sample Company Information"
    },

    {
        "question": "How long is the TechNova Solutions internship?",
        "expected_keyword": "Sample Company Information"
    },

    {
        "question": "What are the stages of the TechNova Solutions selection process?",
        "expected_keyword": "Sample Company Information"
    }

]


# ==========================================
# UNANSWERABLE QUESTIONS
#
# These questions should NOT have answers
# inside our documents.
# ==========================================

unanswerable_questions = [

    "Who is the CEO of TechNova Solutions?",

    "What is the annual revenue of TechNova Solutions?",

    "Where is TechNova Solutions headquarters located?",

    "How many employees does TechNova Solutions have?",

    "What programming language does the CEO of TechNova Solutions use?"

]


# ==========================================
# FUNCTION:
# GET TOP 5 RETRIEVAL RESULTS
# ==========================================

def retrieve(question):

    query_embedding = model.encode(
        question
    )

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=5
    )

    return (
        results["documents"][0],
        results["distances"][0]
    )


# ==========================================
# FUNCTION:
# FIND DISTANCE OF CORRECT CHUNK
# ==========================================

def get_relevant_distance(
    chunks,
    distances,
    expected_keyword
):

    for chunk, distance in zip(
        chunks,
        distances
    ):

        if expected_keyword.lower() in chunk.lower():

            return distance

    return None


# ==========================================
# PRE-CALCULATE ANSWERABLE QUESTIONS
# ==========================================

answerable_results = []

for item in answerable_questions:

    chunks, distances = retrieve(
        item["question"]
    )

    relevant_distance = get_relevant_distance(
        chunks,
        distances,
        item["expected_keyword"]
    )

    answerable_results.append(
        relevant_distance
    )


# ==========================================
# PRE-CALCULATE UNANSWERABLE QUESTIONS
# ==========================================

unanswerable_results = []

for question in unanswerable_questions:

    chunks, distances = retrieve(
        question
    )

    unanswerable_results.append(
        distances
    )


# ==========================================
# PRINT RELEVANT DISTANCES
# ==========================================

print("\n===================================")
print("ANSWERABLE QUESTION DISTANCES")
print("===================================")

for item, distance in zip(
    answerable_questions,
    answerable_results
):

    print(
        "\nQuestion:",
        item["question"]
    )

    print(
        "Relevant chunk distance:",
        distance
    )


print("\n===================================")
print("UNANSWERABLE QUESTION DISTANCES")
print("===================================")

for question, distances in zip(
    unanswerable_questions,
    unanswerable_results
):

    print(
        "\nQuestion:",
        question
    )

    print(
        "Top distance:",
        distances[0]
    )


# ==========================================
# TEST EACH THRESHOLD
# ==========================================

print("\n")
print("===================================")
print("THRESHOLD CALIBRATION")
print("===================================")


for threshold in thresholds:

    answerable_correct = 0
    unanswerable_correct = 0


    # ======================================
    # ANSWERABLE QUESTIONS
    # ======================================

    for distance in answerable_results:

        if distance is not None:

            if distance <= threshold:

                answerable_correct += 1


    # ======================================
    # UNANSWERABLE QUESTIONS
    # ======================================

    for distances in unanswerable_results:

        # If the closest chunk is still
        # above the threshold, reject it.

        if distances[0] > threshold:

            unanswerable_correct += 1


    # ======================================
    # CALCULATE PERCENTAGES
    # ======================================

    answerable_accuracy = (
        answerable_correct
        / len(answerable_questions)
    ) * 100


    unanswerable_accuracy = (
        unanswerable_correct
        / len(unanswerable_questions)
    ) * 100


    overall_accuracy = (
        (
            answerable_correct
            + unanswerable_correct
        )
        /
        (
            len(answerable_questions)
            + len(unanswerable_questions)
        )
    ) * 100


    # ======================================
    # PRINT RESULTS
    # ======================================

    print(
        f"\nThreshold: {threshold}"
    )

    print(
        "Answerable accepted:",
        f"{answerable_accuracy:.1f}%"
    )

    print(
        "Unanswerable rejected:",
        f"{unanswerable_accuracy:.1f}%"
    )

    print(
        "Overall:",
        f"{overall_accuracy:.1f}%"
    )