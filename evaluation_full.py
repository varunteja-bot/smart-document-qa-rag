import chromadb

from sentence_transformers import SentenceTransformer

from reranker import rerank

from llm import generate_answer


# ==========================================================
# LOAD EMBEDDING MODEL
# ==========================================================

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================================
# CONNECT TO CHROMADB
# ==========================================================

chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents"
)


# ==========================================================
# CONFIGURATION
# ==========================================================

DISTANCE_THRESHOLD = 1.5

TOP_K = 5

FINAL_K = 3


# ==========================================================
# ANSWERABLE QUESTIONS
# ==========================================================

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


# ==========================================================
# UNANSWERABLE QUESTIONS
# ==========================================================

unanswerable_questions = [

    "Who is the CEO of TechNova Solutions?",

    "What is the annual revenue of TechNova Solutions?",

    "Where is TechNova Solutions headquarters located?",

    "How many employees does TechNova Solutions have?",

    "What programming language does the CEO of TechNova Solutions use?"

]


# ==========================================================
# HELPER FUNCTION
# ==========================================================

def retrieve(question):

    query_embedding = model.encode(
        question
    )

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=TOP_K
    )

    return (
        results["documents"][0],
        results["distances"][0]
    )


# ==========================================================
# HELPER FUNCTION:
# CHECK EXPECTED INFORMATION
# ==========================================================

def contains_expected_information(
    chunks,
    keyword
):

    for chunk in chunks:

        if keyword.lower() in chunk.lower():

            return True

    return False


# ==========================================================
# PART 1:
# RETRIEVAL + RERANKER EVALUATION
# ==========================================================

print("\n")
print("==========================================================")
print("PART 1 - RETRIEVAL EVALUATION")
print("==========================================================")


chroma_hit1 = 0
chroma_hit3 = 0
chroma_hit5 = 0

reranker_hit1 = 0
reranker_hit3 = 0
reranker_hit5 = 0


for item in answerable_questions:

    question = item["question"]

    expected_keyword = item["expected_keyword"]


    chunks, distances = retrieve(
        question
    )


    # ------------------------------------------------------
    # CHROMADB RESULTS
    # ------------------------------------------------------

    chromadb_chunks = chunks


    chroma_1 = contains_expected_information(
        chromadb_chunks[:1],
        expected_keyword
    )

    chroma_3 = contains_expected_information(
        chromadb_chunks[:3],
        expected_keyword
    )

    chroma_5 = contains_expected_information(
        chromadb_chunks[:5],
        expected_keyword
    )


    # ------------------------------------------------------
    # RERANK RESULTS
    # ------------------------------------------------------

    ranked_results = rerank(
        question,
        chunks
    )


    ranked_chunks = [
        chunk
        for score, chunk in ranked_results
    ]


    rerank_1 = contains_expected_information(
        ranked_chunks[:1],
        expected_keyword
    )

    rerank_3 = contains_expected_information(
        ranked_chunks[:3],
        expected_keyword
    )

    rerank_5 = contains_expected_information(
        ranked_chunks[:5],
        expected_keyword
    )


    # ------------------------------------------------------
    # UPDATE COUNTERS
    # ------------------------------------------------------

    if chroma_1:
        chroma_hit1 += 1

    if chroma_3:
        chroma_hit3 += 1

    if chroma_5:
        chroma_hit5 += 1


    if rerank_1:
        reranker_hit1 += 1

    if rerank_3:
        reranker_hit3 += 1

    if rerank_5:
        reranker_hit5 += 1


# ==========================================================
# RETRIEVAL SUMMARY
# ==========================================================

total_answerable = len(
    answerable_questions
)


print("\nRetrieval Results:")

print(
    "\nMetric        ChromaDB      Reranker"
)

print(
    "Hit@1         ",
    f"{chroma_hit1 / total_answerable * 100:.1f}%",
    "       ",
    f"{reranker_hit1 / total_answerable * 100:.1f}%"
)

print(
    "Hit@3         ",
    f"{chroma_hit3 / total_answerable * 100:.1f}%",
    "       ",
    f"{reranker_hit3 / total_answerable * 100:.1f}%"
)

print(
    "Hit@5         ",
    f"{chroma_hit5 / total_answerable * 100:.1f}%",
    "       ",
    f"{reranker_hit5 / total_answerable * 100:.1f}%"
)


# ==========================================================
# PART 2:
# THRESHOLD EVALUATION
# ==========================================================

print("\n")
print("==========================================================")
print("PART 2 - THRESHOLD EVALUATION")
print("==========================================================")


answerable_accepted = 0


for item in answerable_questions:

    question = item["question"]

    expected_keyword = item["expected_keyword"]


    chunks, distances = retrieve(
        question
    )


    found_distance = None


    for chunk, distance in zip(
        chunks,
        distances
    ):

        if expected_keyword.lower() in chunk.lower():

            found_distance = distance

            break


    if (
        found_distance is not None
        and found_distance <= DISTANCE_THRESHOLD
    ):

        answerable_accepted += 1


answerable_acceptance_rate = (
    answerable_accepted
    / len(answerable_questions)
) * 100


print(
    "\nAnswerable questions accepted:",
    f"{answerable_acceptance_rate:.1f}%"
)


# ==========================================================
# UNANSWERABLE THRESHOLD TEST
# ==========================================================

unanswerable_rejected = 0


for question in unanswerable_questions:

    chunks, distances = retrieve(
        question
    )


    closest_distance = distances[0]


    if closest_distance > DISTANCE_THRESHOLD:

        unanswerable_rejected += 1


unanswerable_rejection_rate = (
    unanswerable_rejected
    / len(unanswerable_questions)
) * 100


print(
    "Unanswerable questions rejected:",
    f"{unanswerable_rejection_rate:.1f}%"
)


# ==========================================================
# PART 3:
# FULL PIPELINE GROUNDING TEST
# ==========================================================

print("\n")
print("==========================================================")
print("PART 3 - FULL PIPELINE GROUNDING")
print("==========================================================")


grounding_success = 0


for question in unanswerable_questions:

    chunks, distances = retrieve(
        question
    )


    # ------------------------------------------------------
    # APPLY THRESHOLD
    # ------------------------------------------------------

    filtered_chunks = []


    for chunk, distance in zip(
        chunks,
        distances
    ):

        if distance <= DISTANCE_THRESHOLD:

            filtered_chunks.append(
                chunk
            )


    # ------------------------------------------------------
    # IF NOTHING PASSES
    # ------------------------------------------------------

    if len(filtered_chunks) == 0:

        grounding_success += 1

        print(
            "\nQuestion:",
            question
        )

        print(
            "Result: ✅ Correctly rejected by threshold"
        )

        continue


    # ------------------------------------------------------
    # RERANK
    # ------------------------------------------------------

    ranked_results = rerank(
        question,
        filtered_chunks
    )


    final_results = ranked_results[
        :FINAL_K
    ]


    # ------------------------------------------------------
    # BUILD CONTEXT
    # ------------------------------------------------------

    context = ""


    for score, chunk in final_results:

        context += chunk

        context += "\n\n"


    # ------------------------------------------------------
    # GEMINI
    # ------------------------------------------------------

    answer = generate_answer(
        question,
        context,
        []
    )


    # ------------------------------------------------------
    # CHECK GROUNDED RESPONSE
    # ------------------------------------------------------

    refusal_phrase = (
        "I couldn't find this information "
        "in the uploaded documents."
    )


    if refusal_phrase.lower() in answer.lower():

        grounding_success += 1

        status = "✅ Correctly refused"

    else:

        status = "❌ Unsupported answer"


    print(
        "\nQuestion:",
        question
    )

    print(
        "Result:",
        status
    )

    print(
        "Answer:",
        answer
    )


# ==========================================================
# GROUNDING SUMMARY
# ==========================================================

grounding_rate = (
    grounding_success
    / len(unanswerable_questions)
) * 100


print("\n")
print("==========================================================")
print("FINAL EVALUATION SUMMARY")
print("==========================================================")


print(
    "\nAnswerable questions:",
    len(answerable_questions)
)

print(
    "Unanswerable questions:",
    len(unanswerable_questions)
)


print("\nRetrieval:")

print(
    "ChromaDB Hit@1:",
    f"{chroma_hit1 / total_answerable * 100:.1f}%"
)

print(
    "Reranker Hit@1:",
    f"{reranker_hit1 / total_answerable * 100:.1f}%"
)

print(
    "ChromaDB Hit@3:",
    f"{chroma_hit3 / total_answerable * 100:.1f}%"
)

print(
    "Reranker Hit@3:",
    f"{reranker_hit3 / total_answerable * 100:.1f}%"
)

print(
    "ChromaDB Hit@5:",
    f"{chroma_hit5 / total_answerable * 100:.1f}%"
)

print(
    "Reranker Hit@5:",
    f"{reranker_hit5 / total_answerable * 100:.1f}%"
)


print("\nThreshold:")

print(
    "Answerable accepted:",
    f"{answerable_acceptance_rate:.1f}%"
)

print(
    "Unanswerable rejected:",
    f"{unanswerable_rejection_rate:.1f}%"
)


print("\nGrounding:")

print(
    "Unsupported questions correctly handled:",
    f"{grounding_rate:.1f}%"
)


print("\n==========================================================")
print("EVALUATION COMPLETE")
print("==========================================================")