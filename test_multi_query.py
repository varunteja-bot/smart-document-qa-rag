import chromadb

from sentence_transformers import SentenceTransformer

from llm import client

from reranker import rerank


# ------------------------------------------
# Load embedding model
# ------------------------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ------------------------------------------
# Connect to ChromaDB
# ------------------------------------------

chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents"
)


# ------------------------------------------
# Generate multiple queries
# ------------------------------------------

def generate_multi_queries(question):

    prompt = f"""
Generate 3 different search queries for retrieving
relevant information from a document.

The queries should:
- represent the same information need
- use different wording
- remain focused on the original question
- not answer the question

Original question:
{question}

Return exactly 3 queries, one per line.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    queries = []

    for line in response.text.splitlines():

        line = line.strip()

        if line:

            queries.append(line)

    return queries[:3]


# ------------------------------------------
# Retrieve chunks
# ------------------------------------------

def retrieve_chunks(query):

    query_embedding = model.encode(query)

    results = collection.query(

        query_embeddings=[
            query_embedding.tolist()
        ],

        n_results=5
    )

    chunks = results["documents"][0]

    return chunks


# ------------------------------------------
# Evaluation questions
# ------------------------------------------

evaluation_questions = [

    {
        "question": "What is the minimum CGPA required for campus placement?",
        "keyword": "7.0"
    },

    {
        "question": "What topics are included in the technical interview?",
        "keyword": "Data Structures and Algorithms"
    },

    {
        "question": "What problem does RAG solve?",
        "keyword": "Retrieval-Augmented Generation"
    },

    {
        "question": "What are the main stages of a RAG system?",
        "keyword": "document ingestion"
    },

    {
        "question": "What features should a basic RAG project contain?",
        "keyword": "PDF Upload"
    },

    {
        "question": "What is the purpose of PDF upload?",
        "keyword": "documents"
    },

    {
        "question": "What RAG problem can occur when retrieved context is irrelevant?",
        "keyword": "hallucinations"
    },

    {
        "question": "What is discussed in the technical interview at TechNova Solutions?",
        "keyword": "technical interview"
    },

    {
        "question": "How long is the TechNova Solutions internship?",
        "keyword": "six-month"
    },

    {
        "question": "What are the selection stages at TechNova Solutions?",
        "keyword": "online coding assessment"
    }

]


# ------------------------------------------
# Counters
# ------------------------------------------

hit_at_1 = 0
hit_at_3 = 0
hit_at_5 = 0


# ------------------------------------------
# Run evaluation
# ------------------------------------------

for number, item in enumerate(
    evaluation_questions,
    1
):

    question = item["question"]

    keyword = item["keyword"]


    print("\n" + "=" * 70)

    print(
        f"Question {number}: {question}"
    )


    # --------------------------------------
    # Generate 3 queries
    # --------------------------------------

    queries = generate_multi_queries(
        question
    )


    print("\nGenerated queries:")

    for query in queries:

        print(
            f"- {query}"
        )


    # --------------------------------------
    # Retrieve from all queries
    # --------------------------------------

    all_chunks = []


    for query in queries:

        chunks = retrieve_chunks(
            query
        )

        all_chunks.extend(
            chunks
        )


    # --------------------------------------
    # Remove duplicates
    # --------------------------------------

    unique_chunks = list(
        dict.fromkeys(
            all_chunks
        )
    )


    print(
        f"\nUnique candidates: "
        f"{len(unique_chunks)}"
    )


    # --------------------------------------
    # Rerank
    # --------------------------------------

    ranked_results = rerank(
        question,
        unique_chunks
    )


    # --------------------------------------
    # Check Hit@K
    # --------------------------------------

    ranked_chunks = [

        chunk

        for score, chunk
        in ranked_results[:5]

    ]


    correct_rank = None


    for rank, chunk in enumerate(
        ranked_chunks,
        1
    ):

        if keyword.lower() in chunk.lower():

            correct_rank = rank

            break


    # --------------------------------------
    # Print result
    # --------------------------------------

    if correct_rank is not None:

        print(
            f"\nCorrect chunk rank: "
            f"{correct_rank}"
        )

    else:

        print(
            "\nCorrect chunk not found "
            "in top 5."
        )


    # --------------------------------------
    # Calculate Hit@K
    # --------------------------------------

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


# ------------------------------------------
# Final results
# ------------------------------------------

total = len(
    evaluation_questions
)


print("\n" + "=" * 70)

print("MULTI-QUERY EVALUATION")

print("=" * 70)


print(
    f"\nTotal Questions: {total}"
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


print("\nComparison with current baseline:")

print(
    "Current Reranker Hit@1: 90.0%"
)

print(
    f"Multi-Query Hit@1: "
    f"{(hit_at_1 / total) * 100:.1f}%"
)