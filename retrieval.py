import chromadb

from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Load embedding model
# --------------------------------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# --------------------------------------------------
# 2. Connect to ChromaDB
# --------------------------------------------------

chroma_client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="documents"
)


# --------------------------------------------------
# 3. Retrieve relevant chunks
# --------------------------------------------------

def retrieve(query, n_results=3, distance_threshold=1.5):

    # --------------------------------------------------
    # Convert question into embedding
    # --------------------------------------------------

    query_embedding = model.encode(query)


    # --------------------------------------------------
    # Search ChromaDB
    # --------------------------------------------------

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=n_results
    )


    # --------------------------------------------------
    # Storage for accepted results
    # --------------------------------------------------

    retrieved_chunks = []
    retrieved_metadata = []
    retrieved_distances = []


    # --------------------------------------------------
    # Apply distance threshold
    # --------------------------------------------------

    for i in range(
        len(results["documents"][0])
    ):

        distance = results["distances"][0][i]


        if distance <= distance_threshold:

            retrieved_chunks.append(
                results["documents"][0][i]
            )

            retrieved_metadata.append(
                results["metadatas"][0][i]
            )

            retrieved_distances.append(
                distance
            )


    # --------------------------------------------------
    # Return retrieved information
    # --------------------------------------------------

    return (
        retrieved_chunks,
        retrieved_metadata,
        retrieved_distances
    )