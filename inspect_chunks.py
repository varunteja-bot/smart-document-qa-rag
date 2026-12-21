import chromadb

chroma_client = chromadb.PersistentClient(path="chroma_db")

collection = chroma_client.get_collection("documents")

results = collection.get(
    include=["documents", "metadatas"]
)

for i in range(len(results["ids"])):

    print("\n" + "=" * 80)

    print("ID:", results["ids"][i])

    metadata = results["metadatas"][i]

    print("Document:", metadata.get("document_id"))
    print("Section:", metadata.get("section"))
    print("Page:", metadata.get("page"))

    print("\nTEXT:")
    print(results["documents"][i])