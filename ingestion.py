import os
import re

import chromadb

from pypdf import PdfReader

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
# 3. Function to process one PDF
# --------------------------------------------------

def ingest_pdf(pdf_path):

    print("\nProcessing:", pdf_path)

    reader = PdfReader(pdf_path)

    chunks = []
    metadata = []

    chunk_id = 0

    # --------------------------------------------------
    # Process every page
    # --------------------------------------------------

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text()

        if not text:
            continue

        # --------------------------------------------------
        # Detect sections
        # --------------------------------------------------

        sections = re.split(
            r'(?=\d+\.\s)',
            text
        )

        # --------------------------------------------------
        # Process each section
        # --------------------------------------------------

        for section in sections:

            section = section.strip()

            if not section:
                continue

            section_title = section.split("\n")[0]

            chunk_size = 500

            # --------------------------------------------------
            # Section fits inside one chunk
            # --------------------------------------------------

            if len(section) <= chunk_size:

                chunks.append(section)

                metadata.append({
                    "source": pdf_path,
                    "section": section_title,
                    "page": page_number,
                    "chunk_id": chunk_id
                })

                chunk_id += 1

            # --------------------------------------------------
            # Large section
            # --------------------------------------------------

            else:

                sentences = re.split(
                    r'(?<=[.!?])\s+',
                    section
                )

                current_chunk = []

                current_length = 0

                overlap_sentences = 1

                for sentence in sentences:

                    if (
                        current_length
                        + len(sentence)
                        <= chunk_size
                    ):

                        current_chunk.append(
                            sentence
                        )

                        current_length += len(
                            sentence
                        )

                    else:

                        if current_chunk:

                            chunks.append(
                                " ".join(
                                    current_chunk
                                )
                            )

                            metadata.append({
                                "source": pdf_path,
                                "section": section_title,
                                "page": page_number,
                                "chunk_id": chunk_id
                            })

                            chunk_id += 1

                        # Keep one sentence overlap

                        current_chunk = current_chunk[
                            -overlap_sentences:
                        ]

                        current_length = sum(
                            len(s)
                            for s in current_chunk
                        )

                        current_chunk.append(
                            sentence
                        )

                        current_length += len(
                            sentence
                        )

                # Save final chunk

                if current_chunk:

                    chunks.append(
                        " ".join(
                            current_chunk
                        )
                    )

                    metadata.append({
                        "source": pdf_path,
                        "section": section_title,
                        "page": page_number,
                        "chunk_id": chunk_id
                    })

                    chunk_id += 1


    # --------------------------------------------------
    # Check whether chunks were created
    # --------------------------------------------------

    if not chunks:

        print(
            "No text could be extracted from this PDF."
        )

        return 0


    # --------------------------------------------------
    # Create embeddings
    # --------------------------------------------------

    embeddings = model.encode(chunks)


    print(
        "Number of chunks:",
        len(chunks)
    )

    print(
        "Embedding dimension:",
        len(embeddings[0])
    )


    # --------------------------------------------------
    # Store in ChromaDB
    # --------------------------------------------------

    collection.upsert(

         ids=[
        f"{os.path.basename(pdf_path)}_{i}"
        for i in range(len(chunks))
    ],

        documents=chunks,

        embeddings=embeddings.tolist(),

        metadatas=metadata
    )


    print(
        "PDF successfully stored in ChromaDB."
    )

    return len(chunks)