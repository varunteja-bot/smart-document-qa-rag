import os

import re



import streamlit as st

import chromadb





from pypdf import PdfReader

from sentence_transformers import SentenceTransformer



from llm import generate_answer, rewrite_query

from reranker import rerank





# ==================================================

# 1. PAGE CONFIGURATION

# ==================================================



st.set_page_config(

    page_title="Smart Document Q&A",

    page_icon="📚",

    layout="centered"

)





# ==================================================

# 2. TITLE

# ==================================================



st.title("📚 Smart Document Q&A")



st.write(

    "Ask questions about the documents stored in the RAG system."

)





# ==================================================

# 3. SESSION STATE

# ==================================================



if "chat_history" not in st.session_state:

    st.session_state.chat_history = []



if "deleted_documents" not in st.session_state:

    st.session_state.deleted_documents = set()





# ==================================================

# 4. LOAD EMBEDDING MODEL

# ==================================================



@st.cache_resource

def load_embedding_model():



    return SentenceTransformer(

        "all-MiniLM-L6-v2"

    )





model = load_embedding_model()





# ==================================================

# 5. CONNECT TO CHROMADB

# ==================================================



chroma_client = chromadb.PersistentClient(

    path="chroma_db"

)

collection = chroma_client.get_or_create_collection(

    name="documents"

)





# ==================================================

# 6. PDF PROCESSING FUNCTION

# ==================================================



def process_pdf(uploaded_file):

    os.makedirs("data", exist_ok=True)

    pdf_path = os.path.join("data", uploaded_file.name)

    with open(pdf_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    reader = PdfReader(pdf_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    full_text = "\n".join(page["text"] for page in pages)

    numbered_sections = re.split(r'(?=\d+\.\s)', full_text)

    if len(numbered_sections) > 1:
        sections = numbered_sections
    else:
        sections = [full_text]

    chunks = []
    metadata = []
    chunk_size = 500

    full_position = 0

    for section in sections:
        section = section.strip()

        if not section:
            continue

        section_title = section.split("\n")[0]

        section_start = full_text.find(section, full_position)
        section_end = section_start + len(section)
        full_position = section_end

        section_pages = []
        page_position = 0

        for page in pages:
            page_start = page_position
            page_end = page_start + len(page["text"])

            if section_start < page_end and section_end > page_start:
                section_pages.append(page["page"])

            page_position = page_end + 1

        page_number = section_pages[0] if section_pages else 1

        if len(section) <= chunk_size:
            chunks.append(section)
            metadata.append({
                "document_id": uploaded_file.name,
                "source": pdf_path,
                "section": section_title,
                "page": page_number
            })

        else:
            sentences = re.split(r'(?<=[.!?])\s+', section)
            current_chunk = []
            current_length = 0
            overlap_sentences = 1

            for sentence in sentences:
                if current_length + len(sentence) <= chunk_size:
                    current_chunk.append(sentence)
                    current_length += len(sentence)
                else:
                    if current_chunk:
                        chunks.append(" ".join(current_chunk))
                        metadata.append({
                            "document_id": uploaded_file.name,
                            "source": pdf_path,
                            "section": section_title,
                            "page": page_number
                        })

                    current_chunk = current_chunk[-overlap_sentences:]
                    current_length = sum(len(s) for s in current_chunk)
                    current_chunk.append(sentence)
                    current_length += len(sentence)

            if current_chunk:
                chunks.append(" ".join(current_chunk))
                metadata.append({
                    "document_id": uploaded_file.name,
                    "source": pdf_path,
                    "section": section_title,
                    "page": page_number
                })

    if not chunks:
        return 0

    embeddings = model.encode(chunks)

    ids = [
        f"{uploaded_file.name}_{i}"
        for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadata
    )

    return len(chunks)


# ==================================================

# 7. PDF UPLOAD

# ==================================================



uploaded_files = st.file_uploader(

    "📤 Upload PDFs",

    type=["pdf"],

    accept_multiple_files=True

)





# ==================================================

# 8. REMOVE DELETED DOCUMENTS FROM MEMORY

# ==================================================



current_upload_names = set()



if uploaded_files:



    current_upload_names = {

        uploaded_file.name

        for uploaded_file in uploaded_files

    }





for document in list(

    st.session_state.deleted_documents

):



    if document not in current_upload_names:



        st.session_state.deleted_documents.remove(

            document

        )





# ==================================================

# 9. PROCESS UPLOADED PDFs

# ==================================================



if uploaded_files:



    for uploaded_file in uploaded_files:



        document_name = uploaded_file.name



        # ------------------------------------------

        # If user just deleted this document,

        # don't automatically add it back.

        # ------------------------------------------



        if (

            document_name

            in st.session_state.deleted_documents

        ):



            continue



        # ------------------------------------------

        # Check ChromaDB

        # ------------------------------------------



        existing_document = collection.get(

            where={

                "document_id": document_name

            }

        )



        # ------------------------------------------

        # If already stored, don't process again.

        # ------------------------------------------



        if existing_document["ids"]:



            continue



        # ------------------------------------------

        # New document

        # ------------------------------------------



        with st.spinner(

            f"Processing {document_name}..."

        ):



            number_of_chunks = process_pdf(

                uploaded_file

            )



        st.success(

            f"✅ {document_name} "

            f"processed successfully!"

        )



        st.info(

            f"🗂️ {number_of_chunks} "

            f"chunks stored in ChromaDB."

        )





# ==================================================

# 10. DISPLAY UPLOADED DOCUMENTS

# ==================================================



st.header(

    "📚 Uploaded Documents"

)



all_data = collection.get()



documents = set()



for metadata in all_data["metadatas"]:



    if (

        metadata

        and "document_id" in metadata

    ):



        documents.add(

            metadata["document_id"]

        )





if documents:



    for document in sorted(

        documents

    ):



        col1, col2 = st.columns(

            [4, 1]

        )



        with col1:



            st.write(

                f"📄 {document}"

            )



        with col2:



            if st.button(

                "🗑️ Delete",

                key=f"delete_{document}"

            ):



                # ----------------------------------

                # Find only this document's chunks

                # ----------------------------------



                document_data = collection.get(

                    where={

                        "document_id": document

                    }

                )



                chunk_ids = (

                    document_data["ids"]

                )



                # ----------------------------------

                # Delete only these chunks

                # ----------------------------------



                if chunk_ids:



                    collection.delete(

                        ids=chunk_ids

                    )



                # ----------------------------------

                # Delete local PDF

                # ----------------------------------



                pdf_path = os.path.join(

                    "data",

                    document

                )



                if os.path.exists(

                    pdf_path

                ):



                    os.remove(

                        pdf_path

                    )



                # ----------------------------------

                # Remember that the user deleted it

                # ----------------------------------



                st.session_state.deleted_documents.add(

                    document

                )



                st.success(

                    f"Deleted {document}"

                )



                st.rerun()



else:



    st.write(

        "No documents uploaded yet."

    )





# ==================================================
# 11. DOCUMENT SELECTOR
# ==================================================

if documents:

    selected_document = st.selectbox(
        "📄 Select document to search",
        sorted(documents)
    )

else:

    selected_document = None


# ==================================================

# 12. QUESTION INPUT

# ==================================================



st.header(

    "Ask a question:"

)



query = st.text_input(

    "Enter your question"

)





# ==================================================

# 13. ASK BUTTON

# ==================================================



if st.button("Ask"):



    if selected_document is None:

        st.warning(
            "Please upload and select a document first."
        )



    elif not query.strip():



        st.warning(

            "Please enter a question."

        )



    else:



        # ==========================================

        # REWRITE QUERY

        # ==========================================



        rewritten_query = rewrite_query(

            query,

            st.session_state.chat_history

        )



        # ==========================================

        # CREATE QUERY EMBEDDING

        # ==========================================



        query_embedding = model.encode(

            rewritten_query

        )



        # ==========================================

        # SEARCH CHROMADB

        # ==========================================



        results = collection.query(



            query_embeddings=[

                query_embedding.tolist()

            ],



            # Retrieve 5 candidates
            # only from the selected document
            # for reranking
            n_results=5,

            where={
                "document_id": selected_document
            }



        )



        # ==========================================

        # EXTRACT RESULTS

        # ==========================================



        retrieved_chunks = (

            results["documents"][0]

        )



        retrieved_metadata = (

            results["metadatas"][0]

        )



        retrieved_distances = (

            results["distances"][0]

        )



        # ==========================================

        # DISTANCE THRESHOLD

        # ==========================================



        distance_threshold = 1.5



        filtered_results = []



        for i in range(

            len(retrieved_chunks)

        ):



            distance = (

                retrieved_distances[i]

            )



            if (

                distance

                <= distance_threshold

            ):



                filtered_results.append({



                    "chunk":

                        retrieved_chunks[i],



                    "metadata":

                        retrieved_metadata[i],



                    "distance":

                        distance



                })



        # ==========================================

        # NO RELEVANT INFORMATION

        # ==========================================



        if not filtered_results:



            st.warning(

                "No relevant information "

                "found in the documents."

            )



        else:



            # ======================================

            # PREPARE CHUNKS FOR RERANKING

            # ======================================



            chunks_for_reranking = [

                result["chunk"]

                for result in filtered_results

            ]



            # ======================================

            # RERANK

            # ======================================



            ranked_results = rerank(

                rewritten_query,

                chunks_for_reranking

            )



            # ======================================

            # KEEP BEST 3

            # ======================================



            ranked_results = ranked_results[:3]



            # ======================================

            # MATCH RERANKED CHUNKS BACK TO

            # THEIR ORIGINAL METADATA

            # ======================================



            final_results = []



            for rerank_score, chunk in ranked_results:



                for result in filtered_results:



                    if result["chunk"] == chunk:



                        final_results.append({



                            "chunk": chunk,



                            "metadata":

                                result["metadata"],



                            "distance":

                                result["distance"],



                            "rerank_score":

                                rerank_score



                        })



                        break



            # ======================================

            # PREPARE CONTEXT FOR GEMINI

            # ======================================



            reranked_chunks = [

                result["chunk"]

                for result in final_results

            ]



            context = "\n\n".join(

                reranked_chunks

            )



            # ======================================

            # GENERATE ANSWER

            # ======================================



            with st.spinner(

                "Thinking..."

            ):



                answer = generate_answer(

                    query,

                    context,

                    st.session_state.chat_history

                )



            # ======================================

            # SAVE CHAT HISTORY

            # ======================================



            st.session_state.chat_history.append({



                "question": query,



                "answer": answer



            })



            # ======================================

            # DISPLAY ANSWER

            # ======================================



            st.header(

                "💡 Answer"

            )



            st.write(

                answer

            )



            # ======================================

            # DISPLAY SOURCES

            # ======================================



            st.header(

                "📚 Sources"

            )



            for i, result in enumerate(

                final_results

            ):



                with st.expander(

                    f"Source {i + 1}"

                ):



                    st.write(

                        f"\*\*File:\*\* "

                        f"{result['metadata']['source']}"

                    )



                    st.write(

                        f"\*\*Section:\*\* "

                        f"{result['metadata']['section']}"

                    )



                    st.write(

                        f"\*\*Page:\*\* "

                        f"{result['metadata']['page']}"

                    )



                    st.write(

                        f"\*\*ChromaDB Distance:\*\* "

                        f"{result['distance']:.4f}"

                    )



                    st.write(

                        f"\*\*Reranker Score:\*\* "

                        f"{result['rerank_score']:.4f}"

                    )



                    st.write(

                        result["chunk"]

                    )





# ==================================================

# 14. CHAT HISTORY

# ==================================================



if st.session_state.chat_history:



    st.header(

        "💬 Chat History"

    )



    for chat in st.session_state.chat_history:



        st.write(

            f"\*\*You:\*\* {chat['question']}"

        )



        st.write(

            f"\*\*AI:\*\* {chat['answer']}"

        )



        st.divider()





# ==================================================

# 15. CLEAR CHAT

# ==================================================



if st.session_state.chat_history:



    if st.button(

        "🗑️ Clear Chat History"

    ):



        st.session_state.chat_history = []



        st.rerun()