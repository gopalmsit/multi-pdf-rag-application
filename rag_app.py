
import streamlit as st
import os
import tempfile

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

# --------------------------------------------------
# 1. Load Environment Variables
# --------------------------------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# --------------------------------------------------
# 2. Streamlit Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Multi-PDF RAG Application",
    page_icon="📚",
    layout="wide"
)

# --------------------------------------------------
# 3. Application Header
# --------------------------------------------------

st.title("📚 Multi-PDF RAG Application")

st.write(
    "Upload multiple PDF documents and ask questions "
    "across all your documents."
)

st.divider()

# --------------------------------------------------
# 4. Multiple PDF Upload
# --------------------------------------------------

st.header("1. Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    st.success(
        f"{len(uploaded_files)} PDF file(s) uploaded successfully!"
    )

    st.subheader("Uploaded Documents")

    all_pages = []

    for uploaded_file in uploaded_files:

        st.write(f"📄 {uploaded_file.name}")

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            loader = PyPDFLoader(temp_path)
            pages = loader.load()

            for page in pages:
                page.metadata["source"] = uploaded_file.name
                page.metadata["page"] += 1

            all_pages.extend(pages)

        except Exception as e:
            st.error(
                f"Error processing {uploaded_file.name}: {e}"
            )

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    # --------------------------------------------------
    # 5. PDF Extraction Results
    # --------------------------------------------------

    st.divider()

    st.header("2. PDF Extraction Results")

    st.success(
        f"Total pages extracted: {len(all_pages)}"
    )

    st.write(f"Total PDF documents: {len(uploaded_files)}")

    # --------------------------------------------------
    # 6. First Page Preview
    # --------------------------------------------------

    if all_pages:

        st.subheader("First Page Preview")

        first_page = all_pages[0]

        st.write(
            f"**Source:** {first_page.metadata['source']}"
        )

        st.write(
            f"**Page Number:** {first_page.metadata['page']}"
        )

        st.text_area(
            "Extracted PDF Text",
            value=first_page.page_content[:2000],
            height=250
        )

        # --------------------------------------------------
        # 7. Split Text into Chunks
        # --------------------------------------------------

        st.divider()

        st.header("3. Text Splitting")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = text_splitter.split_documents(all_pages)

        st.success(
            f"Total chunks created: {len(chunks)}"
        )

        st.write("Chunk size: 1000 characters")
        st.write("Chunk overlap: 200 characters")

        # --------------------------------------------------
        # 8. First Chunk Preview
        # --------------------------------------------------

        st.subheader("First Chunk Preview")

        if chunks:

            first_chunk = chunks[0]

            st.write(
                f"**Source:** {first_chunk.metadata['source']}"
            )

            st.write(
                f"**Page Number:** {first_chunk.metadata['page']}"
            )

            st.text_area(
                "Chunk Text",
                value=first_chunk.page_content,
                height=200
            )

        # --------------------------------------------------
        # 9. Create Embeddings and FAISS Vector Database
        # --------------------------------------------------

        st.divider()

        st.header("4. Embeddings and Vector Database")

        if st.button("Create Vector Database"):

            if not OPENAI_API_KEY:

                st.error(
                    "OpenAI API key not found. "
                    "Please check your .env file."
                )

            else:

                try:

                    with st.spinner(
                        "Creating embeddings and vector database..."
                    ):

                        embeddings = OpenAIEmbeddings(
                            model="text-embedding-3-small",
                            api_key=OPENAI_API_KEY
                        )

                        vector_store = FAISS.from_documents(
                            chunks,
                            embeddings
                        )

                        st.session_state.vector_store = vector_store
                        st.session_state.chunk_count = len(chunks)

                    st.success(
                        "FAISS vector database created successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"Error creating vector database: {e}"
                    )

        # --------------------------------------------------
        # 10. Vector Database Status
        # --------------------------------------------------

        if "vector_store" in st.session_state:

            st.success("Vector database is ready!")

            st.metric(
                "Indexed Chunks",
                st.session_state.chunk_count
            )

        # --------------------------------------------------
        # 11. Ask Questions
        # --------------------------------------------------

        st.divider()

        st.header("5. Ask Questions")

        question = st.text_input(
            "Enter your question about the uploaded PDFs:",
            placeholder="Example: What are the benefits of balanced meals?"
        )

        if st.button("Get Answer"):

            if not question.strip():

                st.warning("Please enter a question.")

            elif "vector_store" not in st.session_state:

                st.warning(
                    "Please create the vector database first."
                )

            elif not OPENAI_API_KEY:

                st.error("OpenAI API key not found.")

            else:

                try:

                    with st.spinner(
                        "Searching documents and generating answer..."
                    ):

                        # Retrieve relevant chunks
                        relevant_docs = (
                            st.session_state.vector_store
                            .similarity_search(question, k=4)
                        )

                        # Prepare context
                        context = "\n\n".join(
                            [
                                f"Source: {doc.metadata['source']}\n"
                                f"Page: {doc.metadata['page']}\n"
                                f"Content: {doc.page_content}"
                                for doc in relevant_docs
                            ]
                        )

                        # Initialize language model
                        llm = ChatOpenAI(
                            model="gpt-4o-mini",
                            temperature=0,
                            api_key=OPENAI_API_KEY
                        )

                        # Create prompt
                        prompt = f"""
You are a helpful assistant answering questions
based only on the provided PDF documents.

Use the following context to answer the question.

If the answer is not available in the context,
say that the information was not found in the uploaded documents.

Context:
{context}

Question:
{question}

Answer:
"""

                        # Generate answer
                        response = llm.invoke(prompt)

                    # Display answer
                    st.subheader("Answer")

                    st.write(response.content)

                    # --------------------------------------------------
                    # 12. Display Sources
                    # --------------------------------------------------

                    st.subheader("Sources")

                    displayed_sources = set()

                    for doc in relevant_docs:

                        source = doc.metadata.get(
                            "source", "Unknown"
                        )

                        page = doc.metadata.get(
                            "page", "Unknown"
                        )

                        source_key = (source, page)

                        if source_key not in displayed_sources:

                            st.write(
                                f"📄 **File:** {source} | "
                                f"**Page:** {page}"
                            )

                            displayed_sources.add(source_key)

                except Exception as e:

                    st.error(
                        f"Error generating answer: {e}"
                    )

else:

    st.info(
        "Please upload one or more PDF documents to get started."
    )
