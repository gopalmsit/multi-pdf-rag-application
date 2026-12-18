# Multi-PDF RAG Application

A Retrieval-Augmented Generation (RAG) application built using Python, LangChain, Streamlit, OpenAI and FAISS.

Upload multiple PDF documents and ask questions across all uploaded documents. The application retrieves relevant information and generates answers with source references.

## Features

- Upload multiple PDF documents.
- Extract text from PDF files.
- Split documents into smaller chunks.
- Generate embeddings using OpenAI.
- Store embeddings in a FAISS vector database.
- Ask questions across multiple PDF documents.
- Generate AI-powered answers using retrieved context.
- Display source PDF filenames and page numbers.
- Display the total number of indexed chunks.

## Technologies Used

- Python
- Streamlit
- LangChain
- OpenAI
- FAISS
- PyPDF

## Project Structure

```text
multi-rag/
├── .env
├── .gitignore
├── README.md
└── rag_app.py
```

## Installation

Install the required packages:

```bash
pip install streamlit langchain langchain-openai langchain-community langchain-text-splitters pypdf faiss-cpu python-dotenv
```

## API Key Configuration

Create a `.env` file in the project folder and add your OpenAI API key:

```env
OPENAI_API_KEY=your_api_key_here
```

Never share or upload your API key.

## Run the Application

Run the following command in the terminal:

```bash
streamlit run rag_app.py
```

The application will open in your browser.

## How It Works

1. Upload multiple PDF documents.
2. Extract text and page metadata.
3. Split extracted text into chunks.
4. Convert chunks into vector embeddings.
5. Store embeddings in FAISS.
6. Retrieve relevant chunks based on the user's question.
7. Generate answers using the retrieved context.
8. Display answers with source filenames and page numbers.

## Learning Outcome

This project demonstrates how to build a multi-document RAG application using LangChain, vector databases and Large Language Models (LLMs).

