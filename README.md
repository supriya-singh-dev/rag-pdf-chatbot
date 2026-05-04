# RAG PDF Chatbot — LangChain + FAISS + Groq

An AI-powered chatbot that reads any PDF and answers
questions based on its content using Retrieval Augmented
Generation (RAG).

## Features

- Upload any PDF — research papers, textbooks, reports
- Ask questions in natural language
- Multi-turn conversation with memory
- Answers grounded in document content only
- Fast responses using Groq LLaMA3

## Tech Stack

Python, LangChain, FAISS, Groq (LLaMA3), HuggingFace
Embeddings, Streamlit, PyPDF

## How RAG Works

1. PDF loaded and split into overlapping chunks (1000 chars)
2. Each chunk converted to embeddings (sentence-transformers)
3. Embeddings stored in FAISS vector database
4. User question converted to embedding
5. Top 3 most relevant chunks retrieved
6. Groq LLaMA3 generates answer using retrieved context

## Setup

```bash
pip install -r requirements.txt
# Add GROQ_API_KEY in .env file
streamlit run app.py
```

## Usage

1. Run the app
2. Upload any PDF from sidebar
3. Ask questions about the document
4. Get accurate, context-aware answers