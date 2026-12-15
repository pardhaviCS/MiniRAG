# Mini RAG Application

A beginner-friendly Retrieval Augmented Generation (RAG) project built using Python, Sentence Transformers, LangChain and Groq.

## Features

- Text embeddings using all-MiniLM-L6-v2
- Semantic search using cosine similarity
- Top-3 document retrieval
- LangChain prompt templates
- Groq LLM integration
- Context-based question answering

## Technologies Used

- Python
- Sentence Transformers
- LangChain
- Groq API
- Python Dotenv

## Project Workflow

1. Store documents in the knowledge base.
2. Convert documents into vector embeddings.
3. Convert the user's question into an embedding.
4. Retrieve the top 3 relevant documents using semantic search.
5. Pass the retrieved context and question to the LangChain prompt.
6. Send the prompt to the Groq LLM.
7. Generate a context-based answer.

## Installation

Create a virtual environment:

    python -m venv .venv

Activate it:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

Create a .env file and add your Groq API key:

    GROQ_API_KEY=your_api_key
    GROQ_MODEL=openai/gpt-oss-20b

Run the application:

    python app.py

## Note

This project demonstrates a basic RAG pipeline using semantic search and an LLM.
