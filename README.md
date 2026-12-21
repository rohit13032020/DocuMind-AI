# DocuMind-AI

A document-based AI question-answering system built using LangChain and Groq, supporting PDF and TXT document loading with plans to implement RAG.

## Live Demo

[DocuMind-AI Streamlit App](https://documind-ai-gyksgmb2xb6ups6pip2v2s.streamlit.app/)

## Features

- PDF document loading
- TXT document loading
- AI-powered question answering
- RAG (Retrieval-Augmented Generation) support (planned)

## Tech Stack

- LangChain
- Groq
- ChromaDB
- Streamlit

## Project Structure

- `app.py` - Main Streamlit application
- `main.py` - Core application logic
- `document loaders/` - Document loading utilities
- `retrivers/` - Retrieval mechanisms
- `Vector Store/` - Vector storage and search
- `chroma_db/` - ChromaDB database

## Getting Started

1. Install dependencies: `pip install -r requirements.txt`
2. Set up environment variables: `cp .env.example .env`
3. Run the application: `streamlit run app.py`
