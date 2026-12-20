
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

import os

# Load environment variables
load_dotenv()


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.5
)

# Initialize Hugging Face Embeddings
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Sample documents
documents = [
    Document(page_content="Python is a programming language."),
    Document(page_content="Machine learning is a subset of AI."),
    Document(page_content="ChromaDB is a vector database.")
]

# Create Chroma vector store
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings_model,
    collection_name="my_collection",
    persist_directory="./chroma_db"
)

result = vectorstore.similarity_search("What is Python ?",k=1)

for r in result:
    print("\n" + r.page_content)
    print(r.metadata)

retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

docs = retriever.invoke("What is Python ?")

for d in docs:
    print("\n" + d.page_content)
    print(d.metadata)