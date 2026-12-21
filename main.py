
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(
     model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing Chroma database
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# Initialize retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.5
)

# Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a helpful and reliable AI assistant.

    Follow these instructions:
    1. Use only the provided context to answer the question.
    2. Do not use external knowledge or make assumptions.
    3. If the context contains partial information, answer only
       the parts supported by the context.
    4. If the answer is not available in the context, say:
       "I don't know based on the provided context."
    5. Keep answers clear, accurate, and relevant.
    6. Use headings and bullet points when appropriate.

    CONTEXT:
    {context}
    """),
    ("human", """
    QUESTION:
    {question}

    Answer in Markdown format.
    """)
])

print("\n===== RAG Chatbot =====\n")
print("Enter your question (or type 'exit' to quit):")

while True:
    query = input("Question: ")

    if query.lower() == "exit":
        break

    # Retrieve relevant documents
    retrieved_docs = retriever.invoke(query)

    # Combine retrieved documents
    context = "\n\n".join(
        [doc.page_content for doc in retrieved_docs]
    )

    # Generate final prompt
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Generate response
    response = llm.invoke(final_prompt)

    print("\n===== Response =====\n")
    print(response.content)
