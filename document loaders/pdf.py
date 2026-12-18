
from langchain_community.document_loaders import PyPDFLoader

# Load PDF
docs = PyPDFLoader(
    "document loaders/genai_document_loader_sample.pdf"
).load()

# Count pages
print("Total pages:", len(docs))

# Print first page
print(docs[0].page_content)
