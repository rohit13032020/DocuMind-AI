
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter
)

# 1. Load PDF
docs = PyPDFLoader(
    "document loaders/genai_document_loader_sample.pdf"
).load()

# 2. Character Text Splitter
character_splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0,
    length_function=len
)

character_chunks = character_splitter.split_documents(docs)

# 3. Recursive Character Text Splitter
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    length_function=len
)

recursive_chunks = recursive_splitter.split_documents(docs)

# 4. Print CharacterTextSplitter output
print("Character Splitter")
print("Total chunks:", len(character_chunks))
print(character_chunks[0].page_content)

# 5. Print RecursiveCharacterTextSplitter output
print("\nRecursive Character Splitter")
print("Total chunks:", len(recursive_chunks))
print(recursive_chunks[0].page_content)
