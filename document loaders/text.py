
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    separators="", # verify first think
    chunk_size=10,
    chunk_overlap=1
)

# 2. Load TXT document
data = TextLoader(
    "document loaders/genai_document_loader_sample.txt"
).load()

# 3. Split document into chunks
chunks = text_splitter.split_documents(data)

# 4. Print first chunk
for i in chunks:
    print(i.page_content)
