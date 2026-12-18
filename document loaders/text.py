
from langchain_community.document_loaders import TextLoader



data = TextLoader(
    "document loaders/genai_document_loader_sample.txt"
).load()


print(data[0].page_content)