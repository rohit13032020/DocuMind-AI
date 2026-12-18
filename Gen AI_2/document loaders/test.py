from langchain_communnity.document_loaders import TextLoader

data = TextLoader("document loaders/test.txt").load()

print(data)