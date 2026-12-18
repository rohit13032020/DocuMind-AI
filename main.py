from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader , PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

docs = PyPDFLoader(
    "document loaders/genai_document_loader_sample.pdf"
).load()
#apply chunking to the document
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    
)
chunks = splitter.split_documents(docs)

template = ChatPromptTemplate.from_messages(
    [("system", "You are a AI that summarixes the PDF text."),
     ("human", "{data}")]
)

model = ChatGroq(
    model_name="openai/gpt-oss-120b",
)
prompt = template.format(data=docs[0].page_content)

result = model.invoke(prompt)
print(result.content)