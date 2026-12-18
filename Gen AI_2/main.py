from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()

model = ChatGroq(
    model_name="openai/gpt-oss-120b",
    temperature=0.5
)
result = model.invoke("Hello, how are you?")
print(result.content)