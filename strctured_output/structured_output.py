from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict
load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

class Review(TypedDict):
    summarizer:str
    sentiment:str

structured_model=model.with_structured_output(Review)
result=structured_model.invoke("I am very disappointed with this product. The quality is much lower than what was advertised, and it did not perform as expected. After only a short period of use, I started experiencing issues that made it difficult to use effectively.")
print(result)

