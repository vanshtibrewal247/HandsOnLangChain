from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()   
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
text = "What is the capital of France?"
embedding = embeddings.embed_query(text)
print(embedding)