from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()   
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
docs=[
    "Delhi is the capital of India.",
    "Paris is the capital of France.",  
    "Tokyo is the capital of Japan."
]
embedding = embeddings.embed_documents(docs)
print(embedding)