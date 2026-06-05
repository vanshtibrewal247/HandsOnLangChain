from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview"
)

vector_store = Chroma(
    collection_name="resume_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db"
)

results = vector_store.similarity_search(
    "What skills are required?",
    k=1
)

for i, doc in enumerate(results, 1):
    print(f"\nResult {i}")
    print("-" * 50)
    print(doc.page_content)