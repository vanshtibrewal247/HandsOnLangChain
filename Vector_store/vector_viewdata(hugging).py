from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma
load_dotenv()
embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-mpnet-base-v2")
vector_store = Chroma(
    collection_name="pdf_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db2"
)
results = vector_store.similarity_search(
    "What skills are required?",
    k=1
)
print(results[0].page_content)