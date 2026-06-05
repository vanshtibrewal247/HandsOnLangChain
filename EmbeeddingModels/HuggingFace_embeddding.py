from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
load_dotenv()
embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-mpnet-base-v2")
query_embedding = embeddings.embed_query("What is a sentence embedding?")
print(query_embedding)
