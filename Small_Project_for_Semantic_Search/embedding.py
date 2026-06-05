from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
load_dotenv()   
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
docs = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the God of Cricket, holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]
document_embeddings = [
    embeddings.embed_query(doc)
    for doc in docs
]
query='tell me about virat kohli'
query_embedding = embeddings.embed_query(query)
# embedding = embeddings.embed_documents(docs)
similarity_scores = cosine_similarity([query_embedding], document_embeddings)
print(similarity_scores)