from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# Load PDF
documents = PyPDFLoader(
    "Amex_Campus_JD_Product_Development_Management_Trainee_Full_Time_Engg_Tier_2_391ab87965.pdf"
).load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print("Chunks:", len(chunks))

# Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview"
)

# Create vector store
vector_store = Chroma(
    collection_name="resume_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db"
)

# Add chunks ONE BY ONE (workaround for embed_documents bug)
for i, chunk in enumerate(chunks):
    vector_store.add_texts(
        texts=[chunk.page_content],
        metadatas=[chunk.metadata]
    )
    print(f"Stored chunk {i+1}/{len(chunks)}")

print("Done!")