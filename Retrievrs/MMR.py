from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()
loader = PyPDFLoader("Amex_Campus_JD_Product_Development_Management_Trainee_Full_Time_Engg_Tier_2_391ab87965.pdf")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = text_splitter.split_documents(documents)   
vector_store = Chroma(
    collection_name="pdf_collection",
    embedding_function=HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-mpnet-base-v2"),
    persist_directory="./chroma_langchain_db2"  
)
retriever=vector_store.as_retriever(search_kwargs={"k": 3,"lambda_mult":0.5},search_type="mmr")
query="what is langchain"
results=retriever.invoke(query)
print(results[0].page_content)