from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader=PyPDFLoader("Amex_Campus_JD_Product_Development_Management_Trainee_Full_Time_Engg_Tier_2_391ab87965.pdf")

data=loader.load()
splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0,separator=" ")
chunks = splitter.split_documents(data)
print(chunks[32].page_content)

