from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from  langchain_core.output_parsers import StrOutputParser

load_dotenv()
embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-mpnet-base-v2")
vector_store = Chroma(
    collection_name="youtube_collection",
    embedding_function=embeddings,
    persist_directory="./Youtube_langchain_db3"
)
retrieval=vector_store.as_retriever(search_kwargs={"k": 30},search_type="similarity")



llm=ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

prompts=PromptTemplate(

    template="""
    You are a helpful assistent
    Answer only from the provided context
    if the context is unsufficient to answer the question, say you don't know
    Context: {context}
    Question: {question}
    
    
    
""",
input_variables=["context","question"]
)
question="Long term vision of zepto?"
retrieved_docs=retrieval.invoke(question)
context="\n\n".join([doc.page_content for doc in retrieved_docs])
final_prompt=prompts.format(context=context,question=question)
parser=StrOutputParser();
print(final_prompt)

##Gneration part
response=llm.invoke(final_prompt)
print(parser.invoke(response))
