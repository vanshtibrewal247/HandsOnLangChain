from langchain_huggingface import ChatHuggingFace
from langchain_huggingface import HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()

#using HuggingFace inference API 
llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V4-Pro",temperature=0.7)
model=ChatHuggingFace(llm=llm)
result=model.invoke("What is the capital of India? and the generate whole info about it ")
print(result.content)