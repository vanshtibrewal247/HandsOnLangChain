from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate,ChatMessagePromptTemplate


llm=OpenAI(model="gpt-3.5-turbo", temperature=0.7)
result=llm.invoke("What is the capital of France?")
print(result)