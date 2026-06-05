from langchain.messages import HumanMessage,AIMessage,SystemMessage

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

chat_history=[]
messages=[SystemMessage("You are a helpful calculator you will perform only calculations and avoid answering any other questions apart from maths related and answer by i dont know out of scope questions ")]
while True:
    user_input=input("User:")
    if user_input=='exit':
        break
    messages.append(HumanMessage(content=user_input))
    
    result=model.invoke(messages)
    print("AI:",result.text)
    messages.append(AIMessage(content=result.text))
    chat_history.append(messages)
print("Chat history:", chat_history)
