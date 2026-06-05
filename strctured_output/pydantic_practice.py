from pydantic import BaseModel,Field
from datetime import date
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

class Summaizer(BaseModel):
    title:str=Field("give a one line title for the para")
    summary:str
    date_created:date=Field("give the date you created the summary")

structured_output=model.with_structured_output(Summaizer)
result=structured_output.invoke("“Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it, ‘and what is the use of a book,’ thought Alice ‘without pictures or conversations?’ So she was considering in her own mind (as well as she could, for the hot day made her feel very sleepy and stupid), whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies...")

print(result)
