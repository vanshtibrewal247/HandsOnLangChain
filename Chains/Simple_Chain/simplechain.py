from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from pydantic import BaseModel,Field
from typing import Optional
from langchain_core.prompts import PromptTemplate
load_dotenv()


llm=ChatGoogleGenerativeAI(model="gemini-3-flash-preview",temperature=0.7,max_retries=3)


class Review(BaseModel):
    summary:str=Field(default=None,description="provide summary of the review")
    pros:Optional[str]=Field(default=None,description="provide pros")
    cons:Optional[str]=Field(default=None,description="Provide cone")
    name:Optional[str]=Field(default=None,description="provide reviwerr name")

structured_output=llm.with_structured_output(Review)
prompts=PromptTemplate(
    template="{para} is given by {name} pros:{pros}",
    input_variables=['para','name','pros']
)

chain=prompts | structured_output
result=chain.invoke({'para':"I have been using the XYZ Earbuds for the past two months, and overall my experience has been very positive. The earbuds offer excellent sound quality with clear vocals, balanced bass, and impressive volume levels. The design is lightweight and comfortable, allowing me to wear them for extended periods without any discomfort. Battery life is another strong point, as a single charge easily lasts throughout my daily commute and work sessions. The charging case is compact and provides multiple additional charges, making it convenient for travel. Connectivity has been reliable, with the earbuds pairing quickly and maintaining a stable connection even in crowded areas. The touch controls are responsive and easy to learn, though they can occasionally register accidental taps. Call quality is good in quiet environments, but background noise can sometimes affect voice clarity during outdoor conversations. While the earbuds do not offer the most advanced noise cancellation available on the market, they do a decent job of reducing ambient sounds. Overall, the XYZ Earbuds provide excellent value for money and are a great choice for anyone looking for reliable wireless audio without spending a premium price.",'name':"Narendra modi",'pros':"Very good product actually"})
# print(type(result))
# print(result.summary)
chain.get_graph().print_ascii()

