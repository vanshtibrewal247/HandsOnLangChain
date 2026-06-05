from langchain_huggingface import ChatHuggingFace
from langchain_huggingface import HuggingFaceEndpoint
from pydantic import BaseModel,Field
from typing import Optional,TypedDict,Annotated
from dotenv import load_dotenv
load_dotenv()

class Review(BaseModel):
    summary:str=Field(default=None,description="provide summary of the review")
    pros:Optional[str]=Field(default=None,description="provide pros")
    cons:Optional[str]=Field(default=None,description="Provide cone")
    name:Optional[str]=Field(default=None,description="provide reviwerr name")

class Reviewtype(TypedDict):
    summary:str
    pros:Optional[str]
    cons:Optional[str]
    name:Annotated[Optional[str],"give the name of the person who has submitted review"]
llm=HuggingFaceEndpoint(repo_id="MiniMaxAI/MiniMax-M2.7")
model=ChatHuggingFace(llm=llm)
structured_output=model.with_structured_output(Reviewtype)

result=structured_output.invoke("""*Reviewer: Modi** The ABC Phone has been my primary smartphone for the past few months, and overall I am quite satisfied with its performance and features. Right from the first day, the phone impressed me with its sleek and modern design, comfortable grip, and premium feel despite its affordable price point. The display is bright, vibrant, and sharp, making it excellent for watching videos, browsing the web, reading articles, and using social media applications. Performance has been consistently smooth during everyday use, with apps opening quickly, multitasking working efficiently, and very little noticeable lag. I also tested the phone with several popular games, and while it is not marketed as a gaming-focused device, it handled most titles reasonably well at medium graphics settings. Battery life is one of the strongest aspects of the ABC Phone, easily lasting an entire day of moderate to heavy use, including streaming, messaging, browsing, and photography. The fast-charging feature is particularly useful because it significantly reduces charging time and ensures the phone is ready to use again within a short period. The camera system performs well in daylight conditions, capturing detailed photos with natural colors and good dynamic range. Portrait shots look appealing, and the camera interface is simple enough for casual users. However, the camera does struggle in low-light situations where images can appear noisy and lose fine details. Another minor drawback is that the device tends to warm up slightly during long gaming sessions or when running demanding applications for extended periods. The speakers are adequate for daily use but could be louder and richer in sound quality. On the software side, the experience is generally clean and user-friendly, with minimal unnecessary applications pre-installed and a straightforward interface that is easy to navigate. Although I encountered a few minor software bugs, they were not serious enough to affect my overall experience. Considering its attractive design, dependable performance, strong battery life, good display quality, and reasonable camera capabilities, the ABC Phone offers excellent value for money. While there is room for improvement in low-light photography, speaker quality, and thermal management during heavy workloads, these shortcomings are relatively minor when compared to the strengths of the device. Overall, I would recommend the ABC Phone to anyone looking for a reliable, feature-rich smartphone that delivers a balanced experience without requiring a premium budget.
""")
print(result)
print(type(result))
print(result.get("name"))
print(result.get("pros"))

# print(result.summary)
# print(result.pros)
