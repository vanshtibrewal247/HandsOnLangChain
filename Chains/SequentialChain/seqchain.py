#Lets try to make a news analysis using huggingface inference API
from langchain_huggingface import ChatHuggingFace
from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from typing import TypedDict,Annotated,Literal,Optional
from dotenv import load_dotenv
load_dotenv()
llm=HuggingFaceEndpoint(repo_id="MiniMaxAI/MiniMax-M2.7")
model=ChatHuggingFace(llm=llm)
prompt=PromptTemplate(template="summarize the news article --> {topic}",
                      input_variables=['topic'])
class chain1(TypedDict):
    summary:Annotated[str,"you will be provided summary do not alter summary"]
    sentiment:Annotated[Literal['bad','good','info'],"categorize news into bad news good news or info"]
    confidence:Annotated[int,"how much you are confidented on a scale to 1 to 100 for sentiment"]

class chain2(TypedDict):
     summary:Annotated[str,"you will be provided summary do not alter summary"]
     sentiment:Annotated[Literal['bad','good','info'],"do not alter this"]
     confidence:Annotated[int,"do not alter"]
     People:Annotated[Optional[list[str]],"include name of people if any"]
     Organizations:Annotated[Optional[list[str]],"include name of org"]
     Locations:Annotated[Optional[list[str]],"include locations if any"]

Prompts=PromptTemplate(template="Generate report and key takeaways {summary},{sentiment},{confidence} ,{People}, {Organizations} ,{Locations}",
                       input_variables=['summary','sentiment','confidence','People','Organizations','Locations'])

class chain3(TypedDict):
     summary:str
     sentiment:Literal['bad','good','info']
     confidence:Annotated['int',"you will get confidence from input pass that only"]
     Entities:Annotated[Optional[list[str]],"merge all People,organizations and locaations"]
     Key_takeaways:Annotated[list[str],"important key takeaway from the info"]

sentiment_to_entity_prompt = PromptTemplate(
    template="""
    Summary: {summary}
    Sentiment: {sentiment}
    Confidence: {confidence}

    Extract entities mainly into People,Organizations and Locations.
    """,
    input_variables=["summary","sentiment","confidence"]
)
model1=model.with_structured_output(chain1)
model2=model.with_structured_output(chain2)
model3=model.with_structured_output(chain3)


final_chain=prompt | model1 | sentiment_to_entity_prompt | model2 | Prompts | model3

print(final_chain.invoke({'topic':""" In a major announcement that has drawn attention from governments, businesses, and environmental groups worldwide, GreenVolt Energy, one of the largest renewable energy companies in Europe, unveiled plans to invest $12 billion in a massive solar and wind energy project across several regions of India. The announcement was made during the Global Climate Innovation Summit held in New Delhi, where GreenVolt Energy CEO Sarah Mitchell joined Indian Minister of Energy Rajesh Verma to outline the project's goals and expected impact. According to company officials, the initiative aims to generate over 25 gigawatts of clean energy by 2032, enough to power nearly 20 million households while significantly reducing carbon emissions. The project will involve the construction of large-scale solar farms in Rajasthan and Gujarat, as well as offshore wind installations along the western coastline. Industry analysts have described the investment as one of the largest foreign commitments to renewable infrastructure in South Asia. Financial markets reacted positively to the announcement, with GreenVolt Energy shares rising nearly 8 percent in trading following the summit. The Indian government welcomed the investment, stating that it aligns with the country's ambitious climate goals and long-term strategy of reducing dependence on fossil fuels. However, some environmental organizations expressed concerns regarding land acquisition and the potential impact on local ecosystems. Representatives from the Environmental Action Network urged authorities to conduct transparent environmental assessments before construction begins. Local communities in several proposed project areas also voiced mixed reactions. While many residents welcomed the prospect of new jobs, improved infrastructure, and economic growth, others raised concerns about relocation and compensation policies. Economists estimate that the project could create more than 150,000 direct and indirect jobs over the next decade, boosting regional development and attracting additional foreign investment. Experts from the International Energy Council praised the collaboration as a model for future public-private partnerships focused on sustainable development. Despite the optimism, challenges remain, including regulatory approvals, supply chain constraints, and the availability of skilled labor required to complete such a large undertaking. Both GreenVolt Energy and Indian officials emphasized their commitment to addressing these challenges through ongoing consultation with stakeholders and investment in workforce training programs. The first phase of construction is expected to begin early next year, pending final approvals, with initial energy production projected to start within three years. Observers believe the success of the project could influence renewable energy strategies across Asia and accelerate the global transition toward cleaner sources of power."""}))


final_chain.get_graph().print_ascii()

     

