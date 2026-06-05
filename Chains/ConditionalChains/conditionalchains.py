from langchain_huggingface import ChatHuggingFace
from langchain_huggingface import HuggingFaceEndpoint
from pydantic import BaseModel,Field
from typing import Literal,TypedDict,Annotated
from langchain_core.runnables import RunnableBranch,RunnableLambda
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
load_dotenv()

# llm=HuggingFaceEndpoint(repo_id="zai-org/GLM-5.1")
# model=ChatHuggingFace(llm=llm)
model=ChatGoogleGenerativeAI(model="gemini-3-flash-preview")
parser=StrOutputParser()
prompts=PromptTemplate(template="Classify the follwoing into negative or postive sentiment or negative sentiment {feedback} and this generate the summary",
                       input_variables=['feedback']
                       )
class feedback(BaseModel):
    sentiment:Literal['negative','positive']=Field(description="classif into negative or positive sentiment")
class feedbackdict(TypedDict):
    sentiment:Annotated[Literal['negative','positive'],"classify into negative or positive sentiment" ]
    feedback:Annotated[str,"give summary of feedback"]

strucutured_output=model.with_structured_output(feedbackdict);
chain=prompts | strucutured_output


prompt2=PromptTemplate(template="write a appropriate response to this positive feedback {feedback} ",
       input_variables=['feedback']                
                       )
prompt3=PromptTemplate(template="write a appropriate response to this negative feedback {feedback}",
       input_variables=['feedback']                
                       )

# branch_chain = RunnableBranch(
#     (lambda x:x.get('sentiment') == 'positive', prompt2 | model | parser),
#     (lambda x:x.get('sentiment') == 'negative', prompt3 | model | parser),
#     RunnableLambda(lambda x: "could not find sentiment")
# )
branch_chain = RunnableBranch(
    (
        lambda x: x.get('sentiment') == 'positive',
        prompt2 | model | parser
    ),
    (
        lambda x: x.get('sentiment') == 'negative',
        prompt3 | model | parser
    ),
    RunnableLambda(lambda x: "could not find sentiment")
)
# print(chain.invoke({'feedback':'This is a beautiful phone'}))
chainanswer = chain | branch_chain

print(chainanswer.invoke({'feedback': 'This is a beautiful phone'}))

# chainanswer.get_graph().print_ascii()

