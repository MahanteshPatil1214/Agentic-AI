import os
from typing import TypedDict,Annotated
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph,START,END

load_dotenv()

llm=ChatGroq(llm="openai/gpt-oss-20b", api_key=os.environ.get("GROQ_API_KEY"),temperature=0.1)

def merge_score_dicts(exsting :  dict , newupdate : dict)-> dict:
    if exsting is None:
        return newupdate
    return {**exsting,**newupdate}

class AnalyzerState(TypedDict):
    raw_input:str
    safety_score : Annotated[dict[str,int],merge_score_dicts]