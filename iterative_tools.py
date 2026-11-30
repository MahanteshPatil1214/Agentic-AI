import os
import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_message
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.prebuilt import ToolNode
from langchain_tavily import TavilySearch

load_dotenv()

search_tool = TavilySearch(max_results=3)

tools = [search_tool]

writer_llm = ChatGroq(model="openai/gpt-oss-20b",temperature=0.5)
writer_llm_with_tools = writer_llm.bind_tools(tools)

revier_llm = ChatGroq(model="openai/gpt-oss-20b",temperature=0.2)

class State(TypedDict):
    topic:str
    messages : Annotated[list,add_message]
    draft : str
    reviwer_feedback : str
    is_approved : bool
    attempt : int

