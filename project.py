import os
from typing import TypedDict

class pipelinesstate(TypedDict):
    raw_input : str
    edited_text : str
    script_text : str
    final_output : str


from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.environ.get("GROQ_API_KEY"),temperature=0.7)

