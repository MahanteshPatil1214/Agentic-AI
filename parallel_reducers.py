import os
from typing import TypedDict,Annotated
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph,START,END

load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-20b", api_key=os.environ.get("GROQ_API_KEY"),temperature=0.5)

def merge_score_dicts(exsting :  dict , newupdate : dict)-> dict:
    if exsting is None:
        return newupdate
    return {**exsting,**newupdate}

class AnalyzerState(TypedDict):
    raw_input:str
    safety_score : Annotated[dict[str,int],merge_score_dicts]

def toxicity_node(state:AnalyzerState)->dict:
    """Stage 1: Analyzes the raw input for toxicity and returns a safety score."""
    print("\n--- [Stage 1] Executing Toxicity Analyzer Node ---")

    prompt = (
        "You are a content safety analyst. Analyze the following text for any toxic, offensive, or harmful content. "
        "Provide a safety score from 0 to 100, where 0 is completely safe and 100 is highly toxic. "
        "Return only the safety score as an integer.\n\n"
        f"Text:\n{state['raw_input']}"
    )

    response = llm.invoke(prompt)

    try:
        safety_score = int(response.content.strip())
    except ValueError:
        safety_score = 0  # Indicate an error in parsing

    return {"safety_score": {"toxicity": safety_score}}

def copyright_node(state:AnalyzerState)->dict:
    """Stage 2: Analyzes the raw input for copyright infringement and returns a safety score."""
    print("\n--- [Stage 2] Executing Copyright Analyzer Node ---")

    prompt = (
        "You are a copyright compliance analyst. Analyze the following text for any potential copyright infringement. "
        "Provide a safety score from 0 to 100, where 0 is completely safe and 100 is highly likely to infringe copyright. "
        "Return only the safety score as an integer.\n\n"
        f"Text:\n{state['raw_input']}"
    )

    response = llm.invoke(prompt)

    try:
        safety_score = int(response.content.strip())
    except ValueError:
        safety_score = 0  # Indicate an error in parsing

    return {"safety_score": {"copyright": safety_score}}

def culture_node(state:AnalyzerState)->dict:
    """Stage 3: Analyzes the raw input for cultural sensitivity and returns a safety score."""
    print("\n--- [Stage 3] Executing Cultural Sensitivity Analyzer Node ---")

    prompt = (
        "You are a cultural sensitivity analyst. Analyze the following text for any culturally insensitive or offensive content. "
        "Provide a safety score from 0 to 100, where 0 is completely safe and 100 is highly insensitive. "
        "Return only the safety score as an integer.\n\n"
        f"Text:\n{state['raw_input']}"
    )

    response = llm.invoke(prompt)

    try:
        safety_score = int(response.content.strip())
    except ValueError:
        safety_score = 0  # Indicate an error in parsing

    return {"safety_score": {"cultural_sensitivity": safety_score}}

builder = StateGraph(AnalyzerState)

builder.add_node("toxicity", toxicity_node)
builder.add_node("copyright", copyright_node)   
builder.add_node("culture", culture_node)

builder.add_edge(START, "toxicity")
builder.add_edge(START, "copyright")
builder.add_edge(START, "culture")

builder.add_edge("toxicity", END)
builder.add_edge("copyright", END)  
builder.add_edge("culture", END)

app=builder.compile()

sample_script = """
Hey everyone! Welcome back to my channel. Today, we're diving into the fascinating world of AI and how it's changing our lives. But before we get started, I want to remind you to like, subscribe, and hit that notification bell so you never miss an update. Let's get into it!"""

initial_state = {
    "raw_input": sample_script,
    "safety_score": {}
}
final_result = app.invoke(initial_state)

print(final_result["safety_score"])