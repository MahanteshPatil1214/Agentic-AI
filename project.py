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

def editor_node(state:pipelinesstate)->dict:
    """Step 1: cleans up grammer,removes typos,and refines the tone ."""

    prompt = (
        "You are an expert copyeditor. Clean up the following raw text. "
        "Fix any grammatical errors, spelling mistakes, and smooth out the transition "
        "while keeping the core message intact. Return only the edited text.\n\n"
        f"Text:\n{state['raw_input']}"
    )

    response = llm.invoke(prompt)

    return{"edited_text": response.content.strip()}

def scriptwriter_node(state:pipelinesstate)->dict:
    """Stage 2: Formats the clean text into an engaging video script style."""
    print("\n--- [Stage 2] Executing Scriptwriter Node ---")


    prompt = (
        "You are a charismatic YouTube content creator. Take this edited text and transform "
        "it into a highly engaging, punchy, conversational video script hook. Make it sound "
        "like a real person speaking passionately. Return only the script content.\n\n"
        f"Edited Text:\n{state['edited_text']}"
    )

    response = llm.invoke(prompt)

    return{"script_text": response.content.strip()}

def translator_node(state:pipelinesstate)->dict:
    """Stage 3: Translates the script into the specified language."""
    print("\n--- [Stage 3] Executing  Hinglish Translator Node ---")


    prompt = (
        "You are a professional translator. Take this edited text and translate it into the specified language. "
        "Ensure that the translation is accurate, culturally appropriate, and maintains the original tone and intent. "
        "Return only the translated text.\n\n"
        f"Script Text:\n{state['script_text']}"
  
    )

    response = llm.invoke(prompt)

    return{"final_output": response.content.strip()}