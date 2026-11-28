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

llm = ChatGroq(model="openai/gpt-oss-20b", api_key=os.environ.get("GROQ_API_KEY"),temperature=0.7)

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
       "You are an expert bilingual localization specialist fluent in English and conversational Hindi. "
       "Translate the following script text into natural, everyday Hinglish (Hindi written strictly in the Roman/Latin alphabet, blended seamlessly with common English words).\n\n"
       "Follow these rules:\n"
       "- Script & Vocabulary: Use the Roman alphabet only—do not use Devanagari script. Keep common English nouns, verbs, and tech/modern terms in English where a native urban Indian speaker naturally would.\n"
       "- Tone & Delivery: Preserve the original tone, pacing, and emotional intent so it sounds natural when spoken aloud.\n"
       "- Formatting: Keep all original line breaks, speaker labels, timestamps, or stage directions intact (do not translate bracketed cues like [pause] or [music]).\n"
       "- Output Constraint: Return only the final translated Hinglish text with no introductory remarks, explanations, or quotes.\n\n"
       f"Script Text:\n{state['script_text']}"
  
    )

    response = llm.invoke(prompt)

    return{"final_output": response.content.strip()}


from langgraph.graph import StateGraph ,START , END

graph = StateGraph(pipelinesstate)
graph.add_node("editor", editor_node)
graph.add_node("scriptwriter", scriptwriter_node)
graph.add_node("translator", translator_node)

graph.add_edge(START, "editor")
graph.add_edge("editor", "scriptwriter")
graph.add_edge("scriptwriter", "translator")
graph.add_edge("translator", END)

app = graph.compile()
result =app.invoke(
    {"raw_input": "The Indian monsoon is a seasonal wind system that brings most of the country's annual rainfall between June and September. Driven by temperature differences between the warming Indian landmass and the cooler surrounding oceans, moisture-laden winds sweep in from the Arabian Sea and the Bay of Bengal. This rainfall is vital for agriculture across regions like Karnataka and the Indo-Gangetic Plain, filling reservoirs, recharging groundwater, and supporting crops such as rice, cotton, and sugarcane. A second, smaller phase called the northeast monsoon occurs from October to December, bringing rain mainly to southern and eastern coastal states."}
    )

print(result['final_output'])