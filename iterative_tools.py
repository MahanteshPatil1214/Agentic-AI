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

#nodes
WRITER_SYSTEM_PROMPT = (
    "You are an expert LinkedIn content writer. Your job is to write "
    "engaging, professional LinkedIn posts about the given topic. "
    "If the topic requires up-to-date information, statistics, or "
    "current trends, use the web search tool to gather fresh context "
    "before writing. If you have already received feedback on a "
    "previous draft, carefully address every point in the new draft. "
    "Rules for good LinkedIn posts: strong hook in the first line, "
    "1 clear takeaway, easy to skim (short paragraphs), around "
    "150-200 words, ends with a question or call-to-action to invite "
    "engagement. Do not use hashtags."
)

def writer_node(state : state) -> dict:
    """Writes the linkDin post .can call Tavily to search first."""
    attempt = state.get("attempt",0) + 1
    topic = state["topic"]
    previous_feedback = state["review_feedback"]

    if attempt == 1:
        user_message = (
            f"Write a Linkdin post on this topic {topic}"
            f"if u need current info search the web first"
        )
    else :
        user_message = (
            f"your previous draft on '{topic}' was rejected"
            f"here is the reviewer's feeback \n\n {previous_feedback}\n\n"
            f"write a new, improved draft that fixes evry issue mentioned"
            f"do not repeat the same mistake"
        )

    messages = [("system",WRITER_SYSTEM_PROMPT),("human",user_message)]
    response = writer_llm_with_tools.invoke(messages)

    return{
        "messages" : [("human",user_message),response],
        "attempt" :attempt
    }


tool_node = ToolNode(tools)

def extract_draft_node(state:State)->dict:
    """After the writer finishes tool calls,pulls the final text out as the draft."""

    last_message = state['messages'][-1]
    draft = last_message.content
    print("\n\n genrerated post \n {draft} \n")

    return {"draft":draft }

REVIEWER_SYSTEM_PROMPT = (
    "You are a strict LinkedIn content reviewer. You judge whether a "
    "post is publish-ready. Evaluate against these criteria:\n"
    "1. Strong hook in the first line\n"
    "2. One clear, valuable takeaway\n"
    "3. Easy to skim - uses short paragraphs\n"
    "4. Roughly 150-200 words\n"
    "5. Ends with an engaging question or CTA\n"
    "6. Professional but human tone (not corporate-robotic)\n"
    "7. No hashtags\n\n"
    "Respond in exactly this format:\n"
    "VERDICT: APPROVED or REJECTED\n"
    "FEEDBACK: <one short paragraph explaining why>\n\n"
    "Be strict but fair. Approve only if the post genuinely meets all "
    "criteria. Reject if even one criterion is clearly missing."
)

def reviewer_node(state:State)->dict:
    """review the draft and decides: approve or reject with feedback."""

    draft=state['draft']

    prompt =(
        f"review this Linkedin post draft:\n"
        f"{draft}\n"
        f"five your reviwes"
    )

    response = revier_llm.invoke(
        [("system",REVIEWER_SYSTEM_PROMPT),("human",prompt)]
    )

    review_text = response.content.strip()

    is_approved = "APPROVED" in review_text.upper().split("FEEDBACK")[0]

    is_approved = "APPROVED" in review_text.upper().split("FEEDBACK:")[0]

    if "FEEDBACK:" in review_text:
       feedback = review_text.split("FEEDBACK:", 1)[1].strip()
    else:
       feedback = review_text

    verdict = "APPROVED" if is_approved else "REJECTED"
    print(f"[Verdict: {verdict}]")
    print(f"[Feedback: {feedback}]")

    return {
    "review_feedback": feedback,
    "is_approved": is_approved,
    }

def should_use_tool(state:State):
    last_messages = state['messages'][-1]

    if getattr(last_messages,'tool_calls',None):
        return "tools"
    return "extract_draft"

def should_stop_looping(state:State):
    if state['is_approved']:
        print("Post has been approved \n")
        return END

    if state['attempt'] >=3:
        print("reached max attempt")
        return END

    return "writer"

graph = StateGraph(State)

graph.add_node("writer",writer_node)
graph.add_node("tools",tool_node)
graph.add_node("extract_draft",extract_draft_node)
graph.add_node("reviewer",reviewer_node)

graph.add_edge(START,"writer")
graph.add_conditional_edges(
    "writer" ,should_use_tool
)
graph.add_edge("tools","reviewer")
graph.add_edge("extract_draft","reviewer")
graph.add_conditional_edges(
    "reviewer",should_use_tool
)

graph.complie()