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

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def build_retriver(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 4})

llm=ChatGroq(model="openai/gpt-oss-20b", api_key=os.environ.get("GROQ_API_KEY"), temperature=0.5)

acedmic_retriever = build_retriver("data/academic_paper.pdf")
fee_retriever = build_retriver("data/fee.pdf")


class State(TypedDict):
    programme :str
    messages : Annotated[list, add_message]
    querry_type : str
    retrived_context : str


def classifier_node(state: State) -> dict:
    """Stage 1: Classifies the querry type based on the user input."""
    print("\n--- [Stage 1] Executing Querry Classifier Node ---")

    prompt = (
        "You are an expert content classifier. Based on the following user input, classify the querry into one of the following categories:\n"
        "1. Academic Paper\n"
        "2. Fee Structure\n"
        "3. Other\n\n"
        "Return only the category name as a string.\n\n"
        f"User Input:\n{state['messages'][-1]['content']}"
    )

    response = llm.invoke(prompt)

    category = response.content.strip()
    if "academic" in category.lower():
        category = "Academic Paper"
    elif "fee" in category.lower():
        category = "Fee Structure"
    else:
        category = "Other"

    return {"querry_type": category}

def academic_retriver_node(state: State) -> dict:
    """Stage 2: Retrieves relevant context from the academic paper based on the user input."""
    print("\n--- [Stage 2] Executing Academic Paper Retriever Node ---")

    user_input = state['messages'][-1]['content']
    retrieved_docs = acedmic_retriever.get_relevant_documents(user_input)
    retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    return {"retrived_context": retrieved_context}

def fee_retriver_node(state: State) -> dict:
    """Stage 3: Retrieves relevant context from the fee structure document based on the user input."""
    print("\n--- [Stage 3] Executing Fee Structure Retriever Node ---")

    user_input = state['messages'][-1]['content']
    retrieved_docs = fee_retriever.get_relevant_documents(user_input)
    retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    return {"retrived_context": retrieved_context}

def general_retriver_node(state: State) -> dict:
    """Stage 4: Handles general queries that do not fall into the academic or fee categories."""
    print("\n--- [Stage 4] Executing General Query Handler Node ---")

    # For general queries, we can simply return the user input as context
    user_input = state['messages'][-1]['content']
    retrieved_context = f"General query received: {user_input}"

    return {"retrived_context": retrieved_context}

def response_generator_node(state: State) -> dict:
    """Stage 5: Generates a response based on the retrieved context and user input."""
    print("\n--- [Stage 5] Executing Response Generator Node ---")

    prompt = (
        "You are an expert content responder. Based on the following retrieved context and user input, generate a clear and concise response.\n\n"
        f"Retrieved Context:\n{state['retrived_context']}\n\n"
        f"User Input:\n{state['messages'][-1]['content']}\n\n"
        "Return only the response content."
    )

    response = llm.invoke(prompt)

    return {"messages": [("ai", response.content.strip())]}

def route_querry(state: State) -> dict:
    """Routes the query to the appropriate retriever node based on the classified querry type."""
    querry_type = state['querry_type']
    if querry_type == "Academic Paper":
        return "academic_rag"
    elif querry_type == "Fee Structure":
        return "fee_rag"
    else:
        return "general"


graph = StateGraph(State)
graph.add_node("classifier", classifier_node)
graph.add_node("academic_rag", academic_retriver_node)
graph.add_node("fee_rag", fee_retriver_node)
graph.add_node("general", general_retriver_node)
graph.add_node("response_generator", response_generator_node)

graph.add_conditional_edge(START, "classifier")
graph.add_conditional_edges(
    "classifier",route_querry
)
graph.add_edge("academic_rag", "response_generator")
graph.add_edge("fee_rag", "response_generator")
graph.add_edge("general", "response_generator")
graph.add_edge("response_generator", END)


print("\n--- Compiling the Graph ---")
print("which programme are you in")
choice = input()
app = graph.compile()
print("Great ur set as a {programme} student.")

while True:
    user_query = input("you:")
    if user_query.lower() in ["exit","quit"]:
        break

    result = app.invoke({
        "programme" :choice,
        "messages": [("human",user_query)]
    })

    print(f"assistant:{result['messages'][-1].content}")