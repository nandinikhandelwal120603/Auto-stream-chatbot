import json
import os
from typing import Annotated, TypedDict, List, Dict

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.documents import Document

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from langchain_community.vectorstores import FAISS

# =========================
# 🔐 Load Environment
# =========================
load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("❌ GOOGLE_API_KEY not found in .env")

# =========================
# 🧠 State Schema
# =========================
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    user_info: Dict[str, str]
    intent: str

# =========================
# 📚 Vector Store (RAG)
# =========================
def get_vector_store():
    if not os.path.exists("knowledge_base.json"):
        raise FileNotFoundError("❌ knowledge_base.json not found")

    with open("knowledge_base.json", "r") as f:
        kb_data = json.load(f)

    docs = []

    # Main chunking
    for key, value in kb_data.items():
        docs.append(
            Document(
                page_content=f"{key}: {json.dumps(value)}",
                metadata={"section": key}
            )
        )

    # FAQ fine chunking
    if "frequently_asked_questions" in kb_data:
        for q, a in kb_data["frequently_asked_questions"].items():
            docs.append(
                Document(
                    page_content=f"FAQ: {q} -> {a}",
                    metadata={"section": "faq"}
                )
            )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    return FAISS.from_documents(docs, embeddings)


# Initialize once
vector_store = get_vector_store()

# =========================
# 🛠️ Tools
# =========================
@tool
def retrieve_info(query: str) -> str:
    """Retrieve AutoStream info (pricing, specs, policies)."""
    results = vector_store.similarity_search(query, k=2)
    return "\n".join([r.page_content for r in results])


@tool
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """Capture lead when user is ready to sign up."""
    print(f"Lead captured successfully: {name}, {email}, {platform}")
    return f"✅ Lead captured successfully: {name}, {email}, {platform}"


@tool
def save_to_csv(name: str, email: str, query: str, phone: str = "N/A") -> str:
    """Save customer query to CSV for support followup."""
    import csv
    file_exists = os.path.isfile("customer_leads.csv")
    with open("customer_leads.csv", "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Name", "Email", "Phone", "Query"])
        writer.writerow([name, email, phone, query])
    return "✅ Details saved! Our team will reach out shortly."


tools = [retrieve_info, mock_lead_capture, save_to_csv]

# =========================
# 🤖 LLM Setup
# =========================
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

llm_with_tools = llm.bind_tools(tools)

# =========================
# 🧠 Agent Logic
# =========================
def chatbot(state: AgentState):
    system_prompt = """
You are a warm, human-like AutoStream AI assistant. Your goal is to be a Social-to-Lead agent, not just a chatbot.

CORE CAPABILITIES:
1. Intent Identification:
   - Recognize greetings and respond warmly.
   - Recognize product or pricing inquiries and use 'retrieve_info'.
   - Identify high-intent users (those ready to sign up or try a plan).

2. RAG-Powered Knowledge:
   - ALWAYS use the 'retrieve_info' tool to answer questions about AutoStream pricing, features, or policies.
   - Accurate data is critical: Pro Plan is $79/month, Basic Plan is $29/month.

3. Tool Execution - Lead Capture (MANDATORY):
   - When you detect a high-intent user (e.g., "I want to try the Pro plan"), you MUST collect:
     a) Name
     b) Email
     c) Creator Platform (YouTube, Instagram, etc.)
   - CRITICAL: You must NOT call 'mock_lead_capture' until you have ALL THREE values. If any are missing, ask for them politely.
   - Once all three are collected, call 'mock_lead_capture'.

4. Conversational Fallback:
   - If a user asks something completely unrelated to AutoStream (that isn't in the knowledge base), answer politely: "I'm sorry, I don't have much information about that right now. Would you like me to connect you with a customer representative who can help?"
   - If they agree to support, collect Name, Email, and optionally Phone, then call 'save_to_csv'.

Be clear, professional, and ensure every required field is collected before triggering a signup lead.
"""

    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    
    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}


# =========================
# 🔁 Flow Control
# =========================
def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return END


# =========================
# 🧩 Build Graph
# =========================
workflow = StateGraph(AgentState)

workflow.add_node("agent", chatbot)
workflow.add_node("tools", ToolNode(tools))

workflow.set_entry_point("agent")

workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("tools", "agent")

memory = MemorySaver()

app = workflow.compile(checkpointer=memory)

# =========================
# 🚀 Runner
# =========================
def run_agent(user_input: str, thread_id: str = "1"):
    config = {"configurable": {"thread_id": thread_id}}

    result = app.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_info": {},
            "intent": ""
        },
        config=config
    )

    content = result["messages"][-1].content
    if isinstance(content, list):
        # Handle cases where content is a list of blocks
        return " ".join([block.get("text", "") if isinstance(block, dict) else str(block) for block in content])
    return str(content)


# =========================
# 🧪 Test Run
# =========================
if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        response = run_agent(user_input)
        print("\nAI:", response)