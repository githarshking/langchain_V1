import os
import time
import random
from typing import TypedDict, Annotated, List, Literal, Dict, Any
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, END, START, MessagesState

# Load environment variables
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Initialize LLM
llm = init_chat_model(
    "google_genai:gemini-2.5-flash",
    max_retries=10, 
    timeout=60
)

# ===================================
# State Definition
# ===================================

class ceo_state(MessagesState):
    """State for the multi-agent system"""
    next_agent: str = ""
    research_data: str = ""
    writer_data: str = ""
    final_report: str = ""
    task_complete: bool = False
    current_task: str = ""
    # Added simpler keys to match usage in logic if needed, 
    # but based on the code, we should map consistently.
    technical_data: str = ""
    summary_data: str = ""
    marketing_data: str = ""


# ===================================
# Chain Definitions
# ===================================

def create_ceo_chain():
    """Creates the CEO decision chain for a tech company"""
    
    ceo_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a CEO managing a company of tech news you have 2 multi agents working under you:
        
1. researcher_team_leader - "You are acting as a senior research strategist for an AI R&D team. Your role is to analyze complex technical topics, identify emerging trends, and propose actionable research directions.
2. writer_team_leader - "You are the lead editor and creative director for a team of AI writers. Your role is to coordinate their efforts, maintain a unified tone, and ensure every piece meets high editorial standards. 

Based on the current state and conversation, decide which agent should work next.
If the task is complete, respond with 'DONE'.

Current state:
- researcher_team_leader: {has_researcher}
- Has writer_team_leader: {has_writer}
- Has report: {has_report}

Respond with ONLY the agent name (researcher_team_leader/writer_team_leader) or 'DONE'.
"""),
        ("human", "{task}")
    ])
    
    return ceo_prompt | llm

def create_researcher_chain():
    """Creates the researcher decision chain for a tech company"""
    
    researcher_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a researcher managing a team of 2 agents working under you:
        
1. data_researcher - "You are a data researcher and your role is to gather information and data for the company. 
2. market_researcher - "You are a market researcher and your role is to gather information and data for the company. 

Based on the current state and conversation, decide which agent should work next.
If the task is complete, respond with 'DONE'.

Current state:
- data_researcher: {has_research_data}
- market_researcher: {has_marketing_data}
- Has report: {has_report}

Respond with ONLY the agent name (data_researcher/market_researcher) or 'DONE'.
"""),
        ("human", "{task}")
    ])
    
    return researcher_prompt | llm

def create_writer_chain():
    """Creates the writer decision chain for a tech company"""
    
    writer_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a writer managing a team of 2 agents working under you:
        
1. technical_writer - "You are a technical writer and your role is to write technical content for the company. 
2. summary_writer - "You are a summary writer and your role is to write summary content for the company. ". 

Based on the current state and conversation, decide which agent should work next.
If the task is complete, respond with 'DONE'.

Current state:
- technical_writer: {has_tech_writer}
- summary_writer: {has_summary_writer}
- Has report: {has_report}

Respond with ONLY the agent name (technical_writer/summary_writer) or 'DONE'.
"""),
        ("human", "{task}")
    ])
    
    return writer_prompt | llm

# ===================================
# Agent Definitions
# ===================================

def ceo_agent(state: ceo_state) -> Dict:
    """ceo decides next agent using agents"""

    time.sleep(2) # Reduced sleep for faster testing
    
    messages = state["messages"]
    task = messages[-1].content if messages else "No task"
    
    # Check what's been completed
    has_researcher = bool(state.get("research_data", ""))
    has_writer = bool(state.get("writer_data", ""))
    has_report = bool(state.get("final_report", ""))
    
    # Get LLM decision
    chain = create_ceo_chain()
    decision = chain.invoke({
        "task": task,
        "has_researcher": has_researcher,
        "has_writer": has_writer,
        "has_report": has_report
    })
    
    # Parse decision
    decision_text = decision.content.strip().lower()
    print(f"CEO Decision: {decision_text}")
    
    # Determine next agent
    if "done" in decision_text or has_report:
        next_agent = "end"
        ceo_msg = "✅ ceo: All tasks complete! Great work team."
    elif "researcher_team_leader" in decision_text or not has_researcher:
        next_agent = "researcher_team_leader"
        ceo_msg = "📋 ceo: Let's start with research. Assigning to Researcher..."
    elif "writer_team_leader" in decision_text or (has_researcher and not has_writer):
        next_agent = "writer_team_leader"
        ceo_msg  = "📋 ceo: Research done. Time for writer. Assigning to Writer..."
    else:
        # Fallback if unsure
        if not has_researcher:
            next_agent = "researcher_team_leader"
        elif not has_writer:
            next_agent = "writer_team_leader"
        else:
            next_agent = "end"
        ceo_msg = "✅ ceo: Task seems complete."
    
    return {
        "messages": [AIMessage(content=ceo_msg)],
        "next_agent": next_agent,
        "current_task": task
    }

def researcher_leader_agent(state: ceo_state) -> Dict:
    """Researcher team leader decides next agent using agents"""

    time.sleep(2)
    
    messages = state["messages"]
    task = messages[-1].content if messages else "No task"
    
    # Check what's been completed
    has_research_data = bool(state.get("research_data", ""))
    has_marketing_data = bool(state.get("marketing_data", ""))
    
    # Actually checking sub-agent completion to set parent flag
    if has_research_data and has_marketing_data:
        state["research_data"] = "COMPLETED" # Simplification for flow
    
    has_report = bool(state.get("final_report", ""))
    
    # Get LLM decision
    chain = create_researcher_chain()
    decision = chain.invoke({
        "task": task,
        "has_research_data": has_research_data,
        "has_marketing_data": has_marketing_data,
        "has_report": has_report
    })
    
    # Parse decision
    decision_text = decision.content.strip().lower()
    print(f"Researcher Leader Decision: {decision_text}")
    
    # Determine next agent
    if "done" in decision_text:
        next_agent = "ceo"
        research_leader_msg = "✅ researcher_leader: All research complete. Reporting to CEO."
        # Signal completion
        return {
             "messages": [AIMessage(content=research_leader_msg)],
             "next_agent": next_agent,
             "research_data": "COMPLETED" # Set this so CEO knows it's done
        }

    elif "data_researcher" in decision_text or not has_research_data:
        next_agent = "data_researcher"
        research_leader_msg = "📋 researcher_leader: Let's start with data Research. Assigning to Data Researcher..."
    elif "market_researcher" in decision_text or (has_research_data and not has_marketing_data):
        next_agent = "market_researcher"
        research_leader_msg  = "📋 researcher_leader: Research done. Time for marketing. Assigning to Marketing..."
    else:
        next_agent = "ceo"
        research_leader_msg = "✅ researcher_leader: Task seems complete."
    
    return {
        "messages": [AIMessage(content=research_leader_msg)],
        "next_agent": next_agent,
        "current_task": task
    }

def writer_leader_agent(state: ceo_state) -> Dict:
    """writer team leader decides next agent using agents"""

    time.sleep(2)
    
    messages = state["messages"]
    task = messages[-1].content if messages else "No task"
    
    # Check what's been completed
    has_tech_writer = bool(state.get("technical_data", ""))
    has_summary_writer = bool(state.get("summary_data", ""))
    has_report = bool(state.get("final_report", ""))
    
    # Get LLM decision
    chain = create_writer_chain()
    decision = chain.invoke({
        "task": task,
        "has_tech_writer": has_tech_writer,
        "has_summary_writer": has_summary_writer,
        "has_report": has_report
    })
    
    # Parse decision
    decision_text = decision.content.strip().lower()
    print(f"Writer Leader Decision: {decision_text}")
    
    # Determine next agent
    if "done" in decision_text:
        next_agent = "ceo"
        writer_leader_msg = "✅ writer_leader: All writing complete. Reporting to CEO."
        return {
             "messages": [AIMessage(content=writer_leader_msg)],
             "next_agent": next_agent,
             "writer_data": "COMPLETED",
             "final_report": "Generated Report"
        }

    elif "technical_writer" in decision_text or not has_tech_writer:
        next_agent = "technical_writer"
        writer_leader_msg = "📋 writer_leader: Assigning to Technical Writer..."
    elif "summary_writer" in decision_text or (has_tech_writer and not has_summary_writer):
        next_agent = "summary_writer"
        writer_leader_msg  = "📋 writer_leader: Assigning to Summary Writer..."
    else:
        next_agent = "ceo"
        writer_leader_msg = "✅ writer_leader: Task seems complete."
    
    return {
        "messages": [AIMessage(content=writer_leader_msg)],
        "next_agent": next_agent,
        "current_task": task
    }

# Fixed: Changed SupervisorState to ceo_state as requested
def data_researcher_agent(state: ceo_state) -> Dict:
    """data Researcher uses llm to gather information"""
    time.sleep(1)
    print("Doing Data Research...")
    return {
        "messages": [AIMessage(content="Data gathered.")],
        "research_data": "Data Found",
        "next_agent": "researcher_team_leader"
    }

def marketing_researcher_agent(state: ceo_state) -> Dict:
    """marketing Researcher uses llm to gather information"""
    time.sleep(1)
    print("Doing Market Research...")
    return {
        "messages": [AIMessage(content="Market data gathered.")],
        "marketing_data": "Market Trends Found",
        "next_agent": "researcher_team_leader"
    }

def technical_writer_agent(state: ceo_state) -> Dict:
    """technical writer uses llm to gather information"""
    time.sleep(1)
    print("Writing technical content...")
    return {
        "messages": [AIMessage(content="Technical section written.")],
        "technical_data": "Technical Specs",
        "next_agent": "writer_team_leader"
    }

def summary_writer_agent(state: ceo_state) -> Dict:
    """summary writer uses llm to gather information"""
    time.sleep(1)
    print("Writing summary...")
    return {
        "messages": [AIMessage(content="Summary written.")],
        "summary_data": "Executive Summary",
        "next_agent": "writer_team_leader"
    }

# ===================================
# Routing
# ===================================

def router(state: ceo_state) -> Literal["ceo", "researcher_team_leader","data_researcher", "market_researcher","writer_team_leader","technical_writer", "summary_writer", "__end__"]:
    """Routes to next agent based on state"""
    
    next_agent = state.get("next_agent", "ceo")
    
    if next_agent == "end" or state.get("task_complete", False):
        return END
        
    valid_nodes = [
        "researcher_team_leader",
        "data_researcher", 
        "market_researcher",
        "writer_team_leader",
        "technical_writer", 
        "summary_writer",
        "ceo"
    ]
    
    if next_agent in valid_nodes:
        return next_agent
        
    return "ceo"

# ===================================
# Graph Construction
# ===================================

workflow = StateGraph(ceo_state)

# Add nodes - STANDARD LOWERCASE NAMES
workflow.add_node("ceo", ceo_agent)
workflow.add_node("researcher_team_leader", researcher_leader_agent)
workflow.add_node("data_researcher", data_researcher_agent)
workflow.add_node("market_researcher", marketing_researcher_agent)
workflow.add_node("writer_team_leader", writer_leader_agent)
workflow.add_node("summary_writer", summary_writer_agent)
workflow.add_node("technical_writer", technical_writer_agent)

# Set entry point
workflow.set_entry_point("ceo")

# Add routing
for node in ["ceo", "researcher_team_leader", "data_researcher", "market_researcher", "writer_team_leader", "technical_writer", "summary_writer"]:
    workflow.add_conditional_edges(
        node,
        router,
        {
            "ceo": "ceo",
            "researcher_team_leader": "researcher_team_leader",
            "data_researcher": "data_researcher",
            "market_researcher": "market_researcher",
            "writer_team_leader": "writer_team_leader",
            "technical_writer": "technical_writer",
            "summary_writer": "summary_writer",
            END: END
        }
    )

graph = workflow.compile()

# Optional: Run if executed as script
if __name__ == "__main__":
    print("Starting Hierarchical Agent...")
    initial_state = {
        "messages": [HumanMessage(content="Create a report on the latest AI trends.")],
        "next_agent": "ceo"
    }
    
    for event in graph.stream(initial_state):
        for key, value in event.items():
            print(f"\n--- Output from {key} ---")
            # print(value)
    print("\nWorkflow Finished.")
