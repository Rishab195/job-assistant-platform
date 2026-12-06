"""LangGraph agent: ReAct-style tool loop over the job-application tools.

    [START] -> agent (LLM with bound tools) -> tool_calls? -> tools -> agent
                                     '--- no tool calls ---> END
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.agent.system_prompt import SYSTEM_PROMPT
from app.agent.tools import build_tools
from app.llm import get_chat_model
from app.models import Analysis
from sqlalchemy.orm import Session as DbSession


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    session_id: str


def _session_context(db: DbSession, session_id: str) -> str:
    """Dynamic system context so the agent knows the role/candidate up front."""
    analysis = db.query(Analysis).filter_by(session_id=session_id).first()
    if analysis is None:
        return "\n\nSession context: no analysis has been run yet."
    profile = analysis.resume_profile or {}
    jd = analysis.jd_requirements or {}
    return (
        "\n\nSession context (already analysed):"
        f"\n- Candidate: {profile.get('name') or 'unknown'}, "
        f"{profile.get('years_experience', 0)} yrs experience"
        f"\n- Target role: {jd.get('title') or 'unknown'}"
        f" @ {jd.get('company') or 'unknown company'}"
        f"\n- Cached match score: {analysis.match_score}/100"
    )


def build_graph(session_id: str, db: DbSession):
    """Compile the agent graph for one session."""
    tools = build_tools(session_id, db)
    model = get_chat_model()
    bound = model.bind_tools(tools)

    def agent_node(state: AgentState):
        response = bound.invoke(state["messages"])
        return {"messages": [response]}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    tool_node = ToolNode(tools)

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges(
        "agent",
        route,
        {"tools": "tools", END: END},
    )
    workflow.add_edge("tools", "agent")
    return workflow.compile()


def initial_messages(user_message: str, history: list, db: DbSession, session_id: str):
    """System prompt + persisted history + new user message."""
    system = SystemMessage(content=SYSTEM_PROMPT + _session_context(db, session_id))
    return [system, *history, user_message]
