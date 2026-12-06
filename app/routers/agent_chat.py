"""Agent chat endpoint: runs the LangGraph tool loop for one session."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import desc
from sqlalchemy.orm import Session as DbSession

from app.agent import events
from app.agent.graph import build_graph, initial_messages
from app.config import get_settings
from app.database import get_db
from app.llm import LLMNotConfigured, has_llm_key, message_text
from app.models import ChatMessage, Session as SessionModel
from app.schemas import ChatIn, ChatOut, MessageOut, ToolEvent

router = APIRouter(tags=["agent"])


@router.post("/sessions/{session_id}/chat", response_model=ChatOut)
def chat(session_id: str, body: ChatIn, db: DbSession = Depends(get_db)):
    session = db.get(SessionModel, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    if not has_llm_key():
        raise HTTPException(
            503,
            "LLM API key not configured. Set OPENAI_API_KEY or GEMINI_API_KEY "
            "in .env (see .env.example), then restart the API.",
        )

    settings = get_settings()
    rows = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(desc(ChatMessage.created_at))
        .limit(settings.max_history_messages)
        .all()
    )
    rows.reverse()  # oldest first

    history = []
    for r in rows:
        if r.role == "human":
            history.append(HumanMessage(content=r.content))
        elif r.role == "assistant":
            history.append(AIMessage(content=r.content))

    # capture which tools the agent invokes during this run
    token = events.tool_events.set([])

    try:
        graph = build_graph(session_id, db)
        messages = initial_messages(
            HumanMessage(content=body.message), history, db, session_id
        )
        state = graph.invoke(
            {"messages": messages, "session_id": session_id},
            config={"recursion_limit": 30},
        )
        ai_message = state["messages"][-1]
        reply = message_text(ai_message).strip() or "(empty response)"
    except LLMNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        raise HTTPException(500, f"Agent run failed: {exc}") from exc
    finally:
        captured = events.tool_events.get() or []
        events.tool_events.reset(token)

    # persist the exchange (human + assistant only; tool traces stay in-run)
    db.add(
        ChatMessage(session_id=session_id, role="human", content=body.message)
    )
    db.add(
        ChatMessage(session_id=session_id, role="assistant", content=reply)
    )
    db.commit()

    return ChatOut(
        reply=reply,
        tool_events=[ToolEvent(**e) for e in captured],
    )


@router.get("/sessions/{session_id}/messages", response_model=list[MessageOut])
def list_messages(session_id: str, db: DbSession = Depends(get_db)):
    if db.get(SessionModel, session_id) is None:
        raise HTTPException(404, "Session not found")
    rows = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at)
        .all()
    )
    return rows
