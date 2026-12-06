"""Analysis endpoints: run and fetch the fit analysis."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session as DbSession

from app.database import get_db
from app.llm import LLMNotConfigured, has_llm_key
from app.models import Session as SessionModel
from app.schemas import AnalysisOut
from app.services.analysis_service import run_analysis

router = APIRouter(tags=["analysis"])


def _get_session(db: DbSession, session_id: str) -> SessionModel:
    session = db.get(SessionModel, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    return session


@router.post("/sessions/{session_id}/analyze", response_model=AnalysisOut)
def analyze(
    session_id: str,
    force: bool = Query(default=False, description="Re-run even if analysed"),
    db: DbSession = Depends(get_db),
):
    session = _get_session(db, session_id)
    if not has_llm_key():
        raise HTTPException(
            503,
            "LLM API key not configured. Set OPENAI_API_KEY or GEMINI_API_KEY "
            "in .env (see .env.example), then restart the API.",
        )
    try:
        analysis = run_analysis(db, session, force=force)
    except LLMNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        raise HTTPException(500, f"Analysis failed: {exc}") from exc
    return analysis


@router.get("/sessions/{session_id}/analysis", response_model=AnalysisOut)
def get_analysis(session_id: str, db: DbSession = Depends(get_db)):
    from app.models import Analysis

    _get_session(db, session_id)
    row = db.query(Analysis).filter_by(session_id=session_id).first()
    if row is None:
        raise HTTPException(404, "No analysis yet for this session")
    return row
