"""Mock-interview endpoints: questions, answers, structured evaluation, report."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session as DbSession

from app.database import get_db
from app.llm import LLMNotConfigured, has_llm_key
from app.models import (
    Analysis,
    InterviewAnswer,
    InterviewQuestion,
    Session as SessionModel,
)
from app.schemas import AnswerIn, AnswerOut, QuestionIn, QuestionOut, ReportOut
from app.services.interview_service import build_report, evaluate_answer, generate_questions

router = APIRouter(tags=["interview"])


def _session(db: DbSession, session_id: str) -> SessionModel:
    s = db.get(SessionModel, session_id)
    if s is None:
        raise HTTPException(404, "Session not found")
    return s


def _require_llm() -> None:
    if not has_llm_key():
        raise HTTPException(
            503,
            "LLM API key not configured. Set OPENAI_API_KEY or GEMINI_API_KEY "
            "in .env (see .env.example), then restart the API.",
        )


@router.post("/sessions/{session_id}/interview/questions", response_model=list[QuestionOut])
def create_questions(
    session_id: str, body: QuestionIn, db: DbSession = Depends(get_db)
):
    session = _session(db, session_id)
    _require_llm()
    if db.query(Analysis).filter_by(session_id=session_id).first() is None:
        raise HTTPException(400, "Run the analysis first — questions are tailored to it.")
    try:
        questions = generate_questions(
            db, session,
            technical_count=body.technical_count,
            hr_count=body.hr_count,
        )
    except LLMNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        raise HTTPException(500, f"Question generation failed: {exc}") from exc
    return [_to_out(q, answered=False) for q in questions]


@router.get("/sessions/{session_id}/interview/questions", response_model=list[QuestionOut])
def list_questions(session_id: str, db: DbSession = Depends(get_db)):
    _session(db, session_id)
    questions = (
        db.query(InterviewQuestion)
        .filter_by(session_id=session_id)
        .order_by(InterviewQuestion.order_index)
        .all()
    )
    answered_ids = {
        a.question_id
        for a in db.query(InterviewAnswer).filter_by(session_id=session_id).all()
    }
    return [
        _to_out(q, answered=q.id in answered_ids) for q in questions
    ]


@router.post("/sessions/{session_id}/interview/answer", response_model=AnswerOut)
def submit_answer(
    session_id: str, body: AnswerIn, db: DbSession = Depends(get_db)
):
    session = _session(db, session_id)
    _require_llm()
    question = (
        db.query(InterviewQuestion)
        .filter_by(id=body.question_id, session_id=session_id)
        .first()
    )
    if question is None:
        raise HTTPException(404, "Question not found in this session")
    try:
        evaluation = evaluate_answer(db, session, question, body.answer)
    except LLMNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        raise HTTPException(500, f"Evaluation failed: {exc}") from exc

    saved = (
        db.query(InterviewAnswer)
        .filter_by(session_id=session_id, question_id=question.id)
        .order_by(InterviewAnswer.created_at.desc())
        .first()
    )
    return AnswerOut(
        answer_id=saved.id if saved else "",
        question_id=question.id,
        overall=evaluation.overall,
        evaluation=evaluation,
    )


@router.get("/sessions/{session_id}/interview/report", response_model=ReportOut)
def report(session_id: str, db: DbSession = Depends(get_db)):
    session = _session(db, session_id)
    return build_report(db, session)


def _to_out(q: InterviewQuestion, answered: bool) -> QuestionOut:
    return QuestionOut(
        id=q.id,
        category=q.category,
        order_index=q.order_index,
        question=q.question,
        ideal_answer=q.ideal_answer,
        focus_areas=q.focus_areas or [],
        answered=answered,
    )
