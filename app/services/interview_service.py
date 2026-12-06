"""Interview question generation and structured answer evaluation."""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session as DbSession

from app.llm import get_chat_model, llm_json
from app.models import Analysis, InterviewAnswer, InterviewQuestion, Session
from app.schemas import AnswerEvaluation
from app.services.rag_service import RAGIndex, format_context

logger = logging.getLogger(__name__)


class _Question(BaseModel):
    category: str = Field(description='"technical" or "hr"')
    question: str
    ideal_answer: str = ""
    focus_areas: list[str] = []


class _QuestionList(BaseModel):
    questions: list[_Question] = []


_GENERATE_SYSTEM = """You are a senior interviewer at a top tech company, designing an interview loop for ONE candidate applying to ONE specific role.
Produce questions tailored to this candidate's actual resume and this job description.
- "technical" questions: probe the skills the JD requires AND projects the candidate actually lists. Include at least one system/design and one deep-dive on a listed project.
- "hr" questions: behavioural (STAR), motivation, conflict, failure, career goals.
- ideal_answer: a 3-6 sentence strong answer grounded in THIS candidate's real experience (reference their actual projects/skills; never invent new ones).
- focus_areas: 2-4 short markers of what a great answer must show.
- Alternate categories as instructed by the counts. No generic filler questions."""

_EVAL_SYSTEM = """You are a strict, fair technical interviewer scoring a candidate's answer.
Score each criterion 0-10 (integers):
- relevance: directly addresses the question asked
- technical_accuracy: correctness and depth of technical claims (for HR questions: soundness of judgement)
- structure: clear beginning-middle-end, STAR where appropriate
- completeness: covers the key points an ideal answer covers
- communication: concise, confident, no rambling
Also return:
- strengths: 1-3 short specific positives
- improvements: 1-3 concrete, actionable fixes (what to say next time)
- model_answer: a strong sample answer grounded in the candidate's resume facts (never invent experience)
Base scores ONLY on the answer given. Do not be lenient; do not be cruel."""


def generate_questions(
    db: DbSession,
    session: Session,
    technical_count: int = 5,
    hr_count: int = 3,
) -> list[InterviewQuestion]:
    """Generate + persist a fresh question set for this session."""
    analysis = db.query(Analysis).filter_by(session_id=session.id).first()
    profile = (analysis.resume_profile if analysis else {}) or {}
    jd = (analysis.jd_requirements if analysis else {}) or {}

    # Ground questions with RAG over both documents
    grounding = ""
    try:
        index = RAGIndex.load(session.id, db)
        query = " ".join(
            [str(jd.get("title", ""))] + list(jd.get("required_skills", [])[:8])
        ).strip() or "key responsibilities and candidate projects"
        grounding = format_context(index.retrieve(query, k=4), max_chars=3000)
    except Exception as exc:  # noqa: BLE001
        logger.warning("question grounding failed: %s", exc)

    model = get_chat_model()
    result: _QuestionList = llm_json(
        model,
        _GENERATE_SYSTEM,
        (
            f"PRODUCE: {technical_count} technical + {hr_count} HR questions.\n\n"
            f"CANDIDATE PROFILE:\n{json_dumps(profile)}\n\n"
            f"JOB DESCRIPTION REQUIREMENTS:\n{json_dumps(jd)}\n\n"
            f"RETRIEVED CONTEXT:\n{grounding or '(none)'}\n\n"
            f"RESUME TEXT EXCERPT:\n{session.resume_text[:3500]}"
        ),
        _QuestionList,
    )

    # idempotent regeneration
    db.query(InterviewQuestion).filter_by(session_id=session.id).delete()
    db.query(InterviewAnswer).filter_by(session_id=session.id).delete()

    saved: list[InterviewQuestion] = []
    t_i = 0
    h_i = 0
    order = 0
    for q in result.questions:
        cat = "hr" if q.category.lower().startswith("hr") else "technical"
        if cat == "technical":
            if t_i >= technical_count:
                continue
            t_i += 1
        else:
            if h_i >= hr_count:
                continue
            h_i += 1
        row = InterviewQuestion(
            session_id=session.id,
            category=cat,
            order_index=order,
            question=q.question.strip(),
            ideal_answer=q.ideal_answer.strip(),
            focus_areas=q.focus_areas,
        )
        db.add(row)
        saved.append(row)
        order += 1

    db.commit()
    for row in saved:
        db.refresh(row)
    return saved


def evaluate_answer(
    db: DbSession,
    session: Session,
    question: InterviewQuestion,
    answer: str,
) -> AnswerEvaluation:
    """Score an answer with the structured rubric and persist it."""
    analysis = db.query(Analysis).filter_by(session_id=session.id).first()
    profile = (analysis.resume_profile if analysis else {}) or {}
    jd = (analysis.jd_requirements if analysis else {}) or {}

    model = get_chat_model()
    evaluation: AnswerEvaluation = llm_json(
        model,
        _EVAL_SYSTEM,
        (
            f"QUESTION ({question.category}): {question.question}\n"
            f"FOCUS AREAS: {', '.join(question.focus_areas or [])}\n"
            f"IDEAL ANSWER REFERENCE: {question.ideal_answer}\n\n"
            f"CANDIDATE RESUME FACTS (for grounding the model answer):\n"
            f"{json_dumps(profile)[:3000]}\n\n"
            f"JOB CONTEXT: {json_dumps(jd)[:1500]}\n\n"
            f"CANDIDATE'S ANSWER:\n{answer}"
        ),
        AnswerEvaluation,
    )

    # deterministic weighted overall so the rubric is consistent across providers
    weights = {
        "relevance": 0.30,
        "technical_accuracy": 0.25,
        "structure": 0.15,
        "completeness": 0.15,
        "communication": 0.15,
    }
    overall = round(
        sum(
            getattr(evaluation, k) * w for k, w in weights.items()
        ),
        2,
    )
    evaluation.overall = overall

    db.add(
        InterviewAnswer(
            session_id=session.id,
            question_id=question.id,
            answer=answer,
            evaluation=evaluation.model_dump(),
            overall=overall,
        )
    )
    db.commit()
    return evaluation


def build_report(db: DbSession, session: Session) -> dict:
    """Aggregate all evaluated answers into a structured report."""
    questions = (
        db.query(InterviewQuestion)
        .filter_by(session_id=session.id)
        .order_by(InterviewQuestion.order_index)
        .all()
    )
    answers = (
        db.query(InterviewAnswer).filter_by(session_id=session.id).all()
    )
    by_q = {a.question_id: a for a in answers}

    evals: list[dict] = []
    tech_scores: list[float] = []
    hr_scores: list[float] = []
    strengths: list[str] = []
    improvements: list[str] = []

    for q in questions:
        a = by_q.get(q.id)
        if not a:
            continue
        ev = a.evaluation or {}
        if q.category == "technical":
            tech_scores.append(a.overall)
        else:
            hr_scores.append(a.overall)
        strengths.extend(ev.get("strengths", [])[:2])
        improvements.extend(ev.get("improvements", [])[:2])
        evals.append(
            {
                "question_id": q.id,
                "category": q.category,
                "question": q.question,
                "answer": a.answer,
                "overall": a.overall,
                "evaluation": ev,
            }
        )

    all_scores = [e["overall"] for e in evals]
    by_category = {}
    if tech_scores:
        by_category["technical"] = round(sum(tech_scores) / len(tech_scores), 2)
    if hr_scores:
        by_category["hr"] = round(sum(hr_scores) / len(hr_scores), 2)

    return {
        "total_questions": len(questions),
        "answered": len(evals),
        "average_overall": round(sum(all_scores) / len(all_scores), 2)
        if all_scores
        else None,
        "by_category": by_category,
        "strengths": _dedupe(strengths)[:6],
        "weakest": _dedupe(improvements)[:6],
        "evaluations": evals,
    }


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        key = it.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(it.strip())
    return out


def json_dumps(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False, indent=1, default=str)
