"""Tools exposed to the LangGraph agent.

Each tool is bound to one request's session + DB session via a factory, so the
LLM can only touch the data of the session it was invoked for.
"""

from __future__ import annotations

import json

from langchain_core.tools import tool
from sqlalchemy.orm import Session as DbSession

from app.agent.events import record
from app.llm import get_chat_model
from app.models import Analysis, InterviewQuestion, ResumeEdit, Session
from app.schemas import AnswerEvaluation, BulletEdit, QuestionIn
from app.services import analysis_service, interview_service
from app.services.rag_service import RAGIndex, format_context


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, default=str)


def build_tools(session_id: str, db: DbSession) -> list:
    """Create the tool set for one chat request."""

    def _session() -> Session:
        s = db.get(Session, session_id)
        if s is None:
            raise ValueError("session not found")
        return s

    def _analysis() -> Analysis | None:
        return db.query(Analysis).filter_by(session_id=session_id).first()

    # ---------------------------------------------------------------- docs
    @tool
    def get_document_text(kind: str) -> str:
        """Return raw extracted text of one uploaded document.
        kind must be 'resume' or 'job_description'. Use for exact questions
        (dates, employer names, bullet wording) when semantic search is not enough.
        Returns the first 6000 characters plus the total length."""
        try:
            s = _session()
            if kind not in ("resume", "job_description"):
                return "Invalid kind. Use 'resume' or 'job_description'."
            text = s.resume_text if kind == "resume" else s.jd_text
            record("get_document_text", "ok", f"{kind}: {len(text)} chars")
            return f"[{kind}] total {len(text)} chars\n{text[:6000]}"
        except Exception as exc:  # noqa: BLE001
            record("get_document_text", "error", str(exc))
            return f"Tool failed: {exc}"

    @tool
    def retrieve_knowledge(query: str, source: str = "all") -> str:
        """Semantic search (RAG) over the candidate's resume AND the job
        description. Returns the top-5 passages with source labels and
        similarity scores. source: 'all', 'resume', or 'job_description'.
        Use this to ground any claim about the candidate or the role."""
        try:
            index = RAGIndex.load(session_id, db)
            results = index.retrieve(query, k=5, source=source)
            record("retrieve_knowledge", "ok", f"{len(results)} passages for: {query[:60]}")
            if not results:
                return "No passages found (index empty or embedding mismatch)."
            return format_context(results)
        except Exception as exc:  # noqa: BLE001
            record("retrieve_knowledge", "error", str(exc))
            return f"Tool failed: {exc}"

    # ------------------------------------------------------------ analysis
    @tool
    def run_full_analysis() -> str:
        """Run the FULL fit analysis: parse resume + job description, compute a
        0-100 skill-match score, identify gaps, and generate improved resume
        bullet suggestions (saved as pending human approval). Persists results.
        Call when the user wants a fit/score/gap analysis and none exists yet."""
        try:
            s = _session()
            analysis = analysis_service.run_analysis(db, s, force=True)
            record(
                "run_full_analysis",
                "ok",
                f"score={analysis.match_score}, gaps={len(analysis.gaps)}, "
                f"suggestions={len(analysis.suggestions)}",
            )
            summary = {
                "match_score": analysis.match_score,
                "skill_match": analysis.skill_match,
                "gaps": analysis.gaps,
                "summary": analysis.summary_text,
                "suggestions_count": len(analysis.suggestions),
            }
            return (
                "Analysis complete.\n"
                + _dump(summary)
                + "\n(The full suggestion list is available via get_analysis_summary.)"
            )
        except Exception as exc:  # noqa: BLE001
            record("run_full_analysis", "error", str(exc))
            return f"Analysis failed: {exc}"

    @tool
    def get_analysis_summary() -> str:
        """Return the SAVED analysis for this session: match score, matched and
        missing skills, gaps, summary, and improved bullet suggestions.
        Call this before run_full_analysis to check whether an analysis exists."""
        try:
            a = _analysis()
            if a is None:
                record("get_analysis_summary", "ok", "no analysis yet")
                return "No analysis exists yet for this session. Call run_full_analysis."
            record("get_analysis_summary", "ok", f"score={a.match_score}")
            return _dump(
                {
                    "match_score": a.match_score,
                    "skill_match": a.skill_match,
                    "gaps": a.gaps,
                    "summary": a.summary_text,
                    "suggestions": a.suggestions,
                    "created_at": str(a.created_at),
                }
            )
        except Exception as exc:  # noqa: BLE001
            record("get_analysis_summary", "error", str(exc))
            return f"Tool failed: {exc}"

    # ---------------------------------------------------------- interview
    @tool
    def generate_interview_questions(
        technical_count: int = 5, hr_count: int = 3
    ) -> str:
        """Generate technical + HR interview questions tailored to this resume
        and JD, save them for the mock-interview flow, and return them with
        their question IDs (use those ids with evaluate_answer)."""
        try:
            s = _session()
            questions = interview_service.generate_questions(
                db, s,
                technical_count=max(1, min(technical_count, 12)),
                hr_count=max(0, min(hr_count, 8)),
            )
            record(
                "generate_interview_questions",
                "ok",
                f"{len(questions)} questions generated",
            )
            return _dump(
                [
                    {
                        "id": q.id,
                        "category": q.category,
                        "question": q.question,
                        "focus_areas": q.focus_areas,
                    }
                    for q in questions
                ]
            )
        except Exception as exc:  # noqa: BLE001
            record("generate_interview_questions", "error", str(exc))
            return f"Tool failed: {exc}"

    @tool
    def evaluate_answer(question_id: str, answer: str) -> str:
        """Score the candidate's answer to a SAVED interview question with a
        structured rubric (relevance, technical_accuracy, structure,
        completeness, communication — each 0-10) plus strengths, improvements
        and a model answer. question_id comes from generate_interview_questions."""
        try:
            s = _session()
            q = (
                db.query(InterviewQuestion)
                .filter_by(id=question_id, session_id=session_id)
                .first()
            )
            if q is None:
                return f"No question with id {question_id} in this session."
            evaluation = interview_service.evaluate_answer(db, s, q, answer)
            record(
                "evaluate_answer",
                "ok",
                f"overall={evaluation.overall}",
            )
            return _dump(
                {
                    "question": q.question,
                    "evaluation": evaluation.model_dump(),
                }
            )
        except Exception as exc:  # noqa: BLE001
            record("evaluate_answer", "error", str(exc))
            return f"Tool failed: {exc}"

    # ------------------------------------------------------- resume edits
    @tool
    def propose_resume_edits(indices: list[int] | None = None) -> str:
        """Generate improved versions of the candidate's resume experience
        bullets WITHOUT inventing experience, and save them as a PENDING edit
        that requires human approval before PDF export. Optionally restrict to
        specific bullet indices. Returns the revised bullets."""
        try:
            s = _session()
            a = _analysis()
            if a is None:
                return (
                    "No analysis yet — run run_full_analysis first so edits can "
                    "be grounded in the parsed profile."
                )
            analysis_service.run_analysis(db, s, force=False)  # ensure profile
            db.refresh(a)
            suggestions = a.suggestions or []
            if indices:
                wanted = set(int(i) for i in indices)
                suggestions = [x for x in suggestions if x.get("index") in wanted]
            if not suggestions:
                return "No suggestions available to propose."

            bullets = [
                BulletEdit(
                    index=x.get("index", 0),
                    section=x.get("section", "experience"),
                    original=x.get("original", ""),
                    revised=x.get("revised", ""),
                ).model_dump()
                for x in suggestions
            ]
            edit = db.query(ResumeEdit).filter_by(session_id=session_id).first()
            if edit is None:
                edit = ResumeEdit(session_id=session_id)
                db.add(edit)
            edit.bullets = bullets
            edit.status = "pending_approval"
            edit.export_path = ""
            db.commit()

            record("propose_resume_edits", "ok", f"{len(bullets)} bullets")
            return _dump(
                {
                    "status": "pending_approval",
                    "note": "These edits require HUMAN APPROVAL before the PDF "
                            "can be exported. Tell the user to review them in "
                            "the Resume tab and click Approve & Export.",
                    "bullets": bullets,
                }
            )
        except Exception as exc:  # noqa: BLE001
            record("propose_resume_edits", "error", str(exc))
            return f"Tool failed: {exc}"

    return [
        get_document_text,
        retrieve_knowledge,
        run_full_analysis,
        get_analysis_summary,
        generate_interview_questions,
        evaluate_answer,
        propose_resume_edits,
    ]
