from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.services.analysis_service import Gap, SkillMatch, Suggestion


# ---------- Sessions ----------
class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    resume_filename: str
    jd_filename: str
    resume_pages: int
    jd_pages: int
    resume_chars: int
    jd_chars: int
    status: str


class SessionListOut(BaseModel):
    sessions: list[SessionOut]


# ---------- Analysis ----------
class AnalysisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    created_at: datetime
    match_score: float
    skill_match: SkillMatch
    resume_profile: dict
    jd_requirements: dict
    gaps: list[Gap]
    suggestions: list[Suggestion]
    summary_text: str
    llm_provider: str


# ---------- Agent chat ----------
class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ToolEvent(BaseModel):
    tool: str
    status: str = "ok"  # ok | error
    detail: str = ""


class ChatOut(BaseModel):
    reply: str
    tool_events: list[ToolEvent] = []


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    role: str
    content: str
    created_at: datetime


# ---------- Interview ----------
class QuestionIn(BaseModel):
    technical_count: int = Field(default=5, ge=1, le=15)
    hr_count: int = Field(default=3, ge=0, le=10)


class QuestionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    category: str
    order_index: int
    question: str
    ideal_answer: str
    focus_areas: list[str]
    answered: bool = False


class AnswerEvaluation(BaseModel):
    """Structured interview answer scoring rubric (each criterion 0-10)."""

    relevance: int = Field(ge=0, le=10)
    technical_accuracy: int = Field(ge=0, le=10)
    structure: int = Field(ge=0, le=10)
    completeness: int = Field(ge=0, le=10)
    communication: int = Field(ge=0, le=10)
    overall: float = 0.0
    strengths: list[str] = []
    improvements: list[str] = []
    model_answer: str = ""


class AnswerIn(BaseModel):
    question_id: str
    answer: str = Field(min_length=1, max_length=6000)


class AnswerOut(BaseModel):
    answer_id: str
    question_id: str
    overall: float
    evaluation: AnswerEvaluation


class ReportOut(BaseModel):
    total_questions: int
    answered: int
    average_overall: float | None
    by_category: dict
    strengths: list[str]
    weakest: list[str]
    evaluations: list[dict]


# ---------- Resume edits / export ----------
class BulletEdit(BaseModel):
    index: int
    section: str = "experience"
    original: str = ""
    revised: str


class ResumeEditIn(BaseModel):
    bullets: list[BulletEdit]


class ResumeEditOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    bullets: list[BulletEdit]
    status: str
    export_path: str = ""
    updated_at: datetime
    approved_at: datetime | None = None
    download_url: str | None = None


# ---------- Misc ----------
class HealthOut(BaseModel):
    status: str
    llm_configured: bool
    provider: str
    database: str
