"""Fit analysis pipeline:

1. LLM structured parsing of resume -> ResumeProfile and JD -> JDRequirements
2. Deterministic skill-match scoring (normalised skills, synonym map, word-boundary
   presence checks, years-of-experience factor)
3. LLM gap analysis (experience / skills / education gaps)
4. RAG-grounded resume bullet suggestions (no invented experience)
5. Persist everything to the `analyses` table
"""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session as DbSession

from app.config import get_settings
from app.llm import get_chat_model, llm_json, llm_text
from app.models import Analysis, ResumeEdit, Session
from app.services.rag_service import RAGIndex, format_context

logger = logging.getLogger(__name__)


# ----------------------------- LLM schemas -----------------------------

class ExperienceItem(BaseModel):
    company: str = ""
    role: str = ""
    duration: str = ""
    bullets: list[str] = []


class ResumeProfile(BaseModel):
    name: str = ""
    contact: str = ""
    summary: str = ""
    years_experience: float = 0
    skills: list[str] = []
    experience: list[ExperienceItem] = []
    projects: list[str] = []
    education: list[str] = []
    certifications: list[str] = []


class JDRequirements(BaseModel):
    title: str = ""
    company: str = ""
    min_years: float = 0
    required_skills: list[str] = []
    preferred_skills: list[str] = []
    responsibilities: list[str] = []
    education: str = ""
    keywords: list[str] = []


class SkillMatch(BaseModel):
    score: float = 0
    mode: str = "match"  # "match" (JD attached) | "ats" (resume-only)
    matched_required: list[str] = []
    matched_preferred: list[str] = []
    missing_required: list[str] = []
    missing_preferred: list[str] = []
    rationale: str = ""
    # ATS-mode extras (empty in match mode)
    checks: list[dict] = []  # [{name, passed, detail}]
    strengths: list[str] = []
    improvements: list[str] = []


class Gap(BaseModel):
    area: str
    detail: str
    severity: str = "medium"  # high | medium | low


class GapList(BaseModel):
    gaps: list[Gap] = []


class ATSQuality(BaseModel):
    """LLM half of the resume-only ATS score."""

    score: float = 0  # 0-100
    strengths: list[str] = []
    improvements: list[str] = []
    rationale: str = ""


class Suggestion(BaseModel):
    index: int
    section: str = "experience"
    original: str
    revised: str
    rationale: str = ""


class SuggestionList(BaseModel):
    suggestions: list[Suggestion] = []


# ------------------------- skill normalisation -------------------------

_SYNONYMS = {
    "js": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "react js": "react",
    "vuejs": "vue",
    "angularjs": "angular",
    "nodejs": "node.js",
    "node js": "node.js",
    "node": "node.js",
    "k8s": "kubernetes",
    "py": "python",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "genai": "generative ai",
    "nlp": "natural language processing",
    "llm": "large language models",
    "llms": "large language models",
    "cv": "computer vision",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "amazon web services": "aws",
    "rest apis": "rest api",
    "restful apis": "rest api",
    "restful": "rest api",
    "ci cd": "cicd",
    "ci-cd": "cicd",
    "sklearn": "scikit-learn",
    "tf": "tensorflow",
    "apachespark": "spark",
    "spark sql": "spark",
    "excel": "microsoft excel",
    "powerpoint": "microsoft powerpoint",
}


def norm_skill(raw: str) -> str:
    """Canonical lowercase form of a skill string."""
    s = (raw or "").strip().lower()
    s = re.sub(r"\(.*?\)", " ", s)          # drop parentheticals (K8s)
    s = re.sub(r"^\s*(experience|expertise|proficiency)\s+(in|with)\s+", "", s)
    s = re.sub(r"[^a-z0-9+#. /\-]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" -/")
    s = s.rstrip(".")
    if s in ("node.js", "node"):
        s = "node.js"
    return _SYNONYMS.get(s, s)


def _resume_blob(profile: ResumeProfile) -> str:
    parts = [profile.summary, " ".join(profile.skills)]
    for exp in profile.experience:
        parts.append(f"{exp.role} {exp.company} {' '.join(exp.bullets)}")
    parts.extend(profile.projects)
    parts.extend(profile.certifications)
    return " ".join(p for p in parts if p).lower()


def _skill_present(skill: str, resume_skills: list[str], blob: str) -> bool:
    if not skill:
        return False
    if skill in resume_skills:
        return True
    # word-boundary search in the whole resume text.
    # Tolerate a trailing plural ("REST API" matches "REST APIs") while still
    # refusing substring hits ("java" must not match "javascript").
    pattern = (
        r"(?<![a-z0-9])"
        + re.escape(skill).replace(r"\ ", r"[\s\-]+")
        + r"s?(?![a-z0-9])"
    )
    return re.search(pattern, blob) is not None


def compute_match(profile: ResumeProfile, jd: JDRequirements) -> SkillMatch:
    """Deterministic, reproducible skill-match score in [0, 100]."""
    resume_skills = [norm_skill(s) for s in profile.skills if norm_skill(s)]
    # de-dup preserving order
    seen: set[str] = set()
    resume_skills = [s for s in resume_skills if not (s in seen or seen.add(s))]
    blob = _resume_blob(profile)

    required = [norm_skill(s) for s in jd.required_skills]
    required = [s for s in required if s]
    preferred = [norm_skill(s) for s in jd.preferred_skills]
    preferred = [s for s in preferred if s]

    matched_req = [s for s in required if _skill_present(s, resume_skills, blob)]
    missing_req = [s for s in required if s not in matched_req]
    matched_pref = [s for s in preferred if _skill_present(s, resume_skills, blob)]
    missing_pref = [s for s in preferred if s not in matched_pref]

    req_ratio = len(matched_req) / len(required) if required else 1.0
    pref_ratio = len(matched_pref) / len(preferred) if preferred else 1.0
    score = 100.0 * (0.7 * req_ratio + 0.3 * pref_ratio)

    # mild penalty when the candidate is short on required years
    if jd.min_years and jd.min_years > 0:
        years_ratio = min(1.0, (profile.years_experience or 0) / jd.min_years)
        score *= 0.85 + 0.15 * years_ratio

    score = round(max(0.0, min(100.0, score)), 1)
    rationale = (
        f"Matched {len(matched_req)}/{len(required) or 0} required and "
        f"{len(matched_pref)}/{len(preferred) or 0} preferred skills"
        + (
            f"; candidate has {profile.years_experience:g} yrs vs "
            f"{jd.min_years:g} yrs required."
            if jd.min_years
            else "."
        )
    )
    return SkillMatch(
        score=score,
        matched_required=matched_req,
        matched_preferred=matched_pref,
        missing_required=missing_req,
        missing_preferred=missing_pref,
        rationale=rationale,
    )


# ----------------------------- LLM steps -----------------------------

_PARSE_RESUME_SYSTEM = """You are an expert resume parser. Extract structured data from the resume text.
STRICT RULES:
- Only use information literally present in the text. Never invent employers, titles, dates, degrees, certifications, metrics or skills.
- skills: canonical technology/skill names, deduplicated (e.g. "Python", "FastAPI", "Kubernetes").
- years_experience: total professional experience in years as a number (estimate from dates; 0 if unknown).
- experience: one entry per job; bullets must be near-verbatim from the resume (trim whitespace only).
- contact: email/phone/LinkedIn if present. name: candidate full name."""

_PARSE_JD_SYSTEM = """You are an expert job-description parser. Extract the structured requirements.
STRICT RULES:
- Only use information present in the text.
- required_skills: must-have technical/functional skills (canonical names).
- preferred_skills: nice-to-haves explicitly labelled as preferred/plus/good to have.
- min_years: minimum years of experience as a number (0 if unstated).
- keywords: 5-10 short screening keywords a recruiter would search for."""

_GAPS_SYSTEM = """You are a senior technical recruiter. Identify concrete gaps between a candidate profile and a job description.
Return a list of gaps. Each gap has:
- area: one of "skills", "experience", "education", "domain", "other"
- detail: one specific, actionable sentence (mention exact missing skills/years)
- severity: "high" | "medium" | "low"
Only report real gaps supported by the provided data. If a required skill appears in the resume, do not report it missing. Max 8 gaps, most severe first."""

_SUGGEST_SYSTEM = """You are an expert resume writer improving bullet points for a specific job posting.
HARD RULES — NO INVENTED EXPERIENCE:
- You may ONLY restructure, tighten and rephrase information that already exists in the resume.
- You may surface metrics/numbers ONLY if they already appear in the resume text provided.
- Never add new technologies, employers, dates, titles, degrees, certifications or quantified results.
- Prefer strong action verbs, impact-first ordering, and JD keyword alignment where truthful.
- Keep each bullet to one line (max ~28 words).
- rationale: one short sentence explaining the change.
For every input bullet produce a suggestion with its original index. section must be "experience"."""

_SUMMARY_SYSTEM = """You are a career coach. Write a concise fit summary (max 120 words, plain prose, no markdown headers)
covering: overall fit verdict, the strongest alignment, and the top 1-2 things to address before applying."""


def _flatten_bullets(profile: ResumeProfile) -> list[tuple[int, str, str]]:
    """[(global_index, section_label, bullet_text)] across experience (+projects)."""
    out: list[tuple[int, str, str]] = []
    idx = 0
    for exp in profile.experience:
        label = f"{exp.role} @ {exp.company}".strip(" @")
        for b in exp.bullets:
            out.append((idx, label, b))
            idx += 1
    return out


def _grounding(db: DbSession, session: Session, jd: JDRequirements) -> str:
    """RAG retrieval of the most relevant resume/JD passages for this JD."""
    try:
        index = RAGIndex.load(session.id, db)
        query = " ".join(
            [jd.title] + jd.required_skills + jd.preferred_skills + jd.keywords
        ).strip() or session.resume_text[:200]
        results = index.retrieve(query, k=5)
        return format_context(results)
    except Exception as exc:  # noqa: BLE001 - grounding must never break analysis
        logger.warning("RAG grounding failed: %s", exc)
        return "(retrieval unavailable; use the documents below)"


# ------------------------- ATS (resume-only) mode -------------------------

_ACTION_VERBS = (
    "led", "built", "designed", "developed", "implemented", "delivered",
    "improved", "reduced", "increased", "automated", "optimized",
    "optimised", "launched", "migrated", "owned", "drove", "created",
    "architected", "scaled", "mentored", "streamlined", "delivered",
    "negotiated", "coordinated", "established", "generated",
)


def _ats_deterministic(
    resume_text: str, profile: ResumeProfile
) -> tuple[list[dict], float]:
    """Parser-style checks an actual ATS would run on the resume."""
    text = resume_text or ""
    low = text.lower()
    checks: list[dict] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    has_email = bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text))
    has_phone = bool(re.search(r"\+?\d[\d\s\-()]{8,}\d", text))
    add("Contact info (email + phone)", has_email and has_phone,
        "email and phone found" if has_email and has_phone
        else "missing email and/or phone")

    has_exp = bool(re.search(r"\b(experience|employment|work history)\b", low))
    has_edu = bool(re.search(r"\b(education|academic)\b", low))
    has_skills = bool(re.search(r"\b(skills|technical skills|competencies)\b", low))
    add("Standard sections (experience/education/skills)",
        has_exp and has_edu and has_skills,
        f"experience={has_exp}, education={has_edu}, skills={has_skills}")

    words = len(text.split())
    add("Healthy length (300-1200 words)", 300 <= words <= 1200,
        f"{words} words")

    bullets = len(re.findall(r"^[\-•*●▪➢]\s+", text, re.M))
    if bullets < 5:
        bullets = max(bullets, sum(len(e.bullets) for e in profile.experience))
    add("At least 5 bullet points", bullets >= 5, f"{bullets} bullets")

    metrics = len(re.findall(r"\d+(?:\.\d+)?\s*%", text))
    metrics += len(re.findall(r"[₹$€]\s*\d", text))
    metrics += len(re.findall(r"\b\d+(?:\.\d+)?\s*(?:k|m|mn|cr|lakh|million|billion)\b", low))
    add("Quantified achievements (numbers/metrics)", metrics >= 3,
        f"{metrics} quantified markers")

    verb_hits = sum(1 for v in set(_ACTION_VERBS) if re.search(rf"\b{v}\b", low))
    add("Strong action verbs", verb_hits >= 6, f"{verb_hits} distinct verbs")

    clean = len(text) >= 400 and "\ufffd" not in text
    add("Clean extractable text", clean, f"{len(text)} characters")

    passed = sum(1 for c in checks if c["passed"])
    score = round(100.0 * passed / max(1, len(checks)), 1)
    return checks, score


_ATS_SYSTEM = """You are an ATS (Applicant Tracking System) and resume-quality expert. Score a resume with NO target job description attached.
Judge only what is literally in the text — never invent content.
Score 0-100 for ATS performance and recruiter skim quality:
- parseable structure with clear standard sections
- discoverable canonical skill names (what a keyword search would find)
- quantified achievements (metrics, numbers, %, currency)
- strong action verbs, impact-first bullets
- concise consistent content, appropriate length (300-1200 words)
Return STRICT JSON: {"score": <0-100 float>, "strengths": [max 3 short strings], "improvements": [max 5 short actionable sentences a candidate can fix without inventing experience], "rationale": "<one sentence>"}"""

_ATS_SUMMARY_SYSTEM = """You are a career coach writing a concise resume-readiness summary (max 120 words, plain prose, no markdown headers) for a candidate who did NOT provide a job description.
Cover: the overall ATS readiness verdict, the strongest aspect of the resume, and the top 1-2 fixes before applying."""


# ----------------------------- pipeline -----------------------------

def run_analysis(
    db: DbSession, session: Session, force: bool = False
) -> Analysis:
    """Run the full analysis pipeline and persist the result."""
    existing = (
        db.query(Analysis).filter_by(session_id=session.id).first()
    )
    if existing and not force:
        return existing

    settings = get_settings()
    model = get_chat_model()

    resume_text = session.resume_text[:14000]
    jd_text = session.jd_text[:10000]
    has_jd = bool(jd_text.strip())

    # 1. structured parsing
    profile: ResumeProfile = llm_json(
        model,
        _PARSE_RESUME_SYSTEM,
        f"RESUME TEXT:\n\n{resume_text}",
        ResumeProfile,
    )
    suggestions: list[Suggestion] = []

    if has_jd:
        # ================= JD ATTACHED: fit analysis =================
        jd: JDRequirements = llm_json(
            model,
            _PARSE_JD_SYSTEM,
            f"JOB DESCRIPTION TEXT:\n\n{jd_text}",
            JDRequirements,
        )

        # 2. deterministic match score
        match = compute_match(profile, jd)

        # 3. gaps (grounded via RAG)
        grounding = _grounding(db, session, jd)
        gaps_obj: GapList = llm_json(
            model,
            _GAPS_SYSTEM,
            (
                f"CANDIDATE PROFILE:\n{profile.model_dump_json(indent=1)}\n\n"
                f"SKILL MATCH:\n{match.model_dump_json(indent=1)}\n\n"
                f"JOB REQUIREMENTS:\n{jd.model_dump_json(indent=1)}\n\n"
                f"RETRIEVED CONTEXT:\n{grounding}"
            ),
            GapList,
        )

        # 4. grounded bullet suggestions
        flat = _flatten_bullets(profile)
        if flat:
            numbered = "\n".join(f"[{i}] ({label}) {text}" for i, label, text in flat)
            sug_obj: SuggestionList = llm_json(
                model,
                _SUGGEST_SYSTEM,
                (
                    f"JD TITLE: {jd.title}\n"
                    f"JD KEYWORDS: {', '.join(jd.keywords[:12])}\n"
                    f"JD REQUIRED: {', '.join(jd.required_skills)}\n\n"
                    f"RESUME FACTS (profile):\n{profile.model_dump_json(indent=1)}\n\n"
                    f"RETRIEVED GROUNDING CONTEXT:\n{grounding}\n\n"
                    f"INPUT BULLETS:\n{numbered}"
                ),
                SuggestionList,
            )
            valid_indices = {i for i, _, _ in flat}
            suggestions = [
                s for s in sug_obj.suggestions if s.index in valid_indices
            ][: len(flat)]

        # 5. summary
        summary = llm_text(
            model,
            _SUMMARY_SYSTEM,
            (
                f"CANDIDATE: {profile.name or 'unknown'}, {profile.years_experience:g} yrs\n"
                f"TARGET ROLE: {jd.title} @ {jd.company}\n"
                f"MATCH SCORE: {match.score}/100\n"
                f"MISSING REQUIRED: {', '.join(match.missing_required) or 'none'}\n"
                f"GAPS: {'; '.join(g.detail for g in gaps_obj.gaps[:4]) or 'none'}\n"
                f"PROFILE SUMMARY: {profile.summary[:600]}"
            ),
        )
    else:
        # ============ NO JD: ATS score + resume-only guidance ============
        jd = JDRequirements()
        det_checks, det_score = _ats_deterministic(session.resume_text, profile)
        try:
            quality: ATSQuality = llm_json(
                model,
                _ATS_SYSTEM,
                (
                    f"RESUME TEXT:\n\n{resume_text}\n\n"
                    f"PARSED PROFILE:\n{profile.model_dump_json(indent=1)}"
                ),
                ATSQuality,
            )
        except Exception as exc:  # noqa: BLE001 - never block analysis
            logger.warning("ATS LLM quality pass failed: %s", exc)
            quality = ATSQuality(
                score=det_score,
                rationale="Deterministic ATS checks only (LLM quality pass unavailable).",
            )
        llm_score = max(0.0, min(100.0, float(quality.score or 0)))
        ats_score = round(0.45 * det_score + 0.55 * llm_score, 1)
        passed_n = sum(1 for c in det_checks if c["passed"])
        match = SkillMatch(
            score=ats_score,
            mode="ats",
            matched_required=(profile.skills or [])[:12],
            rationale=(
                f"ATS checks {passed_n}/{len(det_checks)} passed · structure "
                f"{det_score:.0f}/100 · quality {llm_score:.0f}/100. "
                f"{quality.rationale}"
            ).strip(),
            checks=det_checks,
            strengths=list(quality.strengths or [])[:3],
            improvements=list(quality.improvements or [])[:5],
        )

        grounding = _grounding(db, session, jd)
        gaps_obj = GapList(
            gaps=[
                Gap(
                    area="other",
                    detail=str(imp),
                    severity="high" if i == 0 else "medium",
                )
                for i, imp in enumerate(match.improvements)
            ]
        )

        # grounded bullet suggestions (clarity/impact — no JD, no invention)
        flat = _flatten_bullets(profile)
        if flat:
            numbered = "\n".join(f"[{i}] ({label}) {text}" for i, label, text in flat)
            sug_obj = llm_json(
                model,
                _SUGGEST_SYSTEM,
                (
                    "TARGET ROLE: not provided (resume-only ATS review)\n"
                    "GOALS: clarity, impact, quantification, ATS keyword "
                    "discoverability\n\n"
                    f"RESUME FACTS (profile):\n{profile.model_dump_json(indent=1)}\n\n"
                    f"RETRIEVED GROUNDING CONTEXT:\n{grounding}\n\n"
                    f"INPUT BULLETS:\n{numbered}"
                ),
                SuggestionList,
            )
            valid_indices = {i for i, _, _ in flat}
            suggestions = [
                s for s in sug_obj.suggestions if s.index in valid_indices
            ][: len(flat)]

        summary = llm_text(
            model,
            _ATS_SUMMARY_SYSTEM,
            (
                f"CANDIDATE: {profile.name or 'unknown'}, {profile.years_experience:g} yrs\n"
                f"ATS SCORE: {ats_score}/100 (checks {passed_n}/{len(det_checks)})\n"
                f"STRENGTHS: {'; '.join(match.strengths) or 'none'}\n"
                f"TOP IMPROVEMENTS: {'; '.join(match.improvements) or 'none'}"
            ),
        )

    # persist
    if existing:
        analysis = existing
    else:
        analysis = Analysis(session_id=session.id)
        db.add(analysis)

    analysis.match_score = match.score
    analysis.skill_match = match.model_dump()
    analysis.resume_profile = profile.model_dump()
    analysis.jd_requirements = jd.model_dump()
    analysis.gaps = [g.model_dump() for g in gaps_obj.gaps]
    analysis.suggestions = [s.model_dump() for s in suggestions]
    analysis.summary_text = summary
    analysis.llm_provider = settings.llm_provider.lower()

    session.status = "analyzed"

    # seed a pending resume edit (human approval required before export)
    edit = db.query(ResumeEdit).filter_by(session_id=session.id).first()
    if edit is None and suggestions:
        db.add(
            ResumeEdit(
                session_id=session.id,
                bullets=[s.model_dump() for s in suggestions],
                status="pending_approval",
            )
        )

    db.commit()
    db.refresh(analysis)
    return analysis


def analysis_or_none(db: DbSession, session_id: str) -> Analysis | None:
    return db.query(Analysis).filter_by(session_id=session_id).first()
