"""Live job matches for the Job Postings page.

Providers (all optional — demo listings without keys):
  * Adzuna  — free self-serve key, strong India coverage  (preferred)
  * Jooble  — free key, aggregates many boards
  * demo    — built-in sample listings so the page always works

LinkedIn / Naukri / Instahyre publish **no public job-search API**
(partner-only / anti-bot gated), so instead of scraping them (against
their terms) we return pre-filled *deep-search links* to their own
search pages — one click, user lands on the results there.
"""
from __future__ import annotations

import html
import logging
import re
from datetime import date, timedelta
from typing import Any
from urllib.parse import quote_plus

import requests
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session as DbSession

from app.config import get_settings
from app.database import get_db

logger = logging.getLogger("app.jobs")
router = APIRouter(tags=["jobs"])

PROVIDER_TIMEOUT = 15


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _candidate_profile(analysis: Any) -> tuple[str, list[str]]:
    """Return (search query, lowercase skill universe) from an analysis row.

    With a JD: query = JD title. Resume-only (ATS) sessions: query = the
    candidate's most recent role, so recommendations target real openings.
    """
    jd = (getattr(analysis, "jd_requirements", None) or {})
    sm = (getattr(analysis, "skill_match", None) or {})
    rp = (getattr(analysis, "resume_profile", None) or {})
    skills: list[str] = []
    for key in ("required_skills", "preferred_skills", "keywords"):
        skills.extend(jd.get(key) or [])
    for key in ("matched_required", "matched_preferred"):
        skills.extend(sm.get(key) or [])
    skills.extend(rp.get("skills") or [])
    seen: set[str] = set()
    skills = [
        s.lower().strip() for s in skills
        if s and s.lower().strip() and not (s.lower().strip() in seen or seen.add(s.lower().strip()))
    ]
    query = (jd.get("title") or "").strip()
    if not query:
        for exp in rp.get("experience") or []:
            role = str((exp or {}).get("role") or "").strip()
            if role:
                query = role
                break
    if not query:
        query = " ".join(skills[:5]) or "software developer"
    return query, skills


def _match_score(text: str, skills: list[str]) -> int | None:
    if not skills:
        return None
    norm = re.sub(r"[^a-z0-9+#.\s]", " ", (text or "").lower())
    uniq = list(dict.fromkeys(skills))
    hits = sum(1 for s in uniq if s in norm)
    denom = min(len(uniq), 8)
    return int(min(99, round(100 * hits / max(1, denom))))


def _fmt_salary(lo: Any, hi: Any) -> str:
    try:
        if lo and hi:
            return f"₹{int(float(lo) / 100000):,}–{int(float(hi) / 100000):,} LPA"
        if lo:
            return f"₹{int(float(lo) / 100000):,} LPA+"
    except (TypeError, ValueError):
        pass
    return ""


def _deep_links(query: str) -> dict[str, str]:
    q = quote_plus(query)
    slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-") or "jobs"
    return {
        "LinkedIn": f"https://www.linkedin.com/jobs/search/?keywords={q}",
        "Naukri": f"https://www.naukri.com/{slug}-jobs",
        "Instahyre": f"https://www.instahyre.com/search-jobs/?job_title={q}",
    }


# ---------------------------------------------------------------------------
# providers
# ---------------------------------------------------------------------------

def _search_adzuna(query: str, location: str, limit: int) -> list[dict[str, Any]]:
    s = get_settings()
    url = f"https://api.adzuna.com/v1/api/jobs/{s.adzuna_country}/search/1"
    params: dict[str, Any] = {
        "app_id": s.adzuna_app_id,
        "app_key": s.adzuna_app_key,
        "results_per_page": max(1, min(limit, 25)),
        "what": query,
        "content-type": "application/json",
    }
    if location:
        params["where"] = location
    resp = requests.get(url, params=params, timeout=PROVIDER_TIMEOUT)
    resp.raise_for_status()
    jobs: list[dict[str, Any]] = []
    for item in resp.json().get("results", []) or []:
        loc = item.get("location") or {}
        jobs.append({
            "id": str(item.get("id") or ""),
            "title": item.get("title") or "",
            "company": (item.get("company") or {}).get("display_name") or "—",
            "location": loc.get("display_name") or location or "—",
            "posted_at": str(item.get("created") or "")[:10],
            "apply_url": item.get("redirect_url") or "",
            "source": "adzuna",
            "salary": _fmt_salary(item.get("salary_min"), item.get("salary_max")),
            "description": re.sub(r"\s+", " ", item.get("description") or "")[:260],
        })
    return jobs


def _search_jooble(query: str, location: str, limit: int) -> list[dict[str, Any]]:
    s = get_settings()
    body: dict[str, Any] = {"keywords": query, "page": 1}
    if location:
        body["location"] = location
    resp = requests.post(
        f"https://jooble.org/api/{s.jooble_key}",
        json=body,
        timeout=PROVIDER_TIMEOUT,
    )
    resp.raise_for_status()
    jobs: list[dict[str, Any]] = []
    for item in (resp.json().get("jobs") or [])[:limit]:
        jobs.append({
            "id": str(item.get("id") or item.get("jobId") or ""),
            "title": item.get("title") or "",
            "company": item.get("company") or "—",
            "location": item.get("location") or location or "—",
            "posted_at": str(item.get("date") or "")[:10],
            "apply_url": item.get("url") or "",
            "source": "jooble",
            "salary": str(item.get("salary") or ""),
            "description": re.sub(r"\s+", " ", item.get("snippet") or "")[:260],
        })
    return jobs


def _demo_jobs(query: str, search: str = "") -> list[dict[str, Any]]:
    """Sample listings so the page works with zero configuration.

    ``query`` only feeds the deep links; ``search`` (the user's own term)
    filters the rows so the search box behaves like a real search.
    """
    today = date.today()
    rows = [
        ("Senior Python Backend Engineer", "NexGen Technologies", "Bengaluru",
         "python fastapi django postgresql docker kubernetes aws rest api ci/cd",
         1, "DEMO-1001"),
        ("Data Scientist – Recommendation Systems", "Analytics Minds Pvt Ltd",
         "Hyderabad (Hybrid)",
         "python machine learning sql big data spark tensorflow aws",
         2, "DEMO-1002"),
        ("Machine Learning Engineer", "FinEdge Analytics", "Gurugram",
         "python machine learning nlp llm langchain mlops gcp",
         3, "DEMO-1003"),
        ("DevOps / SRE Engineer", "CloudScale Solutions", "Pune",
         "docker kubernetes terraform aws ci/cd linux ansible monitoring",
         4, "DEMO-1004"),
        ("Full Stack Developer (React + Node)", "BrightApps Studio", "Remote – India",
         "javascript react node.js typescript mongodb rest api agile",
         5, "DEMO-1005"),
        ("Data Analyst", "Retail Insights Co.", "Mumbai",
         "sql excel power bi python statistics data visualization",
         6, "DEMO-1006"),
    ]
    links = _deep_links(query)
    terms = [t for t in re.split(r"\s+", (search or "").lower()) if t]
    if terms:
        def _hit(title: str, company: str, loc: str, skills: str) -> bool:
            blob = f"{title} {company} {loc} {skills}".lower()
            return all(t in blob for t in terms)
        rows = [r for r in rows if _hit(r[0], r[1], r[2], r[3])]
    jobs: list[dict[str, Any]] = []
    for title, company, loc, skills, age, jid in rows:
        jobs.append({
            "id": jid,
            "title": title,
            "company": company,
            "location": loc,
            "posted_at": (today - timedelta(days=age)).isoformat(),
            "apply_url": links["LinkedIn"],
            "source": "demo",
            "salary": "",
            "description": (
                f"Looking for a {title} with hands-on experience in "
                f"{skills.replace(' ', ', ')}. You will own delivery, work "
                f"cross-functionally, and drive measurable impact."
            ),
        })
    return jobs


# ---------------------------------------------------------------------------
# endpoint
# ---------------------------------------------------------------------------

@router.get("/jobs/matches")
def job_matches(
    session_id: str | None = Query(None, description="Session to score against"),
    q: str = Query("", description="Search term: job role or company"),
    location: str = Query("", description="Optional location filter"),
    limit: int = Query(12, ge=1, le=25),
    db: DbSession = Depends(get_db),
) -> dict[str, Any]:
    settings = get_settings()
    query = ""
    skills: list[str] = []

    if session_id:
        from app.models import Analysis, Session as SessionModel

        sess = db.get(SessionModel, session_id)
        if sess is None:
            raise HTTPException(404, "Session not found")
        analysis = db.query(Analysis).filter_by(session_id=session_id).first()
        if analysis is not None:
            query, skills = _candidate_profile(analysis)

    if not query:
        query = "software developer"
    search = (q or "").strip()[:120]
    if search:
        # an explicit search wins over the profile-derived query
        query = search

    jobs: list[dict[str, Any]] = []
    provider = "demo"
    attribution: dict[str, str] | None = None
    configured = bool(settings.adzuna_app_id and settings.adzuna_app_key) or bool(
        settings.jooble_key
    )

    if settings.adzuna_app_id and settings.adzuna_app_key:
        try:
            jobs = _search_adzuna(query, location, limit)
            provider = "adzuna"
            attribution = {
                "label": "Powered by Adzuna",
                "url": "https://www.adzuna.com",
            }
        except Exception as exc:  # noqa: BLE001 - fall back gracefully
            logger.warning("Adzuna search failed: %s", exc)
            jobs = []
    if not jobs and settings.jooble_key:
        try:
            jobs = _search_jooble(query, location, limit)
            provider = "jooble"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Jooble search failed: %s", exc)
            jobs = []
    if not jobs:
        jobs = _demo_jobs(query, search)
        provider = "demo"

    for job in jobs:
        job["match_score"] = _match_score(
            f"{job['title']} {job['description']} {job['company']}", skills
        )
    # 1) newest posting first …
    jobs.sort(key=lambda j: str(j.get("posted_at") or ""), reverse=True)
    # 2) … then best resume match first (stable → date breaks ties)
    jobs.sort(
        key=lambda j: j["match_score"]
        if isinstance(j.get("match_score"), (int, float))
        else -1,
        reverse=True,
    )
    jobs = jobs[:limit]

    return {
        "query": query,
        "search": search,
        "provider": provider,
        "providers_configured": configured,
        "attribution": attribution,
        "deep_links": _deep_links(query),
        "jobs": jobs,
    }
