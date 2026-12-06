"""Full-pipeline integration test with a FAKE LLM (no API key needed).

Injects a scripted BaseChatModel that emits the exact JSON the pipeline
prompts ask for, so every code path runs: FastAPI upload -> RAG ->
LangGraph tool loop -> analysis -> interview -> evaluation -> human-approval
PDF export.

    python scripts/test_with_fake_llm.py
"""

from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

# MUST be set before importing the app (engine is built at import time)
TEST_DB = Path("/home/user/data/test_fake.db")
if TEST_DB.exists():
    TEST_DB.unlink()
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB}"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from pydantic import Field  # noqa: E402

# ---------------------------------------------------------------- canned LLM

RESUME_PROFILE = {
    "name": "Priya Sharma",
    "contact": "Bengaluru, India | priya.sharma@email.com",
    "summary": "Senior backend engineer with 6 years building high-volume Python services.",
    "years_experience": 6,
    "skills": [
        "Python", "FastAPI", "Django", "PostgreSQL", "Redis", "Kafka",
        "Docker", "Kubernetes", "AWS", "Terraform", "Celery", "CI/CD",
        "Elasticsearch", "Git", "Prometheus",
    ],
    "experience": [
        {
            "company": "Nexloop Technologies",
            "role": "Senior Backend Engineer",
            "duration": "Mar 2022 - Present",
            "bullets": [
                "Architected a FastAPI order-processing platform handling 12M requests/day, cutting p95 latency from 820ms to 140ms.",
                "Designed a Kafka-based event pipeline replacing nightly batch jobs, reducing data freshness lag from 24h to under 45 seconds.",
                "Introduced Redis caching and query tuning in PostgreSQL, lowering database load by 38% and saving ~$4.2k/month on RDS.",
                "Mentored 4 engineers; ran design reviews and on-call rotations.",
            ],
        },
        {
            "company": "Cloudscale Systems",
            "role": "Backend Engineer",
            "duration": "Jul 2019 - Feb 2022",
            "bullets": [
                "Built Django REST APIs for a B2B SaaS billing product used by 200+ business clients.",
                "Containerised 12 microservices with Docker and migrated deployments to Kubernetes, improving deploy frequency from weekly to daily.",
                "Wrote Celery workers processing 3M+ scheduled tasks/month with 99.7% success rate.",
            ],
        },
    ],
    "projects": [
        "RAG-based document Q&A using pgvector and sentence transformers.",
    ],
    "education": ["B.Tech, Computer Science - Delhi Institute of Technology, 2019 (CGPA 8.7/10)"],
    "certifications": [
        "AWS Certified Solutions Architect - Associate (2023)",
        "Certified Kubernetes Application Developer (CKAD, 2022)",
    ],
}

JD_REQUIREMENTS = {
    "title": "Senior Backend Engineer (Python)",
    "company": "Horizon Pay",
    "min_years": 5,
    "required_skills": [
        "Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes",
        "AWS", "Terraform", "Kafka", "REST API",
    ],
    "preferred_skills": ["GraphQL", "gRPC", "Elasticsearch", "Redis", "fintech"],
    "responsibilities": [
        "Design and operate high-throughput microservices in Python",
        "Own latency and correctness of payment flows",
    ],
    "education": "Bachelor's degree in CS or equivalent",
    "keywords": ["payments", "microservices", "python", "reliability", "kubernetes"],
}

GAPS = {
    "gaps": [
        {"area": "skills", "detail": "No GraphQL or gRPC experience listed, both preferred by the JD.", "severity": "medium"},
        {"area": "domain", "detail": "Resume shows SaaS/billing exposure but no explicit payments or fintech domain work.", "severity": "medium"},
        {"area": "skills", "detail": "Elasticsearch is required-preferred but only appears indirectly via logging stacks.", "severity": "low"},
    ]
}

SUGGESTIONS = {
    "suggestions": [
        {
            "index": 0, "section": "experience",
            "original": "Architected a FastAPI order-processing platform handling 12M requests/day, cutting p95 latency from 820ms to 140ms.",
            "revised": "Architected a FastAPI order-processing platform serving 12M requests/day; cut p95 latency 83% (820ms -> 140ms) via async rework and connection pooling.",
            "rationale": "Impact-first phrasing and percentage framing; all numbers already in the resume.",
        },
        {
            "index": 2, "section": "experience",
            "original": "Introduced Redis caching and query tuning in PostgreSQL, lowering database load by 38% and saving ~$4.2k/month on RDS.",
            "revised": "Cut PostgreSQL load 38% with Redis caching and index tuning, saving $4.2k/month on AWS RDS.",
            "rationale": "Tighter verbs, keeps original metrics verbatim.",
        },
        {
            "index": 5, "section": "experience",
            "original": "Containerised 12 microservices with Docker and migrated deployments to Kubernetes, improving deploy frequency from weekly to daily.",
            "revised": "Containerised 12 microservices (Docker) and migrated to Kubernetes, raising deploy frequency from weekly to daily.",
            "rationale": "Keyword alignment with JD (Docker/Kubernetes) without new claims.",
        },
    ]
}

QUESTIONS = {
    "questions": [
        {"category": "technical",
         "question": "Walk me through how you cut p95 latency from 820ms to 140ms on the FastAPI platform.",
         "ideal_answer": "STAR: context of 12M req/day, profiling showing DB waits, Redis caching + pooling changes, measurement showing 820->140ms.",
         "focus_areas": ["profiling", "caching", "measurement"]},
        {"category": "technical",
         "question": "How would you design an idempotent payment capture API?",
         "ideal_answer": "Idempotency keys, unique constraints, outbox/Kafka events, retries with backoff, reconciliation jobs.",
         "focus_areas": ["idempotency", "at-least-once", "reconciliation"]},
        {"category": "technical",
         "question": "Explain how your Kafka pipeline replaced the nightly batch and what you gained.",
         "ideal_answer": "Event-driven vs batch; 24h -> 45s freshness; ordering, partitioning, consumer group trade-offs.",
         "focus_areas": ["event-driven", "freshness", "trade-offs"]},
        {"category": "hr",
         "question": "Tell me about a time you disagreed with a technical decision and how you handled it.",
         "ideal_answer": "STAR with design-review example from Nexloop, data-driven persuasion, outcome.",
         "focus_areas": ["conflict", "influence", "outcome"]},
        {"category": "hr",
         "question": "Why do you want to join Horizon Pay?",
         "ideal_answer": "Motivation tied to payments scale, reliability ownership, and relevant experience.",
         "focus_areas": ["motivation", "specificity"]},
    ]
}

EVALUATION = {
    "relevance": 8, "technical_accuracy": 8, "structure": 7,
    "completeness": 7, "communication": 8,
    "strengths": ["Concrete metrics from real work", "Clear cause-effect structure"],
    "improvements": ["Add the trade-off you considered", "Close with what you'd do differently"],
    "model_answer": "At Nexloop I profiled the FastAPI platform, found DB waits dominated, added Redis caching and tuned PostgreSQL indexes, then load-tested to confirm p95 dropped from 820ms to 140ms.",
}


class FakeChatModel(BaseChatModel):
    """Scripted LLM: picks a response based on the task's system prompt."""

    state: dict = Field(default_factory=dict)
    tools: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        m = self.model_copy(deep=False)
        m.tools = list(tools)
        return m

    def _next_id(self) -> str:
        n = self.state.get("n", 0) + 1
        self.state["n"] = n
        return f"call_{n}"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # noqa: ANN001
        system = ""
        has_tool_result = False
        for m in messages:
            if getattr(m, "type", "") == "system" and not system:
                system = m.content if isinstance(m.content, str) else str(m.content)
            if isinstance(m, ToolMessage):
                has_tool_result = True

        def out(msg) -> ChatResult:
            return ChatResult(generations=[ChatGeneration(message=msg)])

        if has_tool_result:
            return out(
                AIMessage(
                    content=(
                        "**Analysis summary (via `get_analysis_summary`)**\n\n"
                        "- Skill match: **82.0/100** — strong on required skills "
                        "(Python, FastAPI, PostgreSQL, Docker, Kubernetes, AWS, "
                        "Terraform, Kafka, REST API all matched).\n"
                        "- Missing preferred: GraphQL, gRPC, fintech domain.\n"
                        "- Top gaps: no GraphQL/gRPC, limited explicit payments domain.\n\n"
                        "Your Redis/PostgreSQL win (38% load cut, $4.2k/month saved) "
                        "maps directly to their reliability ownership. "
                        "(Source: Resume / Job Description)"
                    )
                )
            )

        # --- agent chat: choose a tool, then answer ---
        if "Job Assistant Platform" in system:
            if not self.state.get("used_tool"):
                self.state["used_tool"] = True
                return out(
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_analysis_summary",
                                "args": {},
                                "id": self._next_id(),
                                "type": "tool_call",
                            }
                        ],
                    )
                )
            return out(
                AIMessage(
                    content=(
                        "Your match score is **82.0/100** (from `run_full_analysis`). "
                        "You match all 9 required skills; the gaps are GraphQL, gRPC "
                        "and payments-domain exposure (Resume / JD)."
                    )
                )
            )

        # --- structured tasks ---
        if "resume parser" in system:
            import json

            return out(AIMessage(content=json.dumps(RESUME_PROFILE)))
        if "job-description parser" in system:
            import json

            return out(AIMessage(content=json.dumps(JD_REQUIREMENTS)))
        if "senior technical recruiter" in system:
            import json

            return out(AIMessage(content=json.dumps(GAPS)))
        if "resume writer" in system:
            import json

            return out(AIMessage(content=json.dumps(SUGGESTIONS)))
        if "career coach" in system:
            return out(
                AIMessage(
                    content=(
                        "Strong overall fit (82/100): all required backend skills "
                        "are present with measurable impact. Before applying, "
                        "surface payments-adjacent work and expect probing "
                        "questions on GraphQL/gRPC gaps."
                    )
                )
            )
        if "top tech company" in system:
            import json

            return out(AIMessage(content=json.dumps(QUESTIONS)))
        if "strict, fair technical interviewer" in system:
            import json

            return out(AIMessage(content=json.dumps(EVALUATION)))
        return out(AIMessage(content="ok"))


# ---------------------------------------------------------------- injection

import app.llm as llm_mod  # noqa: E402

fake = FakeChatModel()
llm_mod.has_llm_key = lambda: True  # type: ignore[assignment]
llm_mod.get_chat_model = lambda: FakeChatModel()  # type: ignore[assignment]

import app.agent.graph as agent_graph  # noqa: E402
import app.routers.agent_chat as rc  # noqa: E402
import app.routers.analysis as ra  # noqa: E402
import app.routers.interview as ri  # noqa: E402
import app.services.analysis_service as an  # noqa: E402
import app.services.interview_service as iv  # noqa: E402

for mod in (agent_graph, an, iv):
    mod.get_chat_model = lambda: FakeChatModel()  # type: ignore[assignment]
for mod in (rc, ra, ri, llm_mod):
    mod.has_llm_key = lambda: True  # type: ignore[assignment]

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

results: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def main() -> int:
    sample_dir = ROOT / "samples"
    resume_path = sample_dir / "resume.pdf"
    jd_path = sample_dir / "job_description.pdf"
    if not resume_path.exists():
        from scripts.make_sample_pdfs import main as gen

        gen()

    with TestClient(app) as client:
        # 1. health
        h = client.get("/health").json()
        check("health", h["status"] == "ok", f"llm={h['llm_configured']}")

        # 2. upload
        r = client.post(
            "/api/sessions",
            files={
                "resume": ("resume.pdf", resume_path.read_bytes(), "application/pdf"),
                "job_description": ("jd.pdf", jd_path.read_bytes(), "application/pdf"),
            },
        )
        check("upload + extract + RAG", r.status_code == 201, r.text[:200] if r.status_code != 201 else r.json()["id"][:8])
        if r.status_code != 201:
            return _summary()
        sid = r.json()["id"]

        # RAG retrieval sanity (hashing embedder, same process)
        from app.database import SessionLocal
        from app.models import DocumentChunk
        from app.services.rag_service import RAGIndex

        db = SessionLocal()
        idx = RAGIndex.load(sid, db)
        hits = idx.retrieve("Kubernetes Docker container orchestration", k=3)
        db.close()
        top_ok = bool(hits) and "resume" in {h_["source"] for h_ in hits}
        check(
            "RAG retrieval",
            top_ok,
            f"{len(idx._items)} chunks, top={hits[0]['source'] if hits else None} "
            f"score={hits[0]['score'] if hits else 0}",
        )

        # 3. analysis (deterministic score + LLM steps via fake)
        r = client.post(f"/api/sessions/{sid}/analyze?force=true")
        ok = r.status_code == 200
        detail = r.text[:300] if not ok else ""
        a = r.json() if ok else {}
        score = a.get("match_score", -1)
        check(
            "analysis pipeline",
            ok and 0 <= score <= 100 and len(a.get("gaps", [])) > 0
            and len(a.get("suggestions", [])) > 0,
            detail or f"score={score} gaps={len(a.get('gaps', []))} suggestions={len(a.get('suggestions', []))}",
        )

        # deterministic scoring spot-check
        check(
            "skill-match math",
            ok and score == 82.0,
            f"expected 82.0 got {score}",
        )

        # 4. agent chat through LangGraph tool loop
        r = client.post(
            f"/api/sessions/{sid}/chat",
            json={"message": "What is my skill match score and what am I missing?"},
        )
        ok = r.status_code == 200
        c = r.json() if ok else {}
        tools = [t["tool"] for t in c.get("tool_events", [])]
        check(
            "agent chat (LangGraph tool loop)",
            ok and "get_analysis_summary" in tools and "82" in c.get("reply", ""),
            r.text[:300] if not ok else f"tools={tools}",
        )

        # chat history persisted
        r = client.get(f"/api/sessions/{sid}/messages")
        msgs = r.json() if r.status_code == 200 else []
        check("chat history persisted", len(msgs) == 2, f"{len(msgs)} messages")

        # 5. interview questions
        r = client.post(
            f"/api/sessions/{sid}/interview/questions",
            json={"technical_count": 3, "hr_count": 2},
        )
        ok = r.status_code == 200
        qs = r.json() if ok else []
        cats = [q["category"] for q in qs]
        check(
            "question generation",
            ok and len(qs) == 5 and cats.count("technical") == 3,
            r.text[:200] if not ok else f"{len(qs)} questions: {cats}",
        )

        # 6. answer evaluation (structured rubric)
        if qs:
            r = client.post(
                f"/api/sessions/{sid}/interview/answer",
                json={
                    "question_id": qs[0]["id"],
                    "answer": "At Nexloop I profiled the FastAPI platform, found DB "
                              "waits dominated, added Redis caching and tuned "
                              "indexes, dropping p95 from 820ms to 140ms.",
                },
            )
            ok = r.status_code == 200
            ev = r.json() if ok else {}
            expected_overall = round(
                8 * 0.30 + 8 * 0.25 + 7 * 0.15 + 7 * 0.15 + 8 * 0.15, 2
            )
            check(
                "structured answer evaluation",
                ok and ev.get("overall") == expected_overall,
                r.text[:250] if not ok else f"overall={ev.get('overall')} (expected {expected_overall})",
            )

            # 7. report
            r = client.get(f"/api/sessions/{sid}/interview/report")
            rep = r.json() if r.status_code == 200 else {}
            check(
                "interview report",
                rep.get("answered") == 1 and rep.get("average_overall") is not None,
                f"answered={rep.get('answered')} avg={rep.get('average_overall')}",
            )

        # 8. resume edits -> explicit human approval -> PDF export
        r = client.get(f"/api/sessions/{sid}/resume/edits")
        ok = r.status_code == 200
        edits = r.json() if ok else {}
        check(
            "edits seeded pending approval",
            ok and edits.get("status") == "pending_approval" and len(edits.get("bullets", [])) == 3,
            r.text[:200] if not ok else f"status={edits.get('status')} bullets={len(edits.get('bullets', []))}",
        )

        # user tweaks wording -> PUT back to pending
        bullets = edits.get("bullets", [])
        if bullets:
            bullets[0]["revised"] = bullets[0]["revised"] + " (verified in staging)"
            r = client.put(
                f"/api/sessions/{sid}/resume/edits", json={"bullets": bullets}
            )
            check(
                "PUT edited bullets -> pending_approval",
                r.status_code == 200 and r.json()["status"] == "pending_approval",
                r.text[:200],
            )

        # approval gate
        r = client.post(f"/api/sessions/{sid}/resume/edits/approve")
        ok = r.status_code == 200
        check(
            "human approval gate",
            ok and r.json().get("status") == "exported" and r.json().get("approved_at"),
            r.text[:250] if not ok else f"status={r.json()['status']}",
        )

        r = client.get(f"/api/sessions/{sid}/resume/export")
        is_pdf = r.status_code == 200 and r.content[:5] == b"%PDF-"
        check(
            "PDF export download",
            is_pdf,
            f"{len(r.content)} bytes" if is_pdf else r.text[:200],
        )

        # verify the approved wording actually landed in the PDF text
        if is_pdf:
            import pymupdf

            doc = pymupdf.open(stream=r.content, filetype="pdf")
            text = "".join(p.get_text("text") for p in doc)
            doc.close()
            check(
                "approved wording inside PDF",
                "verified in staging" in text and "Priya Sharma" in text,
                "marker found" if "verified in staging" in text else "marker missing",
            )

        # export must be impossible before approval on a fresh session
        r2 = client.post(
            "/api/sessions",
            files={
                "resume": ("resume.pdf", resume_path.read_bytes(), "application/pdf"),
                "job_description": ("jd.pdf", jd_path.read_bytes(), "application/pdf"),
            },
        )
        sid2 = r2.json()["id"]
        r = client.get(f"/api/sessions/{sid2}/resume/export")
        check(
            "export blocked without approval",
            r.status_code == 404,
            f"status={r.status_code}",
        )

    return _summary()


def _summary() -> int:
    print("\n" + "=" * 64)
    for name, status, detail in results:
        print(f"  {status:4} {name}")
    fails = sum(1 for _, s, _ in results if s == "FAIL")
    print("=" * 64)
    print(f"  {len(results)} checks, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
