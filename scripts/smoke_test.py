"""End-to-end smoke test against a running API.

    python scripts/smoke_test.py [base_url]

Covers: health -> upload -> analysis -> agent chat -> questions -> answer ->
report -> edits -> approve -> export. LLM-dependent steps report a clean
SKIP/FAIL when no API key is configured.
"""

from __future__ import annotations

import sys
from pathlib import Path

import requests

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
SAMPLES = Path(__file__).resolve().parent.parent / "samples"

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
results: list[tuple[str, str, str]] = []


def check(name: str, status: str, detail: str = "") -> None:
    results.append((name, status, detail))
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))


def main() -> int:
    # 1. health
    try:
        h = requests.get(f"{BASE}/health", timeout=10).json()
        check("health", PASS, f"provider={h['provider']} llm={h['llm_configured']}")
    except Exception as exc:  # noqa: BLE001
        check("health", FAIL, str(exc))
        _summary()
        return 1

    llm = h.get("llm_configured", False)

    # 2. upload
    resume = SAMPLES / "resume.pdf"
    jd = SAMPLES / "job_description.pdf"
    if not resume.exists() or not jd.exists():
        check("sample PDFs", FAIL, "run: python scripts/make_sample_pdfs.py")
        _summary()
        return 1
    try:
        r = requests.post(
            f"{BASE}/api/sessions",
            files={
                "resume": ("resume.pdf", resume.read_bytes(), "application/pdf"),
                "job_description": ("jd.pdf", jd.read_bytes(), "application/pdf"),
            },
            timeout=60,
        )
        r.raise_for_status()
        s = r.json()
        sid = s["id"]
        check(
            "upload+extract+RAG index",
            PASS,
            f"session={sid[:8]} resume={s['resume_chars']}ch/{s['resume_pages']}p "
            f"jd={s['jd_chars']}ch/{s['jd_pages']}p",
        )
    except Exception as exc:  # noqa: BLE001
        check("upload+extract+RAG index", FAIL, str(exc))
        _summary()
        return 1

    # 3. analysis
    try:
        r = requests.post(f"{BASE}/api/sessions/{sid}/analyze?force=true", timeout=300)
        if r.status_code == 503:
            check("analysis", SKIP, r.json().get("detail", "")[:120])
        else:
            r.raise_for_status()
            a = r.json()
            check(
                "analysis",
                PASS,
                f"score={a['match_score']} gaps={len(a['gaps'])} "
                f"suggestions={len(a['suggestions'])}",
            )
    except Exception as exc:  # noqa: BLE001
        check("analysis", FAIL, str(exc))

    # 4. agent chat (exercises LangGraph tool loop)
    try:
        r = requests.post(
            f"{BASE}/api/sessions/{sid}/chat",
            json={"message": "What is my skill match score, and which required skills am I missing?"},
            timeout=300,
        )
        if r.status_code == 503:
            check("agent chat", SKIP, "no LLM key")
        else:
            r.raise_for_status()
            c = r.json()
            tools = ",".join(t["tool"] for t in c.get("tool_events", [])) or "none"
            check("agent chat", PASS, f"tools=[{tools}] reply={c['reply'][:90]!r}")
    except Exception as exc:  # noqa: BLE001
        check("agent chat", FAIL, str(exc))

    # 5. interview questions
    questions: list[dict] = []
    try:
        r = requests.post(
            f"{BASE}/api/sessions/{sid}/interview/questions",
            json={"technical_count": 3, "hr_count": 2},
            timeout=300,
        )
        if r.status_code in (400, 503):
            check("interview questions", SKIP, str(r.json().get("detail"))[:120])
        else:
            r.raise_for_status()
            questions = r.json()
            check("interview questions", PASS, f"{len(questions)} generated")
    except Exception as exc:  # noqa: BLE001
        check("interview questions", FAIL, str(exc))

    # 6. answer evaluation
    if questions:
        try:
            q = questions[0]
            r = requests.post(
                f"{BASE}/api/sessions/{sid}/interview/answer",
                json={
                    "question_id": q["id"],
                    "answer": "In my current role I architected a FastAPI platform "
                              "serving 12M requests/day; I cut p95 latency from "
                              "820ms to 140ms by adding Redis caching and tuning "
                              "PostgreSQL indexes, verified with load tests.",
                },
                timeout=300,
            )
            if r.status_code == 503:
                check("answer evaluation", SKIP, "no LLM key")
            else:
                r.raise_for_status()
                a = r.json()
                check("answer evaluation", PASS, f"overall={a['overall']}")
        except Exception as exc:  # noqa: BLE001
            check("answer evaluation", FAIL, str(exc))

        # 7. report
        try:
            r = requests.get(f"{BASE}/api/sessions/{sid}/interview/report", timeout=30)
            r.raise_for_status()
            rep = r.json()
            check(
                "interview report",
                PASS,
                f"answered={rep['answered']}/{rep['total_questions']} "
                f"avg={rep['average_overall']}",
            )
        except Exception as exc:  # noqa: BLE001
            check("interview report", FAIL, str(exc))

    # 8. resume edits -> approve -> export (works without LLM if analysis exists)
    if llm:
        try:
            r = requests.get(f"{BASE}/api/sessions/{sid}/resume/edits", timeout=30)
            if r.status_code == 404:
                check("resume edits", SKIP, "no suggestions seeded")
            else:
                r.raise_for_status()
                edits = r.json()
                check("resume edits", PASS, f"status={edits['status']} bullets={len(edits['bullets'])}")

                r = requests.post(
                    f"{BASE}/api/sessions/{sid}/resume/edits/approve", timeout=60
                )
                r.raise_for_status()
                check("human approval + PDF export", PASS, r.json()["status"])

                r = requests.get(f"{BASE}/api/sessions/{sid}/resume/export", timeout=30)
                r.raise_for_status()
                ok = r.content[:5] == b"%PDF-"
                check("download exported PDF", PASS if ok else FAIL,
                      f"{len(r.content)} bytes")
        except Exception as exc:  # noqa: BLE001
            check("resume export flow", FAIL, str(exc))
    else:
        check("resume export flow", SKIP, "requires LLM key + analysis")

    return _summary()


def _summary() -> int:
    print("\n" + "=" * 60)
    for name, status, detail in results:
        print(f"  {status:4} {name}")
    fails = sum(1 for _, s, _ in results if s == FAIL)
    print("=" * 60)
    print(f"  {len(results)} checks, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
