"""Streamlit frontend for the Job Assistant Platform.

Navigation matches the target design: dark sidebar with profile header and
six sections — Dashboard, Analysis, My Resumes, Job Postings, Reports,
Settings. All API calls happen server-side via `requests`.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API = os.environ.get("STREAMLIT_API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 240

st.set_page_config(
    page_title="Job Assistant Platform",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "📊 Dashboard",
    "📈 Analysis",
    "📄 My Resumes",
    "💼 Job Postings",
    "📑 Reports",
    "⚙️ Settings",
]

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def api(method: str, path: str, **kwargs):
    kwargs.setdefault("timeout", TIMEOUT)
    try:
        resp = requests.request(method, API + path, **kwargs)
    except requests.RequestException as exc:
        raise RuntimeError(f"Cannot reach API at {API}: {exc}") from exc
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:  # noqa: BLE001
            detail = resp.text
        if isinstance(detail, (dict, list)):
            detail = str(detail)
        raise RuntimeError(f"API {resp.status_code}: {detail}")
    if "application/json" in resp.headers.get("content-type", ""):
        return resp.json()
    return resp


def init_state() -> None:
    defaults = {
        "session_id": None,
        "session_info": None,
        "analysis": None,
        "messages": [],
        "questions": [],
        "evaluations": {},
        "edit_bullets": None,
        "export_ready": False,
        "health": None,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def chip(text: str, color: str = "#e8eef7") -> str:
    return (
        f'<span style="background:{color};padding:3px 9px;margin:2px 4px 2px 0;'
        f'border-radius:11px;font-size:0.85em;display:inline-block;">{text}</span>'
    )


def load_session_state(sid: str) -> None:
    """Reset all per-session state when opening a (possibly different) session."""
    st.session_state.session_id = sid
    st.session_state.session_info = api("GET", f"/api/sessions/{sid}")
    try:
        st.session_state.analysis = api("GET", f"/api/sessions/{sid}/analysis")
    except RuntimeError:
        st.session_state.analysis = None
    try:
        rows = api("GET", f"/api/sessions/{sid}/messages")
        st.session_state.messages = [
            {"role": "user" if m["role"] == "human" else "assistant",
             "content": m["content"]}
            for m in rows
        ]
    except RuntimeError:
        st.session_state.messages = []
    try:
        st.session_state.questions = api(
            "GET", f"/api/sessions/{sid}/interview/questions"
        )
    except RuntimeError:
        st.session_state.questions = []
    st.session_state.evaluations = {}
    try:
        edits = api("GET", f"/api/sessions/{sid}/resume/edits")
        st.session_state.edit_bullets = edits.get("bullets", [])
        st.session_state.export_ready = edits.get("status") == "exported"
    except RuntimeError:
        st.session_state.edit_bullets = None
        st.session_state.export_ready = False


def goto(page: str) -> None:
    st.session_state.nav_page = page
    st.rerun()


def need_session() -> str | None:
    sid = st.session_state.session_id
    if not sid:
        st.info("No active posting yet — create one on the **Dashboard** page.")
        if st.button("⬆️ Go to Dashboard"):
            goto("📊 Dashboard")
        return None
    return sid


# ---------------------------------------------------------------------------
# shared renderers
# ---------------------------------------------------------------------------


def render_score(score: float) -> None:
    if score >= 75:
        color, verdict = "#22c55e", "Strong match"
    elif score >= 55:
        color, verdict = "#f59e0b", "Moderate match"
    else:
        color, verdict = "#ef4444", "Weak match"
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(
            f"<h1 style='color:{color};margin:0;'>{score:.1f}<span "
            f"style='font-size:0.45em;color:#888;'>/100</span></h1>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**{verdict}**")
    with c2:
        st.progress(min(score / 100.0, 1.0))
        st.caption(
            "Weighted: 70% required skills + 30% preferred skills, "
            "mildly scaled by years of experience. Fully deterministic."
        )


def render_analysis(a: dict) -> None:
    st.subheader("🎯 Skill Match")
    render_score(float(a["match_score"]))

    sm = a.get("skill_match") or {}
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("✅ Required matched", len(sm.get("matched_required", [])))
    g2.metric("➕ Preferred matched", len(sm.get("matched_preferred", [])))
    g3.metric("❌ Required missing", len(sm.get("missing_required", [])))
    g4.metric("🧩 Gaps found", len(a.get("gaps", [])))
    st.caption(sm.get("rationale", ""))

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**Matched required skills**")
        st.markdown(
            "".join(chip(s, "#dcfce7") for s in sm.get("matched_required", []))
            or "_none_",
            unsafe_allow_html=True,
        )
        st.markdown("**Matched preferred skills**")
        st.markdown(
            "".join(chip(s, "#e0f2fe") for s in sm.get("matched_preferred", []))
            or "_none_",
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown("**Missing required skills**")
        st.markdown(
            "".join(chip(s, "#fee2e2") for s in sm.get("missing_required", []))
            or "_none_",
            unsafe_allow_html=True,
        )
        st.markdown("**Missing preferred skills**")
        st.markdown(
            "".join(chip(s, "#fef3c7") for s in sm.get("missing_preferred", []))
            or "_none_",
            unsafe_allow_html=True,
        )

    if a.get("summary_text"):
        st.info(a["summary_text"])

    if a.get("gaps"):
        st.subheader("🔍 Experience & Skill Gaps")
        st.dataframe(
            [
                {
                    "Area": g.get("area", ""),
                    "Severity": g.get("severity", ""),
                    "Detail": g.get("detail", ""),
                }
                for g in a["gaps"]
            ],
            use_container_width=True,
            hide_index=True,
        )

    if a.get("suggestions"):
        st.subheader("✏️ Suggested Resume Improvements")
        st.caption(
            "Rewrites only — nothing is invented. Edit any revised bullet, "
            "then **Save edits** to send them to the approval queue."
        )
        revised = []
        for i, s in enumerate(a["suggestions"]):
            with st.expander(
                f"Bullet {s.get('index', i) + 1} · {s.get('section', 'experience')}"
            ):
                st.markdown(f"**Original:** {s.get('original', '')}")
                new = st.text_area(
                    "Revised (editable)",
                    value=s.get("revised", ""),
                    key=f"rev_{i}",
                    height=80,
                )
                st.caption(f"💡 {s.get('rationale', '')}")
                revised.append(
                    {
                        "index": s.get("index", i),
                        "section": s.get("section", "experience"),
                        "original": s.get("original", ""),
                        "revised": new,
                    }
                )
        st.session_state.edit_bullets = revised
        if st.button("💾 Save edits (→ pending human approval)", type="primary"):
            sid = st.session_state.session_id
            try:
                api(
                    "PUT",
                    f"/api/sessions/{sid}/resume/edits",
                    json={"bullets": revised},
                )
                st.success("Saved as **pending_approval** — approve on the My Resumes page.")
            except RuntimeError as exc:
                st.error(str(exc))


def render_chat() -> None:
    """AI assistant chat (LangGraph agent) — used on the Dashboard."""
    sid = st.session_state.session_id
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("tools"):
                st.caption(
                    "🔧 " + " · ".join(
                        f"`{t['tool']}`" + (" ⚠️" if t["status"] != "ok" else "")
                        for t in m["tools"]
                    )
                )

    prompt = st.chat_input(
        "Ask about your fit · missing skills · interview prep · resume edits…"
    )
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Agent is planning and calling tools…"):
                try:
                    resp = api(
                        "POST",
                        f"/api/sessions/{sid}/chat",
                        json={"message": prompt},
                    )
                except RuntimeError as exc:
                    resp = {"reply": f"⚠️ {exc}", "tool_events": []}
                    st.error(resp["reply"])
            st.markdown(resp.get("reply", ""))
            evs = resp.get("tool_events") or []
            if evs:
                st.caption(
                    "🔧 " + " · ".join(
                        f"`{e['tool']}`" + (" ⚠️" if e["status"] != "ok" else "")
                        for e in evs
                    )
                )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": resp.get("reply", ""),
                "tools": resp.get("tool_events") or [],
            }
        )
        st.rerun()


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------


def page_dashboard() -> None:
    st.header("📊 Dashboard")
    sid = st.session_state.session_id

    if not sid:
        st.markdown("### 👋 Welcome to Job Assistant Platform")
        st.write(
            "Upload your **resume** and a **job description** to start the "
            "full pipeline: fit analysis → interview prep → resume tailoring."
        )
        c1, c2 = st.columns(2)
        with c1:
            resume_file = st.file_uploader("Resume PDF", type=["pdf"], key="up_resume")
        with c2:
            jd_file = st.file_uploader(
                "Job Description PDF", type=["pdf"], key="up_jd"
            )
        if st.button(
            "🚀 Create session", type="primary",
            disabled=not (resume_file and jd_file),
        ):
            if not resume_file or not jd_file:
                st.warning("Both PDFs are required.")
            else:
                with st.spinner("Extracting text, chunking, embedding for RAG…"):
                    try:
                        resp = api(
                            "POST",
                            "/api/sessions",
                            files={
                                "resume": (resume_file.name, resume_file.getvalue(),
                                           "application/pdf"),
                                "job_description": (jd_file.name, jd_file.getvalue(),
                                                    "application/pdf"),
                            },
                        )
                    except RuntimeError as exc:
                        st.error(str(exc))
                    else:
                        load_session_state(resp["id"])
                        st.success(
                            f"Session ready! Extracted "
                            f"{resp['resume_chars']:,} chars (resume) and "
                            f"{resp['jd_chars']:,} chars (JD). RAG index built."
                        )
                        st.rerun()
        st.caption(
            "No PDFs handy? Try `samples/resume.pdf` and "
            "`samples/job_description.pdf` from the project folder."
        )
        return

    info = st.session_state.session_info or {}
    analysis = st.session_state.analysis
    qs = st.session_state.questions
    answered = len(st.session_state.evaluations) or sum(
        1 for q in qs if q.get("answered")
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Match score",
        f"{analysis['match_score']:.1f}/100" if analysis else "—",
        help="Run the Analysis page to compute",
    )
    c2.metric("Gaps found", len(analysis["gaps"]) if analysis else "—")
    c3.metric(
        "Interview progress",
        f"{answered}/{len(qs)}" if qs else "—",
        help="Generate questions on the Reports page",
    )
    c4.metric(
        "Resume export",
        "✅ Exported" if st.session_state.export_ready else "⏳ Not exported",
    )

    st.caption(
        f"Session `{sid[:8]}` · 📄 {info.get('resume_filename', '')} "
        f"({info.get('resume_pages', '?')}p) · 📋 {info.get('jd_filename', '')} "
        f"({info.get('jd_pages', '?')}p) · status **{info.get('status', '?')}**"
    )

    if analysis:
        st.progress(min(float(analysis["match_score"]) / 100.0, 1.0))
        if analysis.get("summary_text"):
            st.caption(analysis["summary_text"])
    else:
        st.warning(
            "No analysis yet — open the **Analysis** page to compute your "
            "fit score for this posting."
        )

    st.divider()
    st.subheader("🤖 AI Assistant")
    st.caption(
        "The LangGraph agent decides which tools to call: document search, "
        "analysis, question generation, answer evaluation, resume edits."
    )
    render_chat()


def page_analysis() -> None:
    st.header("📈 Analysis")
    sid = need_session()
    if not sid:
        return

    analysis = st.session_state.analysis
    if analysis is None:
        st.caption("No analysis yet for this posting.")
        if st.button("🧮 Run full analysis", type="primary"):
            with st.spinner(
                "Parsing resume & JD → scoring skills → RAG-grounded gaps "
                "→ bullet suggestions (30–60s)…"
            ):
                try:
                    analysis = api("POST", f"/api/sessions/{sid}/analyze?force=true")
                except RuntimeError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.analysis = analysis
                    try:
                        edits = api("GET", f"/api/sessions/{sid}/resume/edits")
                        st.session_state.edit_bullets = edits.get("bullets")
                    except RuntimeError:
                        pass
                    st.rerun()
    else:
        if st.button("↻ Re-run analysis"):
            with st.spinner("Re-analysing…"):
                try:
                    st.session_state.analysis = api(
                        "POST", f"/api/sessions/{sid}/analyze?force=true"
                    )
                    st.rerun()
                except RuntimeError as exc:
                    st.error(str(exc))
        render_analysis(analysis)


def page_resumes() -> None:
    st.header("📄 My Resumes")
    sid = need_session()
    if not sid:
        return

    st.caption(
        "Flow: **save edits → human approval → PDF export**. "
        "The PDF can never be generated without an explicit approval click."
    )

    if st.session_state.edit_bullets is None:
        try:
            edits = api("GET", f"/api/sessions/{sid}/resume/edits")
            st.session_state.edit_bullets = edits.get("bullets", [])
            st.session_state.export_ready = edits.get("status") == "exported"
        except RuntimeError:
            if st.session_state.analysis:
                st.session_state.edit_bullets = [
                    {
                        "index": s.get("index", i),
                        "section": s.get("section", "experience"),
                        "original": s.get("original", ""),
                        "revised": s.get("revised", ""),
                    }
                    for i, s in enumerate(
                        st.session_state.analysis.get("suggestions", [])
                    )
                ]
            else:
                st.session_state.edit_bullets = []

    bullets = st.session_state.edit_bullets or []
    if not bullets:
        st.info("No suggested edits yet — run the **Analysis** page first.")
        if st.button("📈 Go to Analysis"):
            goto("📈 Analysis")
        return

    final = []
    for i, b in enumerate(bullets):
        with st.expander(
            f"Bullet {b.get('index', i) + 1} · original below", expanded=(i == 0)
        ):
            st.markdown(f"**Original:** {b.get('original', '')}")
            new = st.text_area(
                "Final wording", value=b.get("revised", ""),
                key=f"final_{i}", height=80,
            )
            final.append({**b, "revised": new})
    st.session_state.edit_bullets = final

    b1, b2 = st.columns(2)
    with b1:
        if st.button("💾 Save draft", use_container_width=True):
            try:
                api(
                    "PUT",
                    f"/api/sessions/{sid}/resume/edits",
                    json={"bullets": final},
                )
                st.success("Saved — status **pending_approval**.")
            except RuntimeError as exc:
                st.error(str(exc))
    with b2:
        if st.button(
            "✅ Approve & Generate PDF", type="primary", use_container_width=True
        ):
            with st.spinner("Human approval recorded → rendering PDF…"):
                try:
                    out = api("POST", f"/api/sessions/{sid}/resume/edits/approve")
                except RuntimeError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.export_ready = True
                    st.success(f"Approved → PDF ready ({out.get('approved_at')}).")
                    st.rerun()

    if st.session_state.export_ready:
        try:
            pdf = api("GET", f"/api/sessions/{sid}/resume/export")
            st.download_button(
                "⬇️ Download approved resume PDF",
                data=pdf.content,
                file_name=f"resume_{sid[:8]}.pdf",
                mime="application/pdf",
                type="primary",
            )
        except RuntimeError:
            st.session_state.export_ready = False


def page_jobs() -> None:
    st.header("💼 Job Postings")
    sid = st.session_state.session_id
    analysis = st.session_state.analysis
    info = st.session_state.session_info or {}

    st.subheader("Current posting")
    if analysis:
        jd = analysis.get("jd_requirements") or {}
        with st.container(border=True):
            st.markdown(f"### {jd.get('title') or 'Target role'}")
            st.caption(
                f"{jd.get('company') or '—'} · min experience: "
                f"{jd.get('min_years', 0)} yrs"
            )
            k1, k2 = st.columns(2)
            with k1:
                st.markdown("**Required skills**")
                st.markdown(
                    "".join(chip(s, "#fee2e2") for s in jd.get("required_skills", []))
                    or "_none listed_",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown("**Preferred skills**")
                st.markdown(
                    "".join(chip(s, "#fef3c7") for s in jd.get("preferred_skills", []))
                    or "_none listed_",
                    unsafe_allow_html=True,
                )
            if jd.get("responsibilities"):
                st.markdown("**Responsibilities**")
                for r in jd["responsibilities"]:
                    st.markdown(f"- {r}")
            if jd.get("keywords"):
                st.markdown("**Screening keywords**")
                st.markdown(
                    "".join(chip(k, "#e0f2fe") for k in jd["keywords"]),
                    unsafe_allow_html=True,
                )
    elif info:
        st.info(
            f"📄 {info.get('jd_filename', 'Job description')} uploaded "
            f"({info.get('jd_pages', '?')} pages). Run the **Analysis** page "
            "to extract structured requirements."
        )
        if st.button("📈 Go to Analysis"):
            goto("📈 Analysis")
    else:
        st.info("No active posting — create one on the **Dashboard**.")
        if st.button("⬆️ Go to Dashboard"):
            goto("📊 Dashboard")
        return

    st.divider()
    st.subheader("All postings")
    try:
        sessions = api("GET", "/api/sessions").get("sessions", [])
    except RuntimeError as exc:
        st.error(str(exc))
        return
    if not sessions:
        st.caption("Nothing here yet.")
        return

    labels = {
        f"📋 {s['jd_filename']} · {s['id'][:8]} · "
        f"{str(s['created_at'])[:10]} · {s['status']}": s["id"]
        for s in sessions
    }
    choice = st.selectbox("Open a posting", list(labels.keys()))
    target = labels[choice]
    if st.button("↗ Open selected", disabled=(target == sid)):
        with st.spinner("Loading session…"):
            load_session_state(target)
        st.rerun()
    if target == sid:
        st.caption("← this is the currently open posting")

    st.dataframe(
        [
            {
                "Session": s["id"][:8],
                "Job description": s["jd_filename"],
                "Created": str(s["created_at"])[:16],
                "Status": s["status"],
            }
            for s in sessions
        ],
        use_container_width=True,
        hide_index=True,
    )


def page_reports() -> None:
    st.header("📑 Reports")
    sid = need_session()
    if not sid:
        return

    tab_p, tab_r = st.tabs(["🎤 Interview Practice", "📊 Final Report"])

    with tab_p:
        st.caption(
            "Generate a tailored question set, answer it, and get scored "
            "against a structured 5-criterion rubric."
        )
        if st.button("✨ Generate question set", type="primary"):
            if st.session_state.analysis is None:
                st.warning("Run the Analysis first — questions are tailored to it.")
            else:
                with st.spinner("Generating technical + HR questions…"):
                    try:
                        qs = api(
                            "POST",
                            f"/api/sessions/{sid}/interview/questions",
                            json={"technical_count": 5, "hr_count": 3},
                        )
                    except RuntimeError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state.questions = qs
                        st.session_state.evaluations = {}
                        st.success(f"Generated {len(qs)} questions.")
                        st.rerun()

        questions = st.session_state.questions
        if not questions:
            st.caption("No questions yet.")
        else:
            for q in questions:
                tag = "🧠 technical" if q["category"] == "technical" else "🤝 HR"
                done = (
                    "✅"
                    if q.get("answered") or q["id"] in st.session_state.evaluations
                    else "⬜"
                )
                with st.expander(f"{done} {tag} · Q{q['order_index'] + 1}"):
                    st.markdown(f"**{q['question']}**")
                    if q.get("focus_areas"):
                        st.caption("Focus: " + ", ".join(q["focus_areas"]))
                    if st.checkbox("Show ideal answer", key=f"ideal_{q['id']}"):
                        st.caption(q.get("ideal_answer", ""))

            unanswered = [
                q for q in questions
                if q["id"] not in st.session_state.evaluations
            ]
            pool = unanswered or questions
            labels = [
                f"Q{q['order_index'] + 1} [{q['category']}] " + q["question"][:70]
                for q in pool
            ]
            choice = st.selectbox("Answer this question", labels, key="answer_pick")
            q = pool[labels.index(choice)]

            st.markdown(f"**{q['question']}**")
            answer = st.text_area(
                "Your answer", height=160,
                placeholder="Answer as you would in the real interview…",
                key=f"ans_{q['id']}",
            )
            if st.button(
                "📐 Evaluate my answer", type="primary", disabled=not answer.strip()
            ):
                with st.spinner("Scoring against the structured rubric…"):
                    try:
                        out = api(
                            "POST",
                            f"/api/sessions/{sid}/interview/answer",
                            json={"question_id": q["id"], "answer": answer},
                        )
                    except RuntimeError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state.evaluations[q["id"]] = out
                        st.rerun()

            ev_out = st.session_state.evaluations.get(q["id"])
            if ev_out:
                ev = ev_out["evaluation"]
                st.divider()
                st.metric("Overall score", f"{ev_out['overall']:.2f} / 10")
                cols = st.columns(5)
                for col, key, label in zip(
                    cols,
                    ["relevance", "technical_accuracy", "structure",
                     "completeness", "communication"],
                    ["Relevance", "Technical", "Structure", "Complete", "Comm."],
                ):
                    col.metric(label, f"{ev[key]}/10")
                    col.progress(ev[key] / 10)
                if ev.get("strengths"):
                    st.markdown("**✅ Strengths**")
                    for s in ev["strengths"]:
                        st.markdown(f"- {s}")
                if ev.get("improvements"):
                    st.markdown("**💡 Improvements**")
                    for s in ev["improvements"]:
                        st.markdown(f"- {s}")
                with st.expander("Model answer"):
                    st.write(ev.get("model_answer", ""))

    with tab_r:
        if st.button("📊 Build final report"):
            with st.spinner("Aggregating…"):
                try:
                    rep = api("GET", f"/api/sessions/{sid}/interview/report")
                except RuntimeError as exc:
                    st.error(str(exc))
                else:
                    m1, m2, m3 = st.columns(3)
                    m1.metric(
                        "Answered",
                        f"{rep['answered']}/{rep['total_questions']}",
                    )
                    m2.metric(
                        "Average",
                        rep["average_overall"]
                        if rep["average_overall"] is not None
                        else "—",
                    )
                    m3.metric(
                        "By category",
                        ", ".join(f"{k}: {v}" for k, v in rep["by_category"].items())
                        or "—",
                    )
                    if rep["strengths"]:
                        st.markdown(
                            "**Top strengths** · " + " · ".join(rep["strengths"])
                        )
                    if rep["weakest"]:
                        st.markdown(
                            "**Focus areas** · " + " · ".join(rep["weakest"])
                        )
                    if rep["evaluations"]:
                        st.dataframe(
                            [
                                {
                                    "Category": e["category"],
                                    "Question": e["question"][:80],
                                    "Score": e["overall"],
                                }
                                for e in rep["evaluations"]
                            ],
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("Answer some questions in the Practice tab first.")
        else:
            st.caption(
                "Answer at least one interview question, then build the report."
            )


def page_settings() -> None:
    st.header("⚙️ Settings")

    st.subheader("🧠 LLM connection")
    try:
        health = api("GET", "/health")
        st.session_state.health = health
    except RuntimeError as exc:
        st.error(str(exc))
        health = st.session_state.health or {}

    if health:
        k1, k2, k3 = st.columns(3)
        k1.metric("Status", health.get("status", "?"))
        k2.metric("Provider", health.get("provider", "?").upper())
        k3.metric(
            "API key",
            "✅ configured" if health.get("llm_configured") else "❌ missing",
        )
        st.caption(f"Database: `{health.get('database', '?')}` · API: `{API}`")
        if not health.get("llm_configured"):
            st.warning(
                "Set `OPENAI_API_KEY` or `GEMINI_API_KEY` in `.env` "
                "(see `.env.example`), then restart the API server."
            )
        if st.button("↻ Refresh status"):
            st.rerun()

    st.divider()
    st.subheader("🔗 Links")
    st.markdown(
        f"- [API documentation (Swagger)]({API}/docs)\n"
        f"- [Health check]({API}/health)"
    )

    st.divider()
    st.subheader("🗂 Current session")
    sid = st.session_state.session_id
    info = st.session_state.session_info or {}
    if sid:
        st.code(f"{sid}", language=None)
        st.caption(
            f"{info.get('resume_filename', '')} + {info.get('jd_filename', '')} "
            f"· status {info.get('status', '?')}"
        )
        if st.button("🔄 Start over (clear this session)"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()
    else:
        st.caption("No active session.")

    st.divider()
    st.subheader("ℹ️ About")
    st.caption(
        "**Job Assistant Platform** v1.0 — agentic AI job application "
        "assistant.\n\nStack: Python · FastAPI · LangGraph · PyMuPDF · "
        "PostgreSQL/SQLite · Streamlit · Docker.\n\n"
        "Features: RAG over resume + JD · tool-calling agent · deterministic "
        "skill-match scoring · structured interview evaluation · "
        "human-approved resume export."
    )


# ---------------------------------------------------------------------------
# sidebar + routing
# ---------------------------------------------------------------------------

init_state()

st.markdown(
    """
<style>
[data-testid="stSidebar"] {
    background-color: #131b2b;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
    color: #a9b7cc;
}
[data-testid="stSidebar"] [data-baseweb="radio"] label > div {
    color: #93a4bd !important;
    font-size: 15px !important;
    padding: 7px 10px !important;
    border-radius: 8px !important;
    transition: background-color .15s;
}
[data-testid="stSidebar"] [data-baseweb="radio"] input:checked + div {
    background-color: #26344b !important;
    color: #f8fafc !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-baseweb="radio"] input {
    accent-color: #3b82f6;
}
[data-testid="stSidebar"] [data-testid="stChatInput"] {
    background-color: #1c2740;
}
</style>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        "<div style='color:#f8fafc;font-size:17px;font-weight:700;"
        "padding:2px 0 2px;'>📋 Job Assistant Platform</div>",
        unsafe_allow_html=True,
    )

    # profile header (mirrors the target design)
    candidate = "Job Seeker"
    if st.session_state.analysis:
        candidate = (
            (st.session_state.analysis.get("resume_profile") or {}).get("name")
            or candidate
        )
    initials = "".join(w[0] for w in candidate.split()[:2]).upper() or "JS"
    health = st.session_state.health or {}
    status_color = "#4ade80" if health.get("llm_configured") else "#f87171"
    st.markdown(
        f"""
<div style="display:flex;align-items:center;gap:10px;padding:6px 0 10px;">
  <div style="width:38px;height:38px;border-radius:50%;
              background:linear-gradient(135deg,#3b82f6,#6366f1);
              display:flex;align-items:center;justify-content:center;
              color:white;font-weight:700;font-size:14px;flex-shrink:0;">
    {initials}
  </div>
  <div style="line-height:1.25;">
    <div style="color:#e2e8f0;font-weight:600;font-size:14px;">{candidate}</div>
    <div style="color:{status_color};font-size:12px;">● Profile Status</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.radio(
        "Menu",
        PAGES,
        label_visibility="collapsed",
        key="nav_page",
    )

    st.divider()
    sid = st.session_state.session_id
    if sid:
        st.caption(f"Active posting: `{sid[:8]}`")
        if st.session_state.analysis:
            st.caption(
                f"Match: **{st.session_state.analysis['match_score']:.1f}/100**"
            )
    else:
        st.caption("No active posting")
    st.caption("RAG · LangGraph agent · structured scoring · approved export")

# health fetch (after sidebar so the status dot has data on first render)
if st.session_state.health is None:
    try:
        st.session_state.health = api("GET", "/health")
    except RuntimeError:
        st.session_state.health = {}

page = st.session_state.get("nav_page", PAGES[0])
if page == "📈 Analysis":
    page_analysis()
elif page == "📄 My Resumes":
    page_resumes()
elif page == "💼 Job Postings":
    page_jobs()
elif page == "📑 Reports":
    page_reports()
elif page == "⚙️ Settings":
    page_settings()
else:
    page_dashboard()
