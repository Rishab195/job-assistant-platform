"""Job Assistant Platform — NiceGUI frontend.

A real web UI (Vue/Tailwind under the hood) talking to the same FastAPI
backend as the Streamlit version. Pages: Dashboard, Analysis, My Resumes,
Job Postings, Reports, Settings.

Updates vs. the Streamlit UI:
* uploads accept PDF, DOCX and TXT — the JD can also be pasted as text
* analysis runs automatically right after a session is created (no
  navigation to the Analysis page needed)
* the sidebar profile header shows the candidate's real name (parsed from
  the resume) with an initials avatar as soon as the resume is processed
"""

from __future__ import annotations

import asyncio
import html
from html import escape as html_escape
import inspect
import os
from typing import Any

import requests
from nicegui import app, context, run, ui

# Full Material Icons font (bundled + preloaded so icon ligatures never race
# first paint — raw "add_box"/"chevron_left" text otherwise flickers in).
app.add_static_files("/job-static", os.path.join(os.path.dirname(os.path.abspath(__file__)), "static"))

API = os.environ.get("NICEGUI_API_URL", os.environ.get("STREAMLIT_API_URL",
                    "http://localhost:8000")).rstrip("/")
TIMEOUT = 300

PAGES = [
    ("📊", "Dashboard", "/"),
    ("📈", "Analysis", "/analysis"),
    ("📄", "My Resumes", "/resumes"),
    ("💼", "Job Postings", "/jobs"),
    ("📑", "Reports", "/reports"),
    ("⚙️", "Settings", "/settings"),
]

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _api_sync(method: str, path: str, **kwargs: Any) -> Any:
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
        raise RuntimeError(f"API {resp.status_code}: {detail}")
    if "application/json" in resp.headers.get("content-type", ""):
        return resp.json()
    return resp


async def api(method: str, path: str, **kwargs: Any) -> Any:
    return await run.io_bound(_api_sync, method, path, **kwargs)


def tab_get(key: str, default: Any = None) -> Any:
    try:
        return app.storage.tab.get(key, default)
    except Exception:  # noqa: BLE001 - storage not ready
        return default


def tab_set(**kwargs: Any) -> None:
    try:
        for k, v in kwargs.items():
            app.storage.tab[k] = v
        print(f"[UI] tab_set ok: {list(kwargs)}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[UI] tab_set FAILED: {exc!r}", flush=True)


async def _read_upload(file: Any) -> bytes:
    """Read an UploadedFile's bytes (works across NiceGUI versions)."""
    content = getattr(file, "content", None)
    if isinstance(content, (bytes, bytearray)):
        return bytes(content)
    reader = getattr(file, "read", None)
    if callable(reader):
        result = reader()
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, (bytes, bytearray)):
            return bytes(result)
    return b""


def initials(name: str) -> str:
    parts = [w for w in (name or "").split() if w]
    return "".join(w[0] for w in parts[:2]).upper() or "JS"


def score_color(score: float) -> str:
    if score >= 75:
        return "#22c55e"
    if score >= 55:
        return "#f59e0b"
    return "#ef4444"


def score_verdict(score: float, ats: bool = False) -> str:
    if ats:
        if score >= 75:
            return "ATS-ready"
        if score >= 55:
            return "Needs polish"
        return "Needs work"
    if score >= 75:
        return "Strong match"
    if score >= 55:
        return "Moderate match"
    return "Weak match"


async def load_session(sid: str) -> None:
    """Pull a session's state (session, analysis, chat, edits) into storage."""
    sess = await api("GET", f"/api/sessions/{sid}")
    try:
        analysis = await api("GET", f"/api/sessions/{sid}/analysis")
    except RuntimeError:
        analysis = None
    try:
        rows = await api("GET", f"/api/sessions/{sid}/messages")
        messages = [
            {"role": "user" if m["role"] == "human" else "assistant",
             "content": m["content"], "tools": m.get("tool_calls") or []}
            for m in rows
        ]
    except RuntimeError:
        messages = []
    try:
        edits = await api("GET", f"/api/sessions/{sid}/resume/edits")
        bullets = edits.get("bullets", [])
        exported = edits.get("status") == "exported"
    except RuntimeError:
        bullets, exported = [], False

    name = ""
    if analysis:
        name = ((analysis.get("resume_profile") or {}).get("name") or "")
    tab_set(
        sid=sid,
        session=sess,
        analysis=analysis,
        messages=messages,
        edits=bullets,
        export_ready=exported,
        candidate_name=name or tab_get("candidate_name", ""),
        questions=tab_get("questions", []) if tab_get("sid") == sid else [],
        evaluations={},
    )


# ---------------------------------------------------------------------------
# shared layout
# ---------------------------------------------------------------------------

CSS = """<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<link rel="preload" href="/job-static/material-icons.woff2" as="font" type="font/woff2" crossorigin>
<style>
  @font-face {
    font-family: "JobIcons";
    src: url("/job-static/material-icons.woff2") format("woff2");
    font-weight: 400;
    font-style: normal;
    font-display: block;
  }
  /* icon subtrees excluded: ligature text lives in an unclassed <span> inside
     <i class="material-icons">, and a plain * rule overrides the icon font on
     that span (rendering raw words like "add_box") */
  /* icon subtrees excluded (single line: newlines inside a selector are descendant combinators!) */
  *:not(.material-icons):not(.material-icons *):not(.material-icons-outlined):not(.material-icons-outlined *):not(.material-icons-round):not(.material-icons-round *):not(.material-icons-sharp):not(.material-icons-sharp *):not(.material-symbols-outlined):not(.material-symbols-outlined *):not(.material-symbols-rounded):not(.material-symbols-rounded *):not(.material-symbols-sharp):not(.material-symbols-sharp *) {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  }
  body { background: #f4f6fa; margin: 0; }
  .layout { display: flex; height: 100vh; overflow: hidden; }
  .sidebar {
    width: 300px; min-width: 300px; background: #131b2b; color: #a9b7cc;
    padding: 22px 16px; box-sizing: border-box;
    display: flex; flex-direction: column; overflow-y: auto;
  }
  .brand { color: #f8fafc; font-size: 17px; font-weight: 700; margin-bottom: 16px; }
  .profile { display: flex; align-items: center; gap: 10px; padding: 4px 2px 14px; }
  .avatar {
    width: 40px; height: 40px; border-radius: 50%;
    background: linear-gradient(135deg,#3b82f6,#6366f1);
    display: flex; align-items: center; justify-content: center;
    color: white; font-weight: 700; font-size: 14px; flex-shrink: 0;
  }
  .pname { color: #e2e8f0; font-weight: 600; font-size: 14px; line-height: 1.3;
           max-width: 180px; overflow: hidden; text-overflow: ellipsis;
           white-space: nowrap; }
  .pstatus { color: #4ade80; font-size: 12px; }
  .menu { margin-top: 4px; display: flex; flex-direction: column; gap: 3px; }
  .mi {
    display: flex; align-items: center; gap: 10px; text-decoration: none;
    color: #93a4bd; font-size: 15px; padding: 9px 12px; border-radius: 8px;
    transition: background .15s;
  }
  .mi:hover { background: #1c2740; color: #cbd5e1; }
  .mi.active { background: #26344b; color: #f8fafc; font-weight: 600; }
  .mi .ic { width: 20px; text-align: center; }
  .side-foot {
    margin-top: auto; border-top: 1px solid #22304a; padding-top: 12px;
    font-size: 12.5px; color: #66789a; line-height: 1.7;
  }
  .side-foot b { color: #93a4bd; }
  .main { flex: 1; padding: 30px 44px; overflow-y: auto; }
  .h1 { font-size: 32px; font-weight: 700; color: #1e293b; margin: 0 0 18px; }
  .cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
  .card {
    background: white; border: 1px solid #e2e8f0; border-radius: 14px;
    padding: 14px 18px; box-shadow: 0 1px 3px rgba(15,23,42,.05);
  }
  .card .lbl { color: #64748b; font-size: 12.5px; font-weight: 600;
               letter-spacing: .03em; }
  .card .val { color: #0f172a; font-size: 26px; font-weight: 700; margin-top: 6px; }
  .card .val small { font-size: 14px; color: #94a3b8; }
  .card .hint { color: #94a3b8; font-size: 12px; margin-top: 4px; }
  .good { color: #16a34a !important; }
  .panel {
    background: white; border: 1px solid #e2e8f0; border-radius: 14px;
    padding: 18px 22px; box-shadow: 0 1px 3px rgba(15,23,42,.05);
  }
  .p-title { font-size: 16.5px; font-weight: 700; color: #1e293b;
             margin-bottom: 10px; }
  .score-row { display: flex; align-items: center; gap: 18px; }
  .score { font-size: 38px; font-weight: 800; }
  .score small { font-size: 15px; color: #94a3b8; font-weight: 600; }
  .verdict { font-weight: 700; font-size: 14px; }
  .track { flex: 1; height: 12px; background: #e2e8f0; border-radius: 999px;
           overflow: hidden; }
  .fill { height: 100%; border-radius: 999px; }
  .cap { color: #94a3b8; font-size: 12.5px; margin-top: 10px; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .chip { background: #dcfce7; color: #166534; padding: 3px 10px;
          border-radius: 11px; font-size: 13px; }
  .chip.miss { background: #fee2e2; color: #991b1b; }
  .chip.pref { background: #e0f2fe; color: #075985; }
  .chip.warn { background: #fef3c7; color: #92400e; }
  .sec { color: #334155; font-weight: 700; font-size: 14px; margin: 14px 0 4px; }
  /* real <a> buttons: they work even when a click has to cross the websocket */
  .btn-link { display: inline-flex; align-items: center; gap: 4px;
              border: 1px solid #2563eb; color: #2563eb; background: #ffffff;
              border-radius: 8px; padding: 6px 14px; font-size: 13px;
              font-weight: 600; text-decoration: none; line-height: 1.2;
              transition: background .15s ease, color .15s ease;
              margin-top: 10px; }
  .btn-link:hover { background: #2563eb; color: #ffffff; }
  .row-links { display: flex; flex-wrap: wrap; gap: 8px; }
  .row-links .btn-link { margin-top: 0; }

  /* ---- Material icon font (the shipped Quasar CSS never sets the family,
     so ligature text like "add_box" was rendering as raw words) ---- */
  .material-icons, .material-icons-outlined, .material-icons-round,
  .material-icons-sharp {
    font-family: "JobIcons", "Material Icons";
    font-weight: normal;
    font-style: normal;
    display: inline-block;
    line-height: 1;
    text-transform: none;
    letter-spacing: normal;
    word-wrap: normal;
    white-space: nowrap;
    direction: ltr;
    font-feature-settings: "liga";
    -webkit-font-feature-settings: "liga";
    -webkit-font-smoothing: antialiased;
  }
  .material-symbols-outlined, .material-symbols-rounded,
  .material-symbols-sharp {
    font-family: "JobIcons", "Material Symbols Outlined";
    font-weight: 400;
    font-style: normal;
    display: inline-block;
    line-height: 1;
    text-transform: none;
    letter-spacing: normal;
    word-wrap: normal;
    white-space: nowrap;
    direction: ltr;
    -webkit-font-smoothing: antialiased;
  }

  /* tab scroll arrows (chevron_left/right) are noise with 2 tabs — hide */
  .q-tabs__arrow { display: none !important; }
  /* search row: input shrinks, button stays on the line */
  .search-row { flex-wrap: nowrap; }
  .search-row .q-field { flex: 1 1 auto; min-width: 0; }

  /* ==================== responsive: tablet ==================== */
  @media (max-width: 1024px) {
    .cards { grid-template-columns: repeat(2, 1fr); gap: 12px; }
    .main { padding: 22px 22px; }
    .h1 { font-size: 27px; }
  }

  /* ==================== responsive: phone ==================== */
  @media (max-width: 820px) {
    /* nothing may push the page wider than the phone screen */
    html, body { overflow-x: hidden; max-width: 100%; }
    /* sidebar becomes a compact sticky top bar with a scrollable nav row */
    .layout { flex-direction: column; height: auto; min-height: 100vh;
              min-height: 100dvh; overflow: visible;
              width: 100% !important; max-width: 100% !important;
              min-width: 0 !important; }
    /* NiceGUI wraps pages in a flex column; every flex item there defaults to
       min-width:auto and would refuse to shrink below its content width */
    .nicegui-content, .q-page, .q-page-container {
      min-width: 0 !important; max-width: 100% !important;
      padding: 0 !important; }
    .sidebar {
      width: 100%; min-width: 0; padding: 10px 12px 8px;
      flex-direction: column; overflow: visible; gap: 6px;
      position: sticky; top: 0; z-index: 100;
      box-shadow: 0 2px 10px rgba(2, 6, 23, .25);
    }
    .brand { font-size: 15px; margin-bottom: 2px; }
    .profile, .side-foot { display: none; }
    .menu {
      flex-direction: row; gap: 6px; margin-top: 2px;
      overflow-x: auto; overflow-y: hidden; padding-bottom: 2px;
      -webkit-overflow-scrolling: touch; scrollbar-width: none;
      scroll-snap-type: x proximity;
    }
    .menu::-webkit-scrollbar { display: none; }
    .mi { white-space: nowrap; padding: 7px 11px; font-size: 13.5px;
          scroll-snap-align: start; }
    .mi .ic { width: auto; }

    /* min-width:0 is the key: flex items otherwise refuse to shrink below
       their content width and the whole page scrolls sideways */
    .main { padding: 16px 14px 40px; overflow: visible; flex: 1 0 auto;
            width: 100% !important; max-width: 100% !important;
            min-width: 0 !important; box-sizing: border-box; }
    .main > *, .q-card, .nicegui-card, .q-field, .q-uploader { min-width: 0 !important; }
    .greet { font-size: 18px !important; }
    /* NiceGUI rows/columns must wrap instead of forcing a wide line */
    .nicegui-row, .row { flex-wrap: wrap !important; }
    .nicegui-column, .column { flex: 1 1 100% !important;
                                max-width: 100% !important; min-width: 0 !important; }
    .search-row { flex-wrap: nowrap !important; }
    /* chip groups wrap their own text (job-card match chips stay one line) */
    .chips .chip { white-space: normal; overflow-wrap: anywhere; }
    .q-tabs__content { flex-wrap: wrap; }
    .q-tabs__content .q-tab { padding: 0 10px; }
    .q-tab__label { font-size: 13px; }
    img, video, canvas { max-width: 100%; height: auto; }
    .h1 { font-size: 23px; margin-bottom: 12px; }
    .panel, .card { padding: 13px 14px; }
    .card .val { font-size: 22px; }
    .score { font-size: 30px; }
    .score-row { flex-wrap: wrap; gap: 10px 14px; }
    .score-row .track { min-width: 140px; }
    .p-title { font-size: 15px; }
    .chips { gap: 5px; }
    .chip { font-size: 12px; padding: 3px 9px; white-space: nowrap;
            max-width: 100%; overflow: hidden; text-overflow: ellipsis; }
    .cap { font-size: 12px; }
    .btn-link { padding: 8px 12px; font-size: 12.5px; }

    /* Quasar bits: keep everything inside the viewport */
    .q-card { padding: 12px !important; }
    .q-card__section { padding: 4px 0 !important; }
    .q-card__section:first-child { padding-top: 0 !important; }
    .q-card__section:last-child { padding-bottom: 0 !important; }
    .q-field, .q-btn, .q-select, .q-textarea { max-width: 100%; }
    /* Quasar tables size to their content — keep them inside the card and
       let the table itself scroll sideways instead of the whole page */
    .q-table__container { max-width: 100% !important; min-width: 0 !important; }
    .q-table__middle { max-width: 100% !important; overflow-x: auto !important;
                       -webkit-overflow-scrolling: touch; }
    .q-table { min-width: 0 !important; }
    .q-table th, .q-table td { white-space: normal !important; }
    .q-dialog__inner > .q-card { min-width: 0 !important; }
    .q-uploader__header { min-height: 46px !important; }
  }

  @media (max-width: 480px) {
    .cards { grid-template-columns: repeat(2, 1fr); gap: 10px; }
    .card { padding: 11px 12px; }
    .card .val { font-size: 20px; }
    .card .lbl { font-size: 11.5px; }
    .card .hint { font-size: 11px; }
    .h1 { font-size: 20px; }
    .brand { font-size: 14px; }
    .mi { font-size: 12.5px; padding: 6px 9px; }
    .score { font-size: 26px; }
    .main { padding: 12px 10px 40px; }
  }

  @media (max-width: 360px) {
    .cards { grid-template-columns: 1fr; }
  }

  /* ---- uploaders: clean dropzone, tidy header, stable layout ---- */
  .q-uploader {
    width: 100% !important;
    max-width: 100% !important;
    border: 2px dashed #94a3b8 !important;
    border-radius: 12px !important;
    background: #ffffff !important;
    cursor: pointer;
  }
  .q-uploader:hover { border-color: #3b82f6 !important; }
  .q-uploader__header {
    background: #eff6ff !important;
    color: #1e293b !important;
    height: auto !important;
    min-height: 52px !important;
    padding: 10px 14px !important;
    border-bottom: 1px solid #e2e8f0 !important;
    border-radius: 10px 10px 0 0 !important;
    position: static !important;
  }
  .q-uploader__header .q-uploader__title {
    color: #1e293b !important;
    font-weight: 600 !important;
    font-size: 14px !important;
  }
  .q-uploader__header .q-uploader__subtitle {
    color: #64748b !important;
    font-size: 12.5px !important;
  }
  .q-uploader__header .q-btn .material-icons { color: #2563eb !important; }
  .q-uploader__list {
    background: transparent !important;
    min-height: 0 !important;
    padding: 0 !important;
  }
  .q-uploader__list:empty { display: none !important; }
  .q-uploader__file {
    background: #ffffff !important;
    color: #1e293b !important;
    font-size: 13.5px !important;
    border-top: 1px solid #e2e8f0 !important;
    min-height: 44px !important;
  }
  .q-uploader__file .material-icons { color: #64748b !important; }
</style>
"""


# Whole uploader area opens the file picker (not just the small add icon).
# Injected via ui.run_javascript — <script> tags added to the head after page
# load are parsed but never executed by the browser.
UPLOADER_CLICK_JS = """
if (!window.__uploaderClickFix) {
  window.__uploaderClickFix = true;
  document.addEventListener("click", function (e) {
    if (!e.target.closest) return;
    var up = e.target.closest(".q-uploader");
    if (!up) return;
    if (e.target.closest("input[type=file]")) return;
    if (e.target.closest(".q-uploader__file")) return;
    var input = up.querySelector("input[type=file]");
    if (!input) return;
    e.preventDefault();
    e.stopPropagation();
    input.click();
  }, true);
}
"""


def _nicegui_major() -> int:
    import nicegui as _ng
    try:
        return int(str(getattr(_ng, "__version__", "0")).split(".")[0])
    except (ValueError, AttributeError):
        return 0


NG_MAJOR = _nicegui_major()


def ng_html(content: str) -> None:
    """ui.html wrapper compatible with NiceGUI 3.x and 4.x.

    NiceGUI 4 defaults to client-side sanitization (markup kept, scripts
    stripped). NiceGUI 3 requires an explicit choice; we keep raw markup
    there so the design renders identically.
    """
    if NG_MAJOR >= 4:
        ui.html(content)
    else:
        ui.html(content, sanitize=False)


def shell(active: str):
    """Render the dark sidebar and return the main content container."""
    ui.add_head_html(CSS)
    ui.run_javascript(UPLOADER_CLICK_JS)
    name = tab_get("candidate_name", "") or "Job Seeker"
    sid = tab_get("sid")
    analysis = tab_get("analysis")
    with ui.element("div").classes("layout"):
        with ui.element("div").classes("sidebar"):
            ng_html('<div class="brand">📋 Job Assistant Platform</div>')
            ng_html(
                f'<div class="profile"><div class="avatar">{initials(name)}</div>'
                f'<div><div class="pname">{name}</div>'
                f'<div class="pstatus">● Profile Status</div></div></div>'
            )
            menu = ui.element("div").classes("menu")
            with menu:
                for icon, label, href in PAGES:
                    cls = "mi active" if href == active else "mi"
                    ng_html(
                        f'<a class="{cls}" href="{href}">'
                        f'<span class="ic">{icon}</span>{label}</a>'
                    )
            foot = ""
            if sid:
                foot += f'Active posting: <b>{sid[:8]}</b><br>'
                if analysis:
                    _foot_lbl = (
                        "ATS"
                        if (analysis.get("skill_match") or {}).get("mode")
                        == "ats"
                        else "Match"
                    )
                    foot += (
                        f'{_foot_lbl}: '
                        f'<b>{analysis.get("match_score", 0):.1f}/100</b><br>'
                    )
            foot += "<br>RAG · LangGraph agent · structured scoring · approved export"
            ng_html(f'<div class="side-foot">{foot}</div>')

        return ui.element("div").classes("main")


def metric(label: str, value: str) -> None:
    """Version-proof metric (ui.metric only exists in NiceGUI 4+)."""
    if hasattr(ui, "metric"):
        ui.metric(label, value)
    else:
        ng_html(
            f'<div class="card" style="padding:10px 16px;min-width:150px;'
            f'margin:0 8px 8px 0;"><div class="lbl">{label}</div>'
            f'<div class="val" style="font-size:22px;">{value}</div></div>'
        )


def header(text: str) -> None:
    ng_html(f'<div class="h1">{text}</div>')


def metric_card(label: str, value: str, hint: str = "", good: bool = False) -> str:
    """HTML for one dashboard metric card (join several into .cards grid)."""
    cls = "val good" if good else "val"
    hint_html = f'<div class="hint">{hint}</div>' if hint else ""
    return (
        f'<div class="card"><div class="lbl">{label}</div>'
        f'<div class="{cls}">{value}</div>{hint_html}</div>'
    )


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


@ui.page("/")
async def page_dashboard() -> None:
    # storage is only available after the websocket handshake
    await context.client.connected()
    main = shell("/")
    sid = tab_get("sid")
    analysis = tab_get("analysis")

    with main:
        header("📊 Dashboard")

        if not sid:
            ng_html(
                '<div class="greet" style="font-size:22px;font-weight:700;'
                'color:#1e293b;margin-bottom:6px;">'
                '👋 Welcome to Job Assistant Platform</div>'
            )
            ng_html(
                '<div style="color:#475569;font-size:15px;margin-bottom:18px;">'
                'Upload your <b>resume</b> — add a <b>job description</b> for a '
                'full fit analysis, or leave it out for an <b>ATS score</b> + job '
                'recommendations.</div>'
            )

            with ui.card().classes("w-full q-pa-lg").style("border-radius:14px"):
                # files only arrive via upload events (NiceGUI has no .files)
                picked: dict[str, Any] = {"resume": None, "jd": None}

                ui.label("Resume").classes("text-weight-bold text-body1")
                resume_up = ui.upload(
                    label="PDF, DOCX or TXT", multiple=False,
                    auto_upload=True,
                    on_multi_upload=lambda e: picked.update(
                        resume=e.files[-1]),
                ).props("accept=.pdf,.docx,.txt").classes("w-full")

                ui.label("Job description").classes(
                    "text-weight-bold text-body1 q-mt-md")
                with ui.tabs(value="jd_file") as jd_tabs:
                    ui.tab("jd_file", "📁 Upload file")
                    ui.tab("jd_text", "📋 Paste text")
                with ui.tab_panels(jd_tabs, value="jd_file").classes("w-full"):
                    with ui.tab_panel("jd_file"):
                        jd_up = ui.upload(
                            label="PDF, DOCX or TXT", multiple=False,
                            auto_upload=True,
                            on_multi_upload=lambda e: picked.update(
                                jd=e.files[-1]),
                        ).props("accept=.pdf,.docx,.txt").classes("w-full")
                    with ui.tab_panel("jd_text"):
                        jd_ta = ui.textarea(
                            placeholder="Paste the full job description text here…",
                        ).classes("w-full").props("rows=6")

                ng_html('<div class="cap">No files handy? try <code>samples/'
                        'resume.pdf</code> and <code>samples/job_description.pdf</code>'
                        '</div>')

                async def create() -> None:
                    print("[UI] create() entered", flush=True)
                    rfile = picked.get("resume")
                    print(f"[UI] resume picked={rfile is not None} "
                          f"jd_tab={jd_tabs.value}", flush=True)
                    if rfile is None:
                        ui.notify("Please select your resume file.",
                                  color="negative")
                        return
                    resume_name = rfile.name or "resume.pdf"
                    resume_bytes = await _read_upload(rfile)
                    if not resume_bytes:
                        ui.notify("Could not read the resume file.",
                                  color="negative")
                        return

                    print(f"[UI] resume bytes={len(resume_bytes)} "
                          f"name={resume_name}", flush=True)
                    files = {"resume": (resume_name, resume_bytes)}
                    data: dict[str, str] = {}
                    if jd_tabs.value == "jd_text":
                        txt = (jd_ta.value or "").strip()
                        if txt and len(txt) < 40:
                            ui.notify(
                                "Pasted JD is too short (min 40 chars) — "
                                "paste more, or clear it to run resume-only.",
                                color="negative")
                            return
                        if txt:
                            data["job_description_text"] = txt
                    else:
                        jfile = picked.get("jd")
                        if jfile is not None:
                            jd_name = jfile.name or "jd.pdf"
                            jd_bytes = await _read_upload(jfile)
                            if not jd_bytes:
                                ui.notify("Could not read the JD file.",
                                          color="negative")
                                return
                            files["job_description"] = (jd_name, jd_bytes)
                        # no JD selected → resume-only: ATS + recommendations

                    with ui.dialog() as dlg, ui.card().classes(
                            "q-pa-xl").style("min-width:340px"):
                        ui.spinner(size="lg").props("color=primary")
                        ui.label("Creating session…").classes("q-mt-md")
                        ui.label("Extracting · indexing for RAG · running "
                                 "analysis").classes("text-caption text-grey-6")
                    dlg.open()
                    print("[UI] dialog open, calling API…", flush=True)
                    try:
                        sess = await api("POST", "/api/sessions",
                                         files=files, data=data)
                        print(f"[UI] session created {sess['id'][:8]}", flush=True)
                        # persist the session first, so a refresh mid-analysis
                        # does not lose it
                        tab_set(
                            sid=sess["id"],
                            session=sess,
                            analysis=None,
                            messages=[],
                            edits=[],
                            export_ready=False,
                            evaluations={},
                            questions=[],
                            candidate_name="",
                        )
                        # ---- auto-run analysis (update #2) ----
                        analysis = await api(
                            "POST",
                            f"/api/sessions/{sess['id']}/analyze?force=true",
                        )
                        print(f"[UI] analysis done "
                              f"{analysis.get('match_score')}", flush=True)
                    except RuntimeError as exc:
                        try:
                            dlg.close()
                        except Exception:  # noqa: BLE001
                            pass
                        try:
                            ui.notify(str(exc)[:300], color="negative",
                                      multi_line=True, close_button=True)
                        except Exception:  # noqa: BLE001 - client gone
                            print(f"[UI] create failed: {exc}", flush=True)
                        return

                    cand = ((analysis.get("resume_profile") or {}).get("name")
                            or "")
                    tab_set(analysis=analysis, candidate_name=cand)
                    try:
                        dlg.close()
                    except Exception:  # noqa: BLE001
                        pass
                    # navigate FIRST (client may be gone after a long wait),
                    # notify afterwards and tolerate a dead client
                    try:
                        print("[UI] navigating to / …", flush=True)
                        ui.navigate.to("/")
                        print("[UI] navigate dispatched", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[UI] navigate failed: {exc}", flush=True)
                        return
                    try:
                        _lbl0 = (
                            "ATS"
                            if (analysis.get("skill_match") or {}).get("mode")
                            == "ats"
                            else "Match"
                        )
                        ui.notify(
                            f"Ready! {_lbl0} "
                            f"{analysis.get('match_score', 0):.1f}/100 "
                            "— analysis completed automatically.",
                            color="positive")
                    except Exception:  # noqa: BLE001
                        pass

                ui.label(
                    "Job description optional — upload only your resume to "
                    "get an ATS score + job-opening recommendations."
                ).classes("text-caption text-grey-7 q-mt-sm")
                ui.button("🚀 Create session (upload & analyze)",
                          on_click=create, color="primary").classes("q-mt-md")
            return

        # ---- session exists: metrics + analysis + chat ----
        sess = tab_get("session") or {}
        if analysis:
            qs = tab_get("questions") or []
            answered = len(tab_get("evaluations") or {})
            _ats = ((analysis.get("skill_match") or {}).get("mode") == "ats")
            cards = (
                metric_card("ATS SCORE" if _ats else "MATCH SCORE",
                            f"{analysis['match_score']:.1f}<small>/100</small>",
                            "resume readiness · no JD"
                            if _ats else "computed automatically on upload",
                            good=True)
                + metric_card("GAPS FOUND", str(len(analysis.get("gaps", []))),
                              "resume improvements" if _ats
                              else "experience & skill gaps")
                + metric_card("INTERVIEW PROGRESS",
                              f"{answered}<small>/{len(qs)}</small>"
                              if qs else "—<small>/8</small>",
                              "questions answered")
                + metric_card("RESUME EXPORT",
                              "✅ Exported" if tab_get("export_ready")
                              else "⏳ Pending",
                              "needs human approval")
            )
            ng_html(f'<div class="cards">{cards}</div>')

            ng_html(
                f'<div class="cap" style="margin:14px 0 10px;">'
                f'Session <b>{sid[:8]}</b> · 📄 {sess.get("resume_filename", "")}'
                f' · 📋 {sess.get("jd_filename") or "no JD (ATS mode)"} · status '
                f'<b>{sess.get("status", "")}</b></div>'
            )

            score = float(analysis.get("match_score", 0))
            color = score_color(score)
            with ui.card().classes("w-full q-pa-lg q-mt-sm").style(
                    "border-radius:14px"):
                _ats_card = ((analysis.get("skill_match") or {}).get("mode")
                             == "ats")
                jd_title = ((analysis.get("jd_requirements") or {}).get("title")
                            or "Target role")
                if _ats_card:
                    ng_html('<div class="p-title">📋 ATS Score — Resume '
                            'readiness (no JD attached)</div>')
                else:
                    ng_html(f'<div class="p-title">🎯 Skill Match — {jd_title}</div>')
                ng_html(
                    f'<div class="score-row">'
                    f'<div class="score" style="color:{color}">'
                    f'{score:.1f}<small>/100</small></div>'
                    f'<div class="verdict" style="color:{color}">'
                    f'{score_verdict(score, _ats_card)}</div>'
                    f'<div class="track"><div class="fill" '
                    f'style="width:{min(score,100):.1f}%;background:'
                    f'linear-gradient(90deg,{color},{color}aa)"></div></div></div>'
                )
                sm = analysis.get("skill_match") or {}
                if _ats_card:
                    _checks = sm.get("checks") or []
                    _passed = sum(1 for c in _checks if c.get("passed"))
                    ng_html(
                        '<div class="cap">ATS parser checks: <b>'
                        f'{_passed}/{len(_checks)}</b> passed · structure, '
                        'keywords & impact scoring</div>'
                    )
                    _chips = "".join(
                        '<span class="chip'
                        + (' miss' if not c.get("passed") else '')
                        + '">'
                        + ('✓ ' if c.get("passed") else '✗ ')
                        + html_escape(str(c.get("name", "")))
                        + '</span>'
                        for c in _checks
                    )
                    ng_html(f'<div class="chips">{_chips}</div>')
                    if sm.get("improvements"):
                        _fixes = "".join(
                            f'<li>{html_escape(str(i))}</li>'
                            for i in sm["improvements"][:5]
                        )
                        ng_html(
                            '<div class="cap" style="margin-top:8px;">'
                            '<b>Top fixes before you apply:</b>'
                            '<ul style="margin:4px 0 0 18px;padding:0;">'
                            f'{_fixes}</ul></div>'
                        )
                else:
                    req = sm.get("matched_required", [])
                    missing = sm.get("missing_required", [])
                    ng_html(
                        '<div class="cap">Weighted: 70% required + 30% preferred '
                        f'skills · {len(req)}/12 required matched</div>'
                    )
                    _chips = "".join(f'<span class="chip">{sc}</span>'
                                     for sc in req)
                    _chips += "".join(
                        f'<span class="chip miss">{sc} ✗</span>'
                        for sc in missing)
                    ng_html(f'<div class="chips">{_chips}</div>')
                if analysis.get("summary_text"):
                    ng_html(f'<div class="cap">{analysis["summary_text"]}</div>')

        else:
            # sid without analysis (e.g. an old session) -> offer the button
            async def run_analysis() -> None:
                with ui.dialog() as dlg, ui.card().classes("q-pa-xl"):
                    ui.spinner(size="lg").props("color=primary")
                    ui.label("Running analysis…").classes("q-mt-md")
                dlg.open()
                try:
                    an = await api("POST",
                                   f"/api/sessions/{sid}/analyze?force=true")
                except RuntimeError as exc:
                    dlg.close()
                    ui.notify(str(exc)[:300], color="negative")
                    return
                tab_set(analysis=an,
                        candidate_name=((an.get("resume_profile") or {}).get("name")) or "")
                dlg.close()
                ui.navigate.to("/")
            ui.button("🧮 Run analysis now", on_click=run_analysis,
                      color="primary")

        # ---- AI assistant chat ----
        with ui.card().classes("w-full q-pa-lg q-mt-md").style(
                "border-radius:14px"):
            ng_html('<div class="p-title">🤖 AI Assistant</div>')
            messages = tab_get("messages") or []
            for m in messages:
                bg = "#2563eb" if m["role"] == "user" else "#eef2f7"
                fg = "white" if m["role"] == "user" else "#1e293b"
                radius = ("14px 14px 4px 14px" if m["role"] == "user"
                          else "14px 14px 14px 4px")
                ng_html(
                    f'<div style="background:{bg};color:{fg};border-radius:{radius};'
                    f'padding:9px 14px;max-width:78%;margin-bottom:8px;'
                    f'font-size:14.5px;'
                    f'{"margin-left:auto;" if m["role"]=="user" else ""}">'
                    f'{m["content"]}</div>'
                )
                if m.get("tools"):
                    t = " · ".join(
                        f'<code>{x.get("tool","")}</code>' for x in m["tools"])
                    ng_html(f'<div class="cap">🔧 {t}</div>')

            chat_input = ui.input(
                placeholder="Ask about your fit · missing skills · "
                "interview prep · resume edits…").classes("w-full")

            async def send_now() -> None:
                text = (chat_input.value or "").strip()
                if not text or not sid:
                    return
                chat_input.value = ""
                msgs = list(tab_get("messages") or [])
                msgs.append({"role": "user", "content": text, "tools": []})
                try:
                    resp = await api("POST", f"/api/sessions/{sid}/chat",
                                     json={"message": text})
                except RuntimeError as exc:
                    msgs.append({"role": "assistant", "content": f"⚠️ {exc}",
                                 "tools": []})
                    tab_set(messages=msgs)
                    ui.navigate.to("/")
                    return
                msgs.append({
                    "role": "assistant",
                    "content": resp.get("reply", ""),
                    "tools": resp.get("tool_events") or [],
                })
                tab_set(messages=msgs)
                ui.navigate.to("/")

            chat_input.on("keydown.enter", send_now)
            ui.button("Send", on_click=send_now, color="primary").classes(
                "q-mt-sm")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


@ui.page("/analysis")
async def page_analysis() -> None:
    # storage is only available after the websocket handshake
    await context.client.connected()
    main = shell("/analysis")
    sid = tab_get("sid")
    with main:
        header("📈 Analysis")
        if not sid:
            ui.notify("No active posting — create one on the Dashboard.",
                      color="warning")
            ui.button("⬆️ Go to Dashboard", on_click=lambda: ui.navigate.to("/"))
            return

        analysis = tab_get("analysis")
        if not analysis:
            async def run_now() -> None:
                try:
                    an = await api("POST",
                                   f"/api/sessions/{sid}/analyze?force=true")
                except RuntimeError as exc:
                    ui.notify(str(exc)[:300], color="negative")
                    return
                tab_set(analysis=an,
                        candidate_name=((an.get("resume_profile") or {}).get("name")) or "")
                ui.navigate.to("/analysis")
            ui.button("🧮 Run full analysis", on_click=run_now, color="primary")
            return

        async def rerun() -> None:
            try:
                an = await api("POST",
                               f"/api/sessions/{sid}/analyze?force=true")
            except RuntimeError as exc:
                ui.notify(str(exc)[:300], color="negative")
                return
            tab_set(analysis=an)
            ui.navigate.to("/analysis")

        ui.button("↻ Re-run analysis", on_click=rerun).props("outline")

        score = float(analysis.get("match_score", 0))
        color = score_color(score)
        sm = analysis.get("skill_match") or {}
        with ui.card().classes("w-full q-pa-lg").style("border-radius:14px"):
            ng_html(
                f'<div class="score-row">'
                f'<div class="score" style="color:{color}">{score:.1f}'
                f'<small>/100</small></div>'
                f'<div class="verdict" style="color:{color}">'
                f'{score_verdict(score, sm.get("mode") == "ats")}</div>'
                f'<div class="track"><div class="fill" style="width:'
                f'{min(score,100):.1f}%;background:{color}"></div></div></div>'
            )
            g = ui.row()
            with g:
                if sm.get("mode") == "ats":
                    _checks = sm.get("checks") or []
                    _passed = sum(1 for c in _checks if c.get("passed"))
                    ats_cols = [
                        ("✅ ATS checks passed", [
                            '<span class="chip'
                            + (' miss' if not c.get("passed") else '')
                            + '">'
                            + ('✓ ' if c.get("passed") else '✗ ')
                            + html_escape(str(c.get("name", "")))
                            + '</span>'
                            for c in _checks
                        ]),
                        ("💪 Strengths", [
                            '<span class="chip pref">'
                            + html_escape(str(st)) + '</span>'
                            for st in (sm.get("strengths") or [])
                        ]),
                        ("🛠 Top fixes", [
                            '<span class="chip warn">'
                            + html_escape(str(fx)) + '</span>'
                            for fx in (sm.get("improvements") or [])
                        ]),
                    ]
                    for label, parts in ats_cols:
                        _body = "".join(parts) or "<i>none</i>"
                        with ui.column().classes("q-pr-lg"):
                            ng_html(f'<div class="sec">{label}</div>')
                            ng_html(f'<div class="chips">{_body}</div>')
                    ng_html(
                        f'<div class="cap" style="margin-top:6px;">'
                        f'{_passed}/{len(_checks)} parser checks passed</div>'
                    )
                else:
                    for label, key, cls in [
                        ("✅ Required matched", "matched_required", "chip"),
                        ("➕ Preferred matched", "matched_preferred", "chip pref"),
                        ("❌ Required missing", "missing_required", "chip miss"),
                        ("⭐ Preferred missing", "missing_preferred", "chip warn"),
                    ]:
                        items = sm.get(key, [])
                        part = "".join(f'<span class="{cls}">{it}</span>'
                                       for it in items) or "<i>none</i>"
                        with ui.column().classes("q-pr-lg"):
                            ng_html(f'<div class="sec">{label}</div>')
                            ng_html(f'<div class="chips">{part}</div>')
            if sm.get("rationale"):
                ng_html(f'<div class="cap">{sm["rationale"]}</div>')

        if analysis.get("summary_text"):
            ui.label(analysis["summary_text"]).classes("text-caption")

        gaps = analysis.get("gaps") or []
        if gaps:
            ng_html('<div class="sec" style="font-size:17px;">🔍 Gaps</div>')
            ui.table(
                columns=[
                    {"name": "area", "label": "Area", "field": "area",
                     "align": "left", "sortable": True},
                    {"name": "severity", "label": "Severity",
                     "field": "severity", "align": "left", "sortable": True},
                    {"name": "detail", "label": "Detail", "field": "detail",
                     "align": "left"},
                ],
                rows=[{"area": g.get("area", ""),
                       "severity": g.get("severity", ""),
                       "detail": g.get("detail", "")} for g in gaps],
                row_key="area",
            ).classes("w-full")

        suggestions = analysis.get("suggestions") or []
        if suggestions:
            ng_html('<div class="sec" style="font-size:17px;">'
                    '✏️ Suggested resume improvements</div>')
            ng_html('<div class="cap">Rewrites only — nothing is invented. '
                    'Edit any revised bullet, then save (approval happens on '
                    'the My Resumes page).</div>')
            edits: list[dict] = []
            textareas: list[Any] = []
            for i, s in enumerate(suggestions):
                with ui.expansion(
                    f"Bullet {s.get('index', i) + 1} · {s.get('section', 'experience')}",
                    icon="edit_note",
                ).classes("w-full"):
                    ng_html(f'<div class="sec">Original</div>')
                    ui.label(s.get("original", "")).classes("text-caption")
                    ta = ui.textarea(
                        label="Revised (editable)",
                        value=s.get("revised", ""),
                    ).classes("w-full")
                    textareas.append((s, ta))
                    ng_html(f'<div class="cap">💡 {s.get("rationale", "")}</div>')

            async def save_edits() -> None:
                payload = []
                for i, (s, ta) in enumerate(textareas):
                    payload.append({
                        "index": s.get("index", i),
                        "section": s.get("section", "experience"),
                        "original": s.get("original", ""),
                        "revised": ta.value or s.get("revised", ""),
                    })
                try:
                    await api("PUT", f"/api/sessions/{sid}/resume/edits",
                              json={"bullets": payload})
                except RuntimeError as exc:
                    ui.notify(str(exc)[:300], color="negative")
                    return
                tab_set(edits=payload, export_ready=False)
                ui.notify("Saved as pending_approval — approve on My Resumes.",
                          color="positive")
                ui.navigate.to("/analysis")

            ui.button("💾 Save edits (→ pending human approval)",
                      on_click=save_edits, color="primary").classes("q-mt-md")


# ---------------------------------------------------------------------------
# My Resumes
# ---------------------------------------------------------------------------


@ui.page("/resumes")
async def page_resumes() -> None:
    # storage is only available after the websocket handshake
    await context.client.connected()
    main = shell("/resumes")
    sid = tab_get("sid")
    with main:
        header("📄 My Resumes")
        if not sid:
            ui.button("⬆️ Go to Dashboard", on_click=lambda: ui.navigate.to("/"))
            return

        ng_html('<div class="cap">Flow: <b>save edits → human approval → '
                'PDF export</b>. The PDF can never be generated without an '
                'explicit approval click. The original layout is preserved — '
                'only wording changes.</div>')

        edits = tab_get("edits")
        if not edits:
            try:
                data = await_ = None
            except Exception:  # noqa: BLE001
                data = None
            # seed from storage or API
            async def seed() -> None:
                try:
                    data = await api("GET", f"/api/sessions/{sid}/resume/edits")
                    tab_set(edits=data.get("bullets", []),
                            export_ready=data.get("status") == "exported")
                except RuntimeError:
                    analysis = tab_get("analysis") or {}
                    seeded = [
                        {"index": s.get("index", i),
                         "section": s.get("section", "experience"),
                         "original": s.get("original", ""),
                         "revised": s.get("revised", "")}
                        for i, s in enumerate(analysis.get("suggestions", []))
                    ]
                    tab_set(edits=seeded, export_ready=False)
                ui.navigate.to("/resumes")
            ui.button("Load my edits", on_click=seed, color="primary")
            return

        textareas: list[Any] = []
        for i, b in enumerate(edits):
            with ui.expansion(
                f"Bullet {b.get('index', i) + 1}", icon="description"
            ).classes("w-full"):
                ng_html('<div class="sec">Original</div>')
                ui.label(b.get("original", "")).classes("text-caption")
                ta = ui.textarea(label="Final wording",
                                 value=b.get("revised", "")
                                 ).classes("w-full")
                textareas.append((b, ta))

        def collect() -> list[dict]:
            return [
                {**b, "revised": ta.value or b.get("revised", "")}
                for b, ta in textareas
            ]

        async def save_draft() -> None:
            payload = collect()
            try:
                await api("PUT", f"/api/sessions/{sid}/resume/edits",
                          json={"bullets": payload})
            except RuntimeError as exc:
                ui.notify(str(exc)[:300], color="negative")
                return
            tab_set(edits=payload, export_ready=False)
            ui.notify("Saved — status pending_approval.", color="positive")
            ui.navigate.to("/resumes")

        async def approve() -> None:
            payload = collect()
            try:
                await api("PUT", f"/api/sessions/{sid}/resume/edits",
                          json={"bullets": payload})
                out = await api("POST",
                                f"/api/sessions/{sid}/resume/edits/approve")
            except RuntimeError as exc:
                ui.notify(str(exc)[:300], color="negative")
                return
            tab_set(edits=payload, export_ready=True)
            ui.notify("Approved → PDF ready (original layout preserved).",
                      color="positive")
            ui.navigate.to("/resumes")

        with ui.row():
            ui.button("💾 Save draft", on_click=save_draft).props("outline")
            ui.button("✅ Approve & Generate PDF", on_click=approve,
                      color="primary")

        if tab_get("export_ready"):
            ui.link(
                "⬇️ Download approved resume PDF",
                f"{API}/api/sessions/{sid}/resume/export",
            ).props("target=_blank").classes(
                "text-h6 text-positive q-mt-md")


# ---------------------------------------------------------------------------
# Job Postings
# ---------------------------------------------------------------------------


@ui.page("/jobs")
async def page_jobs() -> None:
    # storage is only available after the websocket handshake
    await context.client.connected()
    main = shell("/jobs")
    sid = tab_get("sid")
    analysis = tab_get("analysis")
    with main:
        header("💼 Job Postings")

        if analysis:
            jd = analysis.get("jd_requirements") or {}
            rp = analysis.get("resume_profile") or {}
            _ats_mode = (analysis.get("skill_match") or {}).get("mode") == "ats"
            # resume-only sessions: show the profile the search was based on
            role = (jd.get("title") or "").strip()
            if not role:
                for exp in rp.get("experience") or []:
                    role = str((exp or {}).get("role") or "").strip()
                    if role:
                        break
            with ui.card().classes("w-full q-pa-lg").style("border-radius:14px"):
                ng_html(f'<div class="p-title">'
                        f'{html_escape(role) or "Target role"}</div>')
                if _ats_mode:
                    ng_html(
                        f'<div class="cap">Search based on your resume '
                        f'({"no JD attached"}) · '
                        f'{len(rp.get("skills") or [])} skills detected</div>'
                    )
                    ng_html('<div class="sec">Your skills (search basis)</div>')
                    ng_html('<div class="chips">' + "".join(
                        f'<span class="chip pref">'
                        f'{html_escape(str(k))}</span>'
                        for k in (rp.get("skills") or [])[:18]) + "</div>")
                else:
                    ng_html(
                        f'<div class="cap">{jd.get("company") or "—"} · min '
                        f'experience: {jd.get("min_years", 0)} yrs</div>'
                    )
                    with ui.row():
                        with ui.column():
                            ng_html('<div class="sec">Required skills</div>')
                            ng_html('<div class="chips">' + "".join(
                                f'<span class="chip miss">{sc}</span>'
                                for sc in jd.get("required_skills", [])) +
                                "</div>")
                        with ui.column():
                            ng_html('<div class="sec">Preferred skills</div>')
                            ng_html('<div class="chips">' + "".join(
                                f'<span class="chip warn">{sc}</span>'
                                for sc in jd.get("preferred_skills", [])) +
                                "</div>")
                    if jd.get("keywords"):
                        ng_html('<div class="sec">Screening keywords</div>')
                        ng_html('<div class="chips">' + "".join(
                            f'<span class="chip pref">{k}</span>'
                            for k in jd.get("keywords", [])) + "</div>")
        elif sid:
            ui.notify("Run the Analysis page to extract structured "
                      "requirements.", color="warning")

        # --- live/sample job matches (Adzuna/Jooble/demo + deep links) ---
        ng_html('<div class="sec" style="font-size:17px;">'
                'Jobs matching your resume</div>')
        try:
            jobs_data = await api(
                "GET", "/api/jobs/matches",
                params={"session_id": sid} if sid else {},
            )
        except RuntimeError as exc:
            ui.notify(str(exc)[:300], color="negative")
            jobs_data = {}
        base_params = {"session_id": sid} if sid else {}
        state: dict[str, Any] = {
            "all": list(jobs_data.get("jobs") or []),   # default result set
            "items": list(jobs_data.get("jobs") or []),  # shown right now
        }
        if state["all"] and not jobs_data.get("providers_configured"):
            ng_html('<div class="cap">Sample listings shown — add free '
                    'Adzuna/Jooble API keys in <code>.env</code> (see '
                    '<code>.env.example</code>) for live jobs.</div>')

        # ---- search bar: job role or company ----
        with ui.row().classes(
                "w-full items-center no-wrap q-gutter-sm q-mt-sm search-row"):
            search_in = ui.input(
                placeholder="Search by job role or company…"
            ).props("outlined dense clearable debounce=350").classes("col")
            search_btn = ui.button("🔍 Search").props(
                "outline color=primary size=sm")

        jobs_box = ui.column().classes("w-full").style("gap:10px;")
        deep_row = ui.row().classes("row-links q-mt-md")
        attr_row = ui.row().classes("w-full")

        def _btn_link(label: str, url: str) -> None:
            """A real <a target=_blank> — no server round-trip, never blocked."""
            ui.link(label, url, new_tab=True).classes("btn-link").props(
                "rel=noopener noreferrer"
            )

        def _render_links(data: dict[str, Any]) -> None:
            deep_row.clear()
            attr_row.clear()
            deep = data.get("deep_links") or {}
            if deep:
                with deep_row:
                    ng_html('<div class="sec" style="width:100%;'
                            'margin-top:4px;">Search directly on</div>')
                with deep_row:
                    for lbl, u in deep.items():
                        _btn_link(f"{lbl} ↗", str(u))
            attr = data.get("attribution")
            if attr:
                with attr_row:
                    _btn_link(str(attr.get("label") or "Source"),
                              str(attr.get("url") or "https://www.adzuna.com"))

        def _card(j: dict[str, Any]) -> None:
            score = j.get("match_score")
            chip_cls = "pref" if (score or 0) >= 60 else "warn"
            with ui.card().classes("w-full q-pa-md").style("border-radius:12px"):
                with ui.row().classes("items-center w-full no-wrap q-gutter-md"):
                    ng_html('<div class="p-title" style="flex:1;">'
                            + html.escape(str(j.get("title") or "Untitled role"))
                            + '</div>')
                    if score is not None:
                        ng_html(f'<span class="chip {chip_cls}">'
                                f'{score}% match</span>')
                ng_html(
                    '<div class="cap">'
                    + html.escape(str(j.get("company") or "—")) + ' · '
                    + html.escape(str(j.get("location") or "—")) + ' · posted '
                    + html.escape(str(j.get("posted_at") or "—")) + ' · Job ID: '
                    + html.escape(str(j.get("id") or "—")) + ' · source: '
                    + html.escape(str(j.get("source") or "—"))
                    + '</div>'
                )
                if j.get("salary"):
                    ng_html('<div class="cap">'
                            + html.escape(str(j["salary"])) + '</div>')
                if j.get("description"):
                    ng_html('<div class="cap">'
                            + html.escape(str(j["description"])) + '</div>')
                if j.get("apply_url"):
                    _btn_link("Apply ↗", str(j["apply_url"]))

        def _render(term: str = "", label: str | None = None) -> None:
            jobs_box.clear()
            needle = (term or "").strip().lower()
            items = state["items"]
            if needle:
                toks = [t for t in needle.split() if t]

                def _hits(j: dict[str, Any]) -> int:
                    blob = " ".join(
                        str(j.get(k) or "")
                        for k in ("title", "company", "location", "description")
                    ).lower()
                    return sum(1 for t in toks if t in blob)
                items = [j for j in items if _hits(j) > 0]
            with jobs_box:
                if not items:
                    shown = html.escape(label if label is not None else term)
                    ng_html('<div class="cap">No postings match “'
                            + shown + '”. Press Enter to search again, or use '
                            'the direct searches below.</div>')
                    return
                for j in items:
                    _card(j)

        async def _search(term: str | None = None) -> None:
            want = (term if term is not None
                    else (search_in.value or "")).strip()
            params = dict(base_params)
            if want:
                params["q"] = want
            try:
                data = await api("GET", "/api/jobs/matches", params=params)
            except RuntimeError as exc:
                ui.notify(str(exc)[:300], color="negative")
                return
            state["items"] = list(data.get("jobs") or [])
            if not want:
                state["all"] = list(state["items"])
            _render_links(data)
            # server already filtered a live search; keep the term for the
            # empty-state message
            _render("", want)
            if want:
                ui.notify(
                    f'{len(state["items"])} posting(s) for “{want}”',
                    color="info" if state["items"] else "warning",
                )

        async def _on_change(_e: Any = None) -> None:
            term = (search_in.value or "").strip()
            if not term:
                # cleared: restore the profile-based list *and* its deep links
                state["items"] = list(state["all"])
                _render("")
                await _search("")
                return
            _render(term)

        async def _click_search() -> None:
            await _search()

        async def _enter_search() -> None:
            await _search()

        search_btn.on_click(_click_search)
        search_in.on("keydown.enter", _enter_search)
        search_in.on_value_change(_on_change)

        _render_links(jobs_data)
        _render("")

# ---------------------------------------------------------------------------
# Reports (interview practice + final report)
# ---------------------------------------------------------------------------


@ui.page("/reports")
async def page_reports() -> None:
    # storage is only available after the websocket handshake
    await context.client.connected()
    main = shell("/reports")
    sid = tab_get("sid")
    with main:
        header("📑 Reports")
        if not sid:
            ui.button("⬆️ Go to Dashboard", on_click=lambda: ui.navigate.to("/"))
            return

        with ui.tabs(value="practice") as tabs:
            ui.tab("practice", "🎤 Interview Practice")
            ui.tab("final", "📊 Final Report")

        with ui.tab_panels(tabs, value="practice"):
            with ui.tab_panel("practice"):
                async def generate() -> None:
                    if not tab_get("analysis"):
                        ui.notify("Run the analysis first.", color="warning")
                        return
                    try:
                        qs = await api(
                            "POST", f"/api/sessions/{sid}/interview/questions",
                            json={"technical_count": 5, "hr_count": 3},
                        )
                    except RuntimeError as exc:
                        ui.notify(str(exc)[:300], color="negative")
                        return
                    tab_set(questions=qs, evaluations={})
                    ui.notify(f"Generated {len(qs)} questions.",
                              color="positive")
                    ui.navigate.to("/reports")

                ui.button("✨ Generate question set", on_click=generate,
                          color="primary")

                questions = tab_get("questions") or []
                evaluations = tab_get("evaluations") or {}
                if questions:
                    options = {}
                    for q in questions:
                        tag = ("🧠" if q["category"] == "technical" else "🤝")
                        done = "✅" if (q.get("answered") or
                                        q["id"] in evaluations) else "⬜"
                        key = (f"{done} {tag} Q{q['order_index'] + 1} · "
                               + q["question"][:70])
                        options[key] = q
                    sel = ui.select(options=options,
                                    value=next(iter(options))).classes("w-full")
                    q = options[sel.value]

                    ng_html(f'<div class="sec">{q["question"]}</div>')
                    if q.get("focus_areas"):
                        ng_html('<div class="cap">Focus: '
                                + ", ".join(q["focus_areas"]) + "</div>")
                    with ui.expansion("💡 Show ideal answer", icon="lightbulb"):
                        ui.label(q.get("ideal_answer", "")).classes(
                            "text-caption")

                    answer = ui.textarea(label="Your answer",
                                         placeholder="Answer as you would in "
                                         "the real interview…").classes("w-full")

                    async def evaluate() -> None:
                        text = (answer.value or "").strip()
                        if not text:
                            ui.notify("Type an answer first.",
                                      color="negative")
                            return
                        try:
                            out = await api(
                                "POST",
                                f"/api/sessions/{sid}/interview/answer",
                                json={"question_id": q["id"], "answer": text},
                            )
                        except RuntimeError as exc:
                            ui.notify(str(exc)[:300], color="negative")
                            return
                        evs = dict(tab_get("evaluations") or {})
                        evs[q["id"]] = out
                        tab_set(evaluations=evs)
                        ui.navigate.to("/reports")

                    ui.button("📐 Evaluate my answer", on_click=evaluate,
                              color="primary")

                    ev_out = evaluations.get(q["id"])
                    if ev_out:
                        ev = ev_out["evaluation"]
                        with ui.card().classes("w-full q-pa-md q-mt-md"):
                            ng_html(f'<div class="p-title">Overall: '
                                    f'{ev_out["overall"]:.2f} / 10</div>')
                            with ui.row():
                                for key2, label in [
                                    ("relevance", "Relevance"),
                                    ("technical_accuracy", "Technical"),
                                    ("structure", "Structure"),
                                    ("completeness", "Completeness"),
                                    ("communication", "Comm."),
                                ]:
                                    with ui.column():
                                        ui.label(label).classes("text-caption")
                                        ui.label(f"{ev[key2]}/10").classes(
                                            "text-weight-bold")
                            if ev.get("strengths"):
                                ng_html('<div class="sec">✅ Strengths</div>')
                                for s in ev["strengths"]:
                                    ng_html(f'<div class="cap">• {s}</div>')
                            if ev.get("improvements"):
                                ng_html('<div class="sec">💡 Improvements</div>')
                                for s in ev["improvements"]:
                                    ng_html(f'<div class="cap">• {s}</div>')
                else:
                    ng_html('<div class="cap">No questions yet — generate a '
                            'set above.</div>')

            with ui.tab_panel("final"):
                async def build_report() -> None:
                    try:
                        rep = await api("GET",
                                        f"/api/sessions/{sid}/interview/report")
                    except RuntimeError as exc:
                        ui.notify(str(exc)[:300], color="negative")
                        return
                    with ui.card().classes("w-full q-pa-lg"):
                        with ui.row():
                            metric("Answered",
                                      f"{rep['answered']}/{rep['total_questions']}")
                            metric("Average",
                                      str(rep["average_overall"] or "—"))
                            metric("By category",
                                      ", ".join(f"{k}: {v}" for k, v in
                                                rep["by_category"].items())
                                      or "—")
                        if rep.get("strengths"):
                            ng_html('<div class="sec">Top strengths</div><div>'
                                    + " · ".join(rep["strengths"]) + "</div>")
                        if rep.get("weakest"):
                            ng_html('<div class="sec">Focus areas</div><div>'
                                    + " · ".join(rep["weakest"]) + "</div>")
                        if rep.get("evaluations"):
                            ui.table(
                                columns=[
                                    {"name": "cat", "label": "Category",
                                     "field": "category", "align": "left"},
                                    {"name": "q", "label": "Question",
                                     "field": "question", "align": "left"},
                                    {"name": "score", "label": "Score",
                                     "field": "overall", "align": "right"},
                                ],
                                rows=[{"category": e["category"],
                                       "question": e["question"][:80],
                                       "overall": e["overall"]}
                                      for e in rep["evaluations"]],
                                row_key="question",
                            ).classes("w-full")
                        else:
                            ng_html('<div class="cap">Answer some questions '
                                    'in the Practice tab first.</div>')

                ui.button("📊 Build final report", on_click=build_report,
                          color="primary")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@ui.page("/settings")
async def page_settings() -> None:
    # storage is only available after the websocket handshake
    await context.client.connected()
    main = shell("/settings")
    with main:
        header("⚙️ Settings")

        ng_html('<div class="sec" style="font-size:16px;">🧠 LLM connection</div>')
        try:
            health = await api("GET", "/health")
            tab_set(health=health)
        except RuntimeError as exc:
            ui.notify(str(exc)[:300], color="negative")
            health = {}

        if health:
            with ui.row():
                metric("Status", health.get("status", "?"))
                metric("Provider", str(health.get("provider", "?")).upper())
                metric("API key",
                          "✅ configured" if health.get("llm_configured")
                          else "❌ missing")
            ng_html(f'<div class="cap">Database: <code>'
                    f'{health.get("database", "?")}</code> · API: <code>'
                    f'{API}</code></div>')
            if not health.get("llm_configured"):
                ng_html('<div class="cap" style="color:#b45309;">Set '
                        'OPENAI_API_KEY or GEMINI_API_KEY in .env, then '
                        'restart the API server.</div>')

        ng_html('<div class="sec" style="font-size:16px;">🔗 Links</div>')
        ui.link("API documentation (Swagger)", f"{API}/docs").props(
            "target=_blank")
        ui.link("Health check", f"{API}/health").props("target=_blank")

        ng_html('<div class="sec" style="font-size:16px;">🗂 Current session</div>')
        sid = tab_get("sid")
        sess = tab_get("session") or {}
        if sid:
            ui.code(sid)
            ng_html(f'<div class="cap">{sess.get("resume_filename", "")} + '
                    f'{sess.get("jd_filename") or "no JD"} · status '
                    f'{sess.get("status", "?")}</div>')

            def start_over() -> None:
                try:
                    for k in list(app.storage.tab.keys()):
                        del app.storage.tab[k]
                except Exception:  # noqa: BLE001
                    pass
                ui.navigate.to("/")
            ui.button("🔄 Start over (clear this session)", on_click=start_over,
                      color="negative").props("outline")
        else:
            ng_html('<div class="cap">No active session.</div>')

        ng_html('<div class="sec" style="font-size:16px;">ℹ️ About</div>')
        ng_html(
            '<div class="cap"><b>Job Assistant Platform</b> v1.0 — agentic AI '
            'job application assistant (NiceGUI frontend).<br>Stack: Python · '
            'FastAPI · LangGraph · PyMuPDF · NiceGUI · PostgreSQL/SQLite · '
            'Docker.<br>RAG over resume + JD · tool-calling agent · '
            'deterministic skill-match scoring · structured interview '
            'evaluation · human-approved resume export with layout preserved.'
            '</div>'
        )


# ---------------------------------------------------------------------------
# entrypoint
# ---------------------------------------------------------------------------

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        host="0.0.0.0",
        port=int(os.environ.get("NICEGUI_PORT") or os.environ.get("PORT") or "8090"),
        title="Job Assistant Platform",
        storage_secret="job-assistant-platform-secret",
        reload=False,
        show=False,
        favicon="📋",
    )
