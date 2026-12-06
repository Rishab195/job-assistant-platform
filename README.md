# 📋 Job Assistant Platform — Agentic AI Job Application Assistant

End-to-end agentic system that takes a **resume PDF + job description PDF** and
runs the whole fit-analysis → preparation → tailoring loop:

| # | Capability | Where it lives |
|---|-----------|----------------|
| 1 | PDF text extraction (resume + JD) | `app/services/pdf_service.py` (PyMuPDF) |
| 2 | Resume parsing & skill extraction (structured LLM output) | `app/services/analysis_service.py` |
| 3 | Deterministic 0–100 skill-match score (synonyms, plurals, word boundaries, years factor) | `compute_match()` |
| 4 | Missing-skill & experience-gap identification | LLM `GapList` step (grounded) |
| 5 | Resume bullet improvements **without inventing experience** | LLM `SuggestionList` step + hard prompt rules |
| 6 | Technical + HR interview question generation | `app/services/interview_service.py` |
| 7 | Mock interview with structured scoring (5-criterion rubric) | `evaluate_answer()` |
| 8 | RAG over resume + JD | `app/services/rag_service.py` (chunks + embeddings + cosine search) |
| 9 | Agent that decides which tools to call | LangGraph ReAct loop — `app/agent/graph.py` |
| 10 | Human approval before exporting an edited resume | `app/routers/resume.py` approval gate |

## Tech stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| LLM | OpenAI GPT **or** Google Gemini (env-switchable) |
| Agent framework | **LangGraph** (StateGraph + ToolNode tool loop) |
| Backend | FastAPI |
| PDF processing | PyMuPDF |
| Database | PostgreSQL (SQLite supported for local dev) |
| Frontend | **NiceGUI** (primary UI) · Streamlit (legacy) |
| Deployment | Docker + docker-compose |

## Architecture

```
┌──────────────┐   uploads    ┌─────────────────────────────────────────────┐
│  NiceGUI     │ ───────────► │                FastAPI (:8000)              │
│  (:8090)     │  REST /api   │                                             │
│  6 pages:    │ ◄─────────── │  sessions  analysis  agent-chat  interview  │
│  Dashboard   │   JSON       │  resume(export)                            │
│  Analysis    │              └──────┬──────────────────────┬───────────────┘
│  Agent Chat  │                     │                      │
│  Interview   │              ┌──────▼──────┐        ┌──────▼──────────────┐
│  Resume      │              │  LangGraph  │ tools: │  Services           │
└──────────────┘              │  agent loop │───────►│  pdf · rag ·        │
                              │  (tool pick)│        │  analysis ·         │
                              └──────┬──────┘        │  interview · export │
                                     │               └──────┬──────────────┘
                              ┌──────▼──────────────────────▼──────┐
                              │         PostgreSQL / SQLite         │
                              │ sessions · document_chunks(embeds)  │
                              │ analyses · chat_messages            │
                              │ interview_q/a · resume_edits        │
                              └─────────────────────────────────────┘
```

### The agent (LangGraph)

```
[START] ─► agent (LLM + bound tools) ── tool_calls? ──► ToolNode ──► agent
                 │                                          ▲
                 └── no tool calls ──► END ◄────────────────┘
```

Tools the LLM may call (decided at runtime, per turn):

| Tool | Purpose |
|------|---------|
| `get_document_text` | exact text of resume or JD |
| `retrieve_knowledge` | **RAG** semantic search over both docs |
| `run_full_analysis` | full pipeline: parse → score → gaps → suggestions |
| `get_analysis_summary` | read persisted analysis |
| `generate_interview_questions` | tailor + save a question set (returns IDs) |
| `evaluate_answer` | score an answer with the structured rubric |
| `propose_resume_edits` | improved bullets → **pending human approval** |

Every tool is bound to one request's `session_id` (factory in
`app/agent/tools.py`), so an agent run can only touch its own session's data.
Tool invocations are captured per request and shown in the chat UI (`🔧 tool`).

### RAG

At upload: text → overlapping chunks (paragraph/sentence-aware) → embeddings →
`document_chunks` rows. Retrieval = cosine similarity with source labels
(`resume` / `job_description`). If no API key is present, a deterministic
**local hashing embedder** (`hash_embeddings.py`) keeps indexing/retrieval
working offline. Query grounding is injected into the gap, suggestion,
question-generation and agent prompts.

### Interview scoring rubric (structured, 0–10 each)

`relevance ×0.30 + technical_accuracy ×0.25 + structure ×0.15 +
completeness ×0.15 + communication ×0.15 = overall` (weights applied
server-side so scoring is consistent across providers), plus strengths,
improvements and a model answer grounded in the candidate's real resume.

### Human-approval export gate

Approved exports **edit the original resume PDF in place** (PyMuPDF redact +
re-insert): only the rephrased bullet wording changes — layout, fonts and
spacing stay exactly as in the uploaded file. A regenerated layout is the
fallback when there is no original PDF (DOCX/TXT uploads) or when a bullet
cannot be located.

```
analysis suggestions / agent propose_resume_edits
        └─► resume_edits.status = "pending_approval"
user edits wording ─► PUT  /resume/edits        (always back to pending)
user clicks approve ─► POST /resume/edits/approve
                        └─► renders PDF (PyMuPDF) → status "exported"
GET /resume/export ─► download (404 until approved)
```
There is **no code path** that renders the PDF without the explicit approve call.

## Quick start

### A. Docker (PostgreSQL — recommended)

```bash
cp .env.example .env         # add your OPENAI_API_KEY or GEMINI_API_KEY
docker compose up --build
# Web UI   → http://localhost:8090
# API docs → http://localhost:8000/docs
```

### B. Local dev (no Docker, SQLite)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env         # set LLM key; or export OPENAI_API_KEY=...

export DATABASE_URL=sqlite:///./data/dev.db
uvicorn app.main:app --host 0.0.0.0 --port 8000 &
python frontend/nicegui_app.py     # NiceGUI UI → http://localhost:8090
# (legacy) streamlit run frontend/streamlit_app.py --server.port 8501
```

Without an API key the app still boots: upload, extraction, RAG indexing and
the UI all work; LLM-dependent endpoints return a clear **503** explaining
which env var to set.

**Accepted inputs:** resume and job description as **PDF, DOCX or TXT** —
or paste the job description as **text** directly in the UI. The fit analysis
runs **automatically** right after a session is created (no extra clicks),
and the sidebar profile header shows the candidate's name parsed from the
resume.

**The job description is optional.** Upload only a resume and the agent runs
in **ATS mode** instead: a deterministic parser audit (contact info, standard
sections, length, bullets, quantified achievements, action verbs, clean text)
blended with an LLM quality pass produces the ATS score, plus resume fixes and
job-opening recommendations based on the resume's own skills and latest role.

**Job Postings ordering:** listings are sorted by **resume match score first,
posting date second** — the strongest fit on top, newest first within a tie.

### Configuration (`.env`)

| Var | Default | Notes |
|-----|---------|-------|
| `DATABASE_URL` | postgres local URL | `sqlite:///./data/dev.db` for dev |
| `LLM_PROVIDER` | `openai` | `openai` \| `gemini` |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | — / `gpt-4o-mini` | |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | — / `gemini-3.5-flash-lite` | |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embeddings |
| `LLM_TEMPERATURE` | `0.2` | |
| `UPLOAD_DIR` / `EXPORT_DIR` | `data/...` | |

## API reference (prefix `/api`)

| Method | Path | Description |
|--------|------|-------------|
| POST | `/sessions` | multipart upload: `resume` + `job_description` PDFs → extract, chunk, embed |
| GET | `/sessions/{id}` · `/sessions` | session detail / recent list |
| POST | `/sessions/{id}/analyze?force=` | run full analysis pipeline |
| GET | `/sessions/{id}/analysis` | persisted analysis |
| POST | `/sessions/{id}/chat` | agent turn → `{reply, tool_events[]}` |
| GET | `/sessions/{id}/messages` | chat history |
| POST | `/sessions/{id}/interview/questions` | generate question set |
| GET | `/sessions/{id}/interview/questions` | list (with `answered` flags) |
| POST | `/sessions/{id}/interview/answer` | submit answer → structured evaluation |
| GET | `/sessions/{id}/interview/report` | aggregated report |
| GET/PUT | `/sessions/{id}/resume/edits` | read / save bullet edits (→ pending) |
| POST | `/sessions/{id}/resume/edits/approve` | **human approval** → render PDF |
| GET | `/sessions/{id}/resume/export` | download approved PDF |
| GET | `/health` | status + whether an LLM key is configured |

Interactive docs: `http://localhost:8000/docs`

## Testing

```bash
# 1) no-key smoke test (upload/extract/RAG must pass; LLM steps SKIP)
.venv/bin/python scripts/make_sample_pdfs.py     # sample resume + JD
.venv/bin/python scripts/smoke_test.py http://localhost:8000

# 2) full-pipeline integration test with a scripted FAKE LLM
#    (16 checks: agent tool loop, scoring math, rubric, approval gate, PDF content)
.venv/bin/python scripts/test_with_fake_llm.py
```

The fake-LLM test injects a scripted `BaseChatModel` so every code path —
LangGraph tool selection, analysis persistence, RAG retrieval, interview
rubric maths (exact `7.7` weighted score), the approval gate, and even the
*approved wording appearing in the exported PDF* — runs without any API key.

## Project structure

```
app/
├── main.py                 # FastAPI app, CORS, lifespan, /health
├── config.py               # pydantic-settings
├── database.py             # engine/session (Postgres or SQLite)
├── models.py               # sessions, document_chunks, analyses, chat,
│                           # interview_q/a, resume_edits
├── schemas.py              # request/response models (incl. rubric)
├── llm.py                  # provider selection, llm_json structured helper
├── routers/                # sessions · analysis · agent_chat · interview · resume
├── services/
│   ├── pdf_service.py      # PyMuPDF extraction
│   ├── rag_service.py      # chunking, embeddings, cosine retrieval
│   ├── hash_embeddings.py  # offline embedding fallback
│   ├── analysis_service.py # parse → score → gaps → suggestions → summary
│   ├── interview_service.py# questions, evaluation, report
│   └── resume_export.py    # approved-PDF renderer
└── agent/
    ├── system_prompt.py    # grounding rules + tool-selection guidance
    ├── tools.py            # 7 session-bound tools
    ├── events.py           # per-request tool-call capture (shown in UI)
    └── graph.py            # LangGraph StateGraph loop
frontend/nicegui_app.py      # primary UI (NiceGUI, 6 pages, dark sidebar)
frontend/streamlit_app.py     # legacy 5-tab UI
scripts/                    # sample PDFs, smoke test, fake-LLM integration test
Dockerfile · docker-compose.yml · requirements.txt · .env.example
```

## Design decisions & limits

- **No invented experience**: parsing/suggestion/evaluation prompts forbid it,
  suggestions are RAG-grounded, and the PDF only ever contains resume facts
  plus rephrased bullets.
- **Score is deterministic**: `compute_match` is code, not an LLM guess, so it
  is reproducible and testable (unit-checked at exactly 82.0 in tests).
- **No OCR**: scanned/image PDFs are rejected with a clear 422.
- **Single-user demo**: no auth/multi-tenancy; sessions are unauthenticated UUIDs.
- **Embedding fallback**: without a key, retrieval uses a local hashing
  embedder (lexical-quality, not semantic); add a key for real embeddings.
- Vector storage is plain JSON + in-process cosine (fine for 2 documents per
  session); swap in `pgvector` if you scale past hundreds of chunks/session.
