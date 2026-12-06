"""FastAPI entrypoint for the Job Assistant Platform."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import Base, engine
from app.llm import has_llm_key
from app.routers import agent_chat, analysis, interview, jobs, resume, sessions
from app.schemas import HealthOut

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    for path in (settings.upload_dir, settings.export_dir):
        __import__("pathlib").Path(path).mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    logger.info(
        "Database ready (%s) | provider=%s | llm_key=%s",
        settings.database_url.split("@")[-1],
        settings.llm_provider,
        "configured" if has_llm_key() else "MISSING",
    )
    yield


app = FastAPI(
    title="Job Assistant Platform",
    description=(
        "Job Assistant Platform — end-to-end agentic assistant: PDF resume/JD ingestion, RAG, "
        "LangGraph tool-calling agent, skill-match scoring, interview mock "
        "with structured evaluation, and human-approved resume export."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_PREFIX = "/api"
app.include_router(sessions.router, prefix=API_PREFIX)
app.include_router(analysis.router, prefix=API_PREFIX)
app.include_router(agent_chat.router, prefix=API_PREFIX)
app.include_router(interview.router, prefix=API_PREFIX)
app.include_router(resume.router, prefix=API_PREFIX)
app.include_router(jobs.router, prefix=API_PREFIX)


@app.get("/health", response_model=HealthOut, tags=["meta"])
def health() -> HealthOut:
    s = get_settings()
    return HealthOut(
        status="ok",
        llm_configured=has_llm_key(),
        provider=s.llm_provider.lower(),
        database=s.database_url.split("://")[0],
    )


@app.get("/", tags=["meta"])
def root():
    return {
        "service": "job-assistant-platform",
        "docs": "/docs",
        "health": "/health",
    }
