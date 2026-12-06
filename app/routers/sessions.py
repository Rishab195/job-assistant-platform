"""Session creation: upload resume + JD (PDF/DOCX/TXT) or paste JD text."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session as DbSession

from app.config import get_settings
from app.database import get_db
from app.models import Session as SessionModel
from app.schemas import SessionListOut, SessionOut
from app.services.pdf_service import (
    PdfExtractionError,
    extract_document,
    save_upload,
)
from app.services.rag_service import RAGIndex

router = APIRouter(tags=["sessions"])

MIN_TEXT_CHARS = 40


async def _read_document(upload: UploadFile, label: str) -> tuple[bytes, str]:
    """Read an uploaded file and validate its type (pdf/docx/txt)."""
    settings = get_settings()
    data = await upload.read()
    if len(data) > settings.max_pdf_bytes:
        raise HTTPException(
            413, f"{label} exceeds {settings.max_pdf_bytes // (1024*1024)} MB"
        )
    if not data:
        raise HTTPException(422, f"{label} is empty")
    name = upload.filename or ""
    ext = Path(name).suffix.lower()
    looks_pdf = data[:5] == b"%PDF-"
    looks_zip = data[:4] == b"PK\x03\x04"  # docx is a zip container
    if ext not in {".pdf", ".docx", ".txt", ".md", ""}:
        raise HTTPException(
            422, f"{label}: unsupported type '{ext}' — use PDF, DOCX or TXT."
        )
    if ext == ".pdf" and not looks_pdf:
        raise HTTPException(422, f"{label} is not a valid PDF")
    if ext == ".docx" and not looks_zip:
        raise HTTPException(422, f"{label} is not a valid DOCX")
    return data, (ext or (".pdf" if looks_pdf else ".txt"))


@router.post("/sessions", response_model=SessionOut, status_code=201)
async def create_session(
    resume: UploadFile = File(..., description="Resume (PDF, DOCX or TXT)"),
    job_description: UploadFile | None = File(
        None, description="Job description file (PDF, DOCX or TXT)"
    ),
    job_description_text: str | None = Form(
        None, description="Job description as plain text (alternative to a file)"
    ),
    db: DbSession = Depends(get_db),
):
    settings = get_settings()

    resume_bytes, resume_ext = await _read_document(resume, "Resume")

    # JD comes either as a file or as pasted text
    jd_pasted = bool(job_description_text and job_description_text.strip())
    if job_description is not None and job_description.filename:
        jd_bytes, jd_ext = await _read_document(job_description, "Job description")
        jd_filename = job_description.filename or f"job_description{jd_ext}"
    elif jd_pasted:
        jd_bytes = job_description_text.strip().encode("utf-8")
        jd_ext = ".txt"
        jd_filename = "pasted_job_description.txt"
    else:
        # JD is optional: resume-only sessions get an ATS score + job
        # recommendations instead of a JD fit analysis.
        jd_bytes = None
        jd_ext = ""
        jd_filename = ""

    # extract text (PyMuPDF / python-docx / plain decode)
    try:
        resume_text, resume_pages = extract_document(
            resume.filename or f"resume{resume_ext}", resume_bytes
        )
        if jd_bytes is not None:
            jd_text, jd_pages = extract_document(jd_filename, jd_bytes)
        else:
            jd_text, jd_pages = "", 0
    except PdfExtractionError as exc:
        raise HTTPException(422, str(exc)) from exc

    if len(resume_text) < MIN_TEXT_CHARS:
        raise HTTPException(
            422,
            "Resume has almost no extractable text (likely a scanned image "
            "PDF). OCR is not part of this stack — please upload a text-based "
            "PDF, a DOCX or a TXT file.",
        )
    if jd_bytes is not None and len(jd_text) < MIN_TEXT_CHARS:
        raise HTTPException(
            422,
            "Job description has almost no extractable text (scanned/image "
            "PDF?). Try pasting the JD text instead.",
        )

    session = SessionModel(
        resume_filename=resume.filename or f"resume{resume_ext}",
        jd_filename=jd_filename,
        resume_text=resume_text,
        jd_text=jd_text,
        resume_pages=resume_pages,
        jd_pages=jd_pages,
        resume_chars=len(resume_text),
        jd_chars=len(jd_text),
        status="uploaded",
    )
    db.add(session)
    db.flush()

    # persist files
    base = Path(settings.upload_dir) / session.id
    session.resume_path = str(save_upload(base, session.resume_filename, resume_bytes))
    session.jd_path = (
        str(save_upload(base, jd_filename, jd_bytes))
        if jd_bytes is not None
        else ""
    )

    # build the RAG index (chunks + embeddings)
    try:
        RAGIndex.build_and_save(session.id, db, resume_text, jd_text)
    except Exception as exc:  # noqa: BLE001 - upload must not fail on embeddings
        db.rollback()
        raise HTTPException(500, f"Failed to index documents: {exc}") from exc

    db.commit()
    db.refresh(session)
    return session


@router.get("/sessions", response_model=SessionListOut)
def list_sessions(db: DbSession = Depends(get_db)):
    rows = (
        db.query(SessionModel)
        .order_by(SessionModel.created_at.desc())
        .limit(30)
        .all()
    )
    return SessionListOut(sessions=[SessionOut.model_validate(r) for r in rows])


@router.get("/sessions/{session_id}", response_model=SessionOut)
def get_session(session_id: str, db: DbSession = Depends(get_db)):
    session = db.get(SessionModel, session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    return session
