"""Resume edit + human-approval export endpoints.

Flow:  suggestions/edits saved as `pending_approval`
       -> user reviews and PUTs final bullets
       -> user explicitly approves (POST .../approve)
       -> PDF rendered with PyMuPDF -> `exported`
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session as DbSession

from app.config import get_settings
from app.database import get_db
from app.models import Analysis, ResumeEdit, Session as SessionModel
from app.schemas import ResumeEditIn, ResumeEditOut
from app.services.analysis_service import ResumeProfile
from app.services.resume_export import render_resume_pdf

router = APIRouter(tags=["resume"])


def _session(db: DbSession, session_id: str) -> SessionModel:
    s = db.get(SessionModel, session_id)
    if s is None:
        raise HTTPException(404, "Session not found")
    return s


def _to_out(edit: ResumeEdit, download_url: str | None = None) -> ResumeEditOut:
    return ResumeEditOut(
        id=edit.id,
        session_id=edit.session_id,
        bullets=edit.bullets or [],
        status=edit.status,
        export_path=edit.export_path or "",
        updated_at=edit.updated_at,
        approved_at=edit.approved_at,
        download_url=download_url,
    )


@router.get("/sessions/{session_id}/resume/edits", response_model=ResumeEditOut)
def get_edits(session_id: str, db: DbSession = Depends(get_db)):
    _session(db, session_id)
    edit = db.query(ResumeEdit).filter_by(session_id=session_id).first()
    if edit is None:
        raise HTTPException(404, "No resume edits for this session yet")
    url = f"/api/sessions/{session_id}/resume/export" if edit.export_path else None
    return _to_out(edit, url)


@router.put("/sessions/{session_id}/resume/edits", response_model=ResumeEditOut)
def save_edits(
    session_id: str, body: ResumeEditIn, db: DbSession = Depends(get_db)
):
    """Save (or update) edited bullets. Always lands in pending_approval —
    export is impossible until an explicit human approval."""
    _session(db, session_id)
    if not body.bullets:
        raise HTTPException(422, "No bullets supplied")

    edit = db.query(ResumeEdit).filter_by(session_id=session_id).first()
    if edit is None:
        edit = ResumeEdit(session_id=session_id)
        db.add(edit)

    edit.bullets = [b.model_dump() for b in body.bullets]
    edit.status = "pending_approval"
    edit.export_path = ""
    edit.approved_at = None
    db.commit()
    db.refresh(edit)
    return _to_out(edit)


@router.post("/sessions/{session_id}/resume/edits/approve", response_model=ResumeEditOut)
def approve_and_export(session_id: str, db: DbSession = Depends(get_db)):
    """HUMAN APPROVAL GATE: renders the final PDF only after this call."""
    session = _session(db, session_id)
    edit = db.query(ResumeEdit).filter_by(session_id=session_id).first()
    if edit is None or not edit.bullets:
        raise HTTPException(404, "No resume edits to approve")

    analysis = db.query(Analysis).filter_by(session_id=session_id).first()
    if analysis is None:
        raise HTTPException(400, "Run the analysis first — the PDF needs the parsed profile.")

    settings = get_settings()
    out_path = Path(settings.export_dir) / f"{session_id}_resume.pdf"
    try:
        render_resume_pdf(
            out_path,
            ResumeProfile.model_validate(analysis.resume_profile or {}),
            edit.bullets or [],
            fallback_text=session.resume_text,
            original_pdf_path=session.resume_path,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"PDF rendering failed: {exc}") from exc

    edit.status = "exported"
    edit.export_path = str(out_path)
    edit.approved_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(edit)
    return _to_out(edit, f"/api/sessions/{session_id}/resume/export")


@router.get("/sessions/{session_id}/resume/export")
def download_export(session_id: str, db: DbSession = Depends(get_db)):
    _session(db, session_id)
    edit = db.query(ResumeEdit).filter_by(session_id=session_id).first()
    if edit is None or edit.status != "exported" or not edit.export_path:
        raise HTTPException(404, "No exported resume yet — approve the edits first")
    path = Path(edit.export_path)
    if not path.exists():
        raise HTTPException(404, "Export file missing on disk")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=f"resume_{session_id[:8]}.pdf",
    )
