"""Document extraction and upload handling (PDF / DOCX / TXT).

PDF uses PyMuPDF; DOCX uses python-docx; plain text is decoded directly.
Note: scanned/image-only PDFs yield little text (no OCR in this stack).
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pymupdf  # PyMuPDF


class PdfExtractionError(Exception):
    pass


SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".md"}


def extract_pdf_text(source: str | bytes) -> tuple[str, int]:
    """Extract plain text from a PDF.

    Returns (text, page_count). `source` is a file path or raw PDF bytes.
    """
    try:
        if isinstance(source, bytes):
            doc = pymupdf.open(stream=source, filetype="pdf")
        else:
            doc = pymupdf.open(source)
    except Exception as exc:  # noqa: BLE001 - surface a clean error to the API
        raise PdfExtractionError(f"Could not open PDF: {exc}") from exc

    try:
        pages = [page.get_text("text") for page in doc]
        text = "\n\n".join(pages)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip(), doc.page_count
    finally:
        doc.close()


def extract_docx_text(data: bytes) -> tuple[str, int]:
    """Extract plain text from a DOCX file (paragraphs + tables).

    Returns (text, estimated_page_count).
    """
    try:
        from docx import Document  # python-docx
    except ImportError as exc:  # pragma: no cover - dependency is required
        raise PdfExtractionError(
            "python-docx is not installed — run `pip install python-docx`."
        ) from exc
    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise PdfExtractionError(f"Could not open DOCX: {exc}") from exc

    parts: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                t = cell.text.strip()
                if t and t not in parts:
                    parts.append(t)
    text = "\n".join(parts).strip()
    return text, _estimate_pages(text)


def extract_txt_text(data: bytes) -> tuple[str, int]:
    """Decode plain text (UTF-8 with fallbacks). Returns (text, est. pages)."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    else:  # pragma: no cover - latin-8 never fails
        text = data.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n").strip()
    return text, _estimate_pages(text)


def _estimate_pages(text: str) -> int:
    """Rough page count for non-PDF sources (~3000 chars/page)."""
    if not text:
        return 0
    return max(1, -(-len(text) // 3000))


def extract_document(filename: str, data: bytes) -> tuple[str, int]:
    """Dispatch on file type: .pdf / .docx / .txt / .md.

    Returns (text, page_count). Raises PdfExtractionError on unsupported
    types or extraction failures.
    """
    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf" or data[:5] == b"%PDF-":
        return extract_pdf_text(data)
    if ext == ".docx" or (data[:4] == b"PK\x03\x04" and ext == ""):
        return extract_docx_text(data)
    if ext in {".txt", ".md", ".text"} or not ext:
        return extract_txt_text(data)
    raise PdfExtractionError(
        f"Unsupported file type '{ext}' — please upload a PDF, DOCX or TXT file."
    )


def save_upload(directory: Path, filename: str, data: bytes) -> Path:
    """Persist an uploaded file, returning its path (keeps real extension)."""
    directory.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^\w.\-]+", "_", Path(filename).name) or "upload.txt"
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        safe_name += ".pdf" if data[:5] == b"%PDF-" else ".txt"
    path = directory / safe_name
    path.write_bytes(data)
    return path


def looks_like_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"
