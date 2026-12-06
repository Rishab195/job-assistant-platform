"""Render an approved, edited resume to PDF using PyMuPDF.

Two strategies:
1. In-place edit (preferred): copy the original resume PDF and swap only the
   rephrased bullet texts, preserving the original layout, fonts and spacing.
2. Regenerated layout: fallback when there is no original PDF (DOCX/TXT
   uploads) or when bullet texts cannot be located in the original.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf  # PyMuPDF

from app.services.analysis_service import ResumeProfile

PAGE_W, PAGE_H = 595, 842  # A4 in points
MARGIN_X = 50
TOP_Y = 52
BOTTOM_Y = PAGE_H - 50
CONTENT_W = PAGE_W - 2 * MARGIN_X

FONT = "helv"
FONT_BOLD = "hebo"


class _Writer:
    def __init__(self) -> None:
        self.doc = pymupdf.open()
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.y = TOP_Y

    def _new_page(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.y = TOP_Y

    def _ensure(self, need: float) -> None:
        if self.y + need > BOTTOM_Y:
            self._new_page()

    @staticmethod
    def _wrap(text: str, fontsize: float, font: str, width: float) -> list[str]:
        words = (text or "").split()
        if not words:
            return [""]
        lines: list[str] = []
        cur = words[0]
        for w in words[1:]:
            trial = f"{cur} {w}"
            if pymupdf.get_text_length(trial, fontname=font, fontsize=fontsize) <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        return lines

    def line(
        self,
        text: str,
        fontsize: float = 10,
        bold: bool = False,
        color: tuple = (0, 0, 0),
        indent: float = 0,
        gap_before: float = 0,
        gap_after: float = 3,
        width: float | None = None,
    ) -> None:
        font = FONT_BOLD if bold else FONT
        w = width if width is not None else CONTENT_W - indent
        self.y += gap_before
        for ln in self._wrap(text, fontsize, font, w):
            self._ensure(fontsize + 4)
            self.page.insert_text(
                (MARGIN_X + indent, self.y),
                ln,
                fontname=font,
                fontsize=fontsize,
                color=color,
            )
            self.y += fontsize + 3
        self.y += gap_after

    def rule(self, color=(0.35, 0.35, 0.35)) -> None:
        self._ensure(10)
        self.page.draw_line(
            (MARGIN_X, self.y),
            (PAGE_W - MARGIN_X, self.y),
            color=color,
            width=0.8,
        )
        self.y += 8

    def spacer(self, h: float = 6) -> None:
        self.y += h

    def save(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))
        self.doc.close()
        return str(path)


# ---------------------------------------------------------------------------
# In-place editing: keep the original PDF layout, swap only the wording
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _page_lines(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    """(rectangle, text) for every text line on the page, top-to-bottom."""
    items: list[tuple[pymupdf.Rect, str]] = []
    try:
        info = page.get_text("dict")
    except Exception:  # noqa: BLE001
        return items
    for block in info.get("blocks", []):
        for line in block.get("lines", []):
            text = "".join(span.get("text", "")
                           for span in line.get("spans", []))
            items.append((pymupdf.Rect(line["bbox"]), text))
    items.sort(key=lambda it: (round(it[0].y0, 1), it[0].x0))
    return items


def _span_style(page: pymupdf.Page, rect: pymupdf.Rect) -> tuple[float, str]:
    """Detect font size/name of the text inside `rect`."""
    try:
        info = page.get_text("dict")
    except Exception:  # noqa: BLE001
        return 10.0, "helv"
    for block in info.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if pymupdf.Rect(span["bbox"]).intersects(rect):
                    size = float(span.get("size") or 10.0)
                    font = "hebo" if "bold" in (span.get("font") or "").lower() else "helv"
                    return round(size, 1), font
    return 10.0, "helv"


def _find_in_doc(
    doc: pymupdf.Document, original: str
) -> tuple[int, list[pymupdf.Rect]] | None:
    """Locate `original` in the document -> (page_index, match_rects).

    Tries the exact string, a whitespace-normalised version, then a
    distinctive prefix (bullets often wrap across lines in the PDF).
    Only the first occurrence's line cluster is kept.
    """
    one_line = _normalize(original)
    if not one_line:
        return None
    candidates = [original, one_line]
    if len(one_line) > 60:
        candidates.append(one_line[:60])
    if len(one_line) > 40:
        candidates.append(one_line[:40])
    stripped = one_line.lstrip("\u2022\u00b7-\u2013* ")
    if stripped and stripped != one_line and len(stripped) > 40:
        candidates.append(stripped[:60])

    for page in doc:
        tried: set[str] = set()
        for cand in candidates:
            if cand in tried or len(cand) < 20:
                continue
            tried.add(cand)
            rects = page.search_for(cand)
            if not rects:
                continue
            # keep only the first occurrence cluster (contiguous lines)
            rects = sorted(rects, key=lambda r: r.y0)
            first_y = rects[0].y0
            cluster = [r for r in rects if r.y0 - first_y < 40]
            return page.number, cluster
    return None


_BULLET_PREFIX = ("\u2022", "\u00b7", "\u25cf", "\u2023", "-", "\u2013",
                  "\u2014", "*", "\u25aa")


def _starts_bullet(text: str) -> bool:
    t = (text or "").lstrip()
    return bool(t) and t.startswith(_BULLET_PREFIX)


def _paragraph_lines(
    page: pymupdf.Page, match_rects: list[pymupdf.Rect]
) -> list[pymupdf.Rect]:
    """Grow matched lines to the whole bullet/paragraph.

    Rules (a partial prefix match should redact the full bullet, but never
    its neighbours):
    * same indent (within 3.5pt) and a tight vertical gap (<4pt)
    * never cross a line that starts with a bullet marker (\u2022, \u00b7, -, ...)
    * at most 6 lines total, and the result must still cover the searched text
    """
    items = _page_lines(page)
    if not items:
        return list(match_rects)
    sel = [i for i, (rect, _t) in enumerate(items)
           if any(rect.intersects(m) for m in match_rects)]
    if not sel:
        return list(match_rects)
    lo, hi = min(sel), max(sel)

    def tight(a: pymupdf.Rect, b: pymupdf.Rect) -> bool:
        gap = b.y0 - a.y1
        return abs(a.x0 - b.x0) <= 3.5 and -1.0 <= gap < 4.0

    # expand up — but not past another bullet's marker line
    while lo > 0 and tight(items[lo - 1][0], items[lo][0]):
        if _starts_bullet(items[lo][1]) and not _starts_bullet(items[lo - 1][1]):
            # our top line is a bullet head; the line above belongs to
            # the previous bullet -> stop
            break
        lo -= 1
    # expand down — never across a new bullet marker
    while hi + 1 < len(items) and tight(items[hi][0], items[hi + 1][0]):
        if _starts_bullet(items[hi + 1][1]):
            break
        hi += 1

    if hi - lo + 1 > 6:  # sanity cap
        hi = lo + 5

    selected = [rect for rect, _t in items[lo : hi + 1]]

    # validation: the selected lines must actually cover the matched text
    joined = _normalize(" ".join(t for _r, t in items[lo : hi + 1]))
    matched_text = _normalize(" ".join(
        page.get_textbox(r) for r in match_rects if page.get_textbox(r)
    ))
    if matched_text and matched_text[:40] and matched_text[:40] not in joined:
        return list(match_rects)  # expansion lost the match -> use raw rects
    return selected


def _bottom_limit(
    page: pymupdf.Page,
    area: pymupdf.Rect,
    lines: list[tuple[pymupdf.Rect, str]],
) -> float:
    """Lowest y the replacement may use: just above the next text line."""
    limit = page.rect.y1 - 40
    for rect, _t in lines:
        if (rect.y0 >= area.y1 - 0.5 and rect.x1 > area.x0
                and rect.x0 < area.x1):
            return min(limit, rect.y0 - 1.5)
    return limit


def _wrapped_lines(text: str, fs: float, font: str, width: float) -> int:
    n = 0
    for para in (text or "").split("\n") or [""]:
        words = para.split() or [""]
        cur = words[0]
        n += 1
        for w in words[1:]:
            if pymupdf.get_text_length(f"{cur} {w}", fontname=font, fontsize=fs) <= width:
                cur = f"{cur} {w}"
            else:
                n += 1
                cur = w
    return n


def try_in_place_export(
    src_path: Path, out_path: Path, bullets: list[dict]
) -> bool:
    """Copy the original resume PDF and replace only the edited bullets.

    Layout, fonts, headers and spacing stay exactly as in the original:
    the old bullet lines are redacted in place and the revised wording is
    written back at the same position (same font size, auto-shrunk by at
    most 3pt if the new text is longer, using only the blank gap below the
    bullet). Returns False when any bullet cannot be located or fitted —
    the caller then falls back to a regenerated layout.
    """
    try:
        doc = pymupdf.open(str(src_path))
    except Exception:  # noqa: BLE001
        return False

    # ---- plan every replacement before mutating anything ----
    plan: list[tuple[int, list[pymupdf.Rect], pymupdf.Rect, str, float, str]] = []
    for b in bullets or []:
        original = (b.get("original") or "").strip()
        revised = (b.get("revised") or b.get("original") or "").strip()
        if not original or not revised or revised == original:
            continue  # nothing to change for this bullet
        hit = _find_in_doc(doc, original)
        if hit is None:
            doc.close()
            return False  # cannot preserve layout -> regenerator
        page_no, match_rects = hit
        page = doc[page_no]
        para = _paragraph_lines(page, match_rects)

        union = pymupdf.Rect(para[0])
        for r in para[1:]:
            union |= r
        bottom = _bottom_limit(page, union, _page_lines(page))
        area = pymupdf.Rect(
            union.x0 - 1, union.y0 - 1, union.x1 + 2, max(union.y1 + 1, bottom)
        )
        size, font = _span_style(page, union)
        # areas of different bullets must never overlap (would garble text)
        for prev_page, _p, prev_area, _r, _s, _f in plan:
            if prev_page == page_no and prev_area.intersects(area):
                doc.close()
                return False
        plan.append((page_no, para, area, revised, size, font))

    if not plan:
        doc.close()
        return False

    try:
        # ---- redact the original bullet lines (whole pages done at once) ----
        touched: set[int] = set()
        for page_no, para, _area, _rev, _size, _font in plan:
            page = doc[page_no]
            for r in para:
                page.add_redact_annot(r, fill=(1, 1, 1))
            touched.add(page_no)
        for pn in touched:
            doc[pn].apply_redactions(images=0)  # keep any graphics/photos

        # ---- write the revised wording back at the same spot ----
        for page_no, _para, area, revised, size, font in plan:
            page = doc[page_no]
            floor = max(7.0, size - 3.0)
            fs = size
            placed = False
            while fs >= floor:
                height = area.y1 - area.y0
                width = area.x1 - area.x0
                n = _wrapped_lines(revised, fs, font, width)
                if n * (fs * 1.16) <= height + 2:
                    rc = page.insert_textbox(
                        area, revised, fontsize=round(fs, 1),
                        fontname=font, align=0,
                    )
                    if rc >= 0:
                        placed = True
                        break
                fs -= 0.5
            if not placed:
                return False  # cannot fit the original area -> regenerator

        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(out_path))
        return True
    except Exception:  # noqa: BLE001 - any failure -> regenerated fallback
        return False
    finally:
        try:
            doc.close()
        except Exception:  # noqa: BLE001 - already closed
            pass


def render_resume_pdf(
    out_path: Path,
    profile: ResumeProfile | dict,
    bullets: list[dict],
    fallback_text: str = "",
    original_pdf_path: str | Path | None = None,
) -> str:
    """Write the final resume PDF.

    `bullets` is a list of {index, section, original, revised, ...}. Revised
    text replaces the original experience bullet with the same global index.

    When `original_pdf_path` points at the uploaded resume PDF, the exporter
    first tries an in-place edit (same layout, only wording changes). The
    regenerated layout is the fallback.
    """
    # 1) preferred: edit the original PDF in place (alignment untouched)
    if original_pdf_path:
        src = Path(original_pdf_path)
        if src.exists() and src.suffix.lower() == ".pdf":
            if try_in_place_export(src, out_path, bullets or []):
                return str(out_path)

    # 2) fallback: regenerated single-column layout
    if isinstance(profile, dict):
        profile = ResumeProfile.model_validate(profile or {})

    replacements: dict[int, str] = {}
    for b in bullets or []:
        try:
            replacements[int(b.get("index", -1))] = (
                b.get("revised") or b.get("original", "")
            )
        except (TypeError, ValueError):
            continue

    # flatten experience bullets with global indices (same order as analysis)
    experience_rows: list[tuple[str, str, int]] = []  # (label, bullet, index)
    idx = 0
    for exp in profile.experience:
        label = " — ".join(
            p for p in (exp.role, exp.company, exp.duration) if p
        )
        for b in exp.bullets:
            experience_rows.append((label, b, idx))
            idx += 1

    # which label groups have any row (so we print the heading once per job)
    w = _Writer()

    # Header
    name = profile.name or "Candidate"
    w.line(name, fontsize=20, bold=True, gap_after=2)
    contact_bits = [c for c in [profile.contact] if c]
    if contact_bits:
        w.line("  |  ".join(contact_bits), fontsize=9, color=(0.25, 0.25, 0.25),
               gap_after=4)
    w.rule()

    if profile.summary:
        w.line("SUMMARY", fontsize=11, bold=True, gap_after=2)
        w.line(profile.summary, fontsize=9.5, gap_after=6)

    if profile.skills:
        w.line("SKILLS", fontsize=11, bold=True, gap_after=2)
        w.line(", ".join(profile.skills), fontsize=9.5, gap_after=6)

    if experience_rows:
        w.line("EXPERIENCE", fontsize=11, bold=True, gap_after=4)
        current_label = None
        for label, original, bidx in experience_rows:
            if label != current_label:
                w.spacer(3)
                w.line(label, fontsize=10, bold=True, gap_after=2)
                current_label = label
            text = replacements.get(bidx, original) or original
            w.line(f"•  {text}", fontsize=9.5, indent=6, gap_after=2)

    if profile.projects:
        w.line("PROJECTS", fontsize=11, bold=True, gap_after=4)
        for p in profile.projects:
            w.line(f"•  {p}", fontsize=9.5, indent=6, gap_after=2)

    if profile.education:
        w.line("EDUCATION", fontsize=11, bold=True, gap_after=4)
        for e in profile.education:
            w.line(e, fontsize=9.5, gap_after=2)

    if profile.certifications:
        w.line("CERTIFICATIONS", fontsize=11, bold=True, gap_after=4)
        for c in profile.certifications:
            w.line(f"•  {c}", fontsize=9.5, indent=6, gap_after=2)

    # No parsed profile at all -> fall back to raw (edited) text
    if not (profile.experience or profile.skills or profile.education):
        w.line("RESUME", fontsize=11, bold=True, gap_after=4)
        for para in (fallback_text or "").split("\n\n"):
            w.line(para.replace("\n", " ").strip(), fontsize=9.5, gap_after=3)

    return w.save(out_path)
