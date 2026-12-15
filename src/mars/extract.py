"""Text extraction for .txt, .docx and .pdf, with page-level OCR fallback."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

SUPPORTED = (".txt", ".docx", ".pdf")


class MarsError(Exception):
    """An error with a message that is safe to show to the user."""


@dataclass
class Extraction:
    text: str
    file_type: str
    page_count: int | None = None
    ocr_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Hints taken from the file itself (document properties / largest font on page 1).
    title_hint: str | None = None
    author_hint: str | None = None


_JUNK_PROP = ("", "anonymous", "(anonymous)", "unknown", "untitled", "none", "null", "admin", "user", "python-docx")


def _prop(v: str | None) -> str | None:
    v = (v or "").strip()
    return None if v.lower() in _JUNK_PROP or v.lower().startswith("microsoft word") else v


def file_type(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def _tesseract_available() -> bool:
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _read_txt(path: str, ex: Extraction) -> None:
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            ex.text = raw.decode(enc)
            if enc != "utf-8-sig":
                ex.warnings.append("File is not valid UTF-8; decoded as Windows-1252.")
            return
        except UnicodeDecodeError:
            continue
    ex.text = raw.decode("latin-1")
    ex.warnings.append("File encoding unknown; decoded as Latin-1, text may contain wrong characters.")


def _read_docx(path: str, ex: Extraction) -> None:
    import docx  # python-docx
    from docx.opc.exceptions import PackageNotFoundError

    try:
        d = docx.Document(path)
    except (PackageNotFoundError, KeyError, ValueError) as e:
        raise MarsError(f"Cannot open {os.path.basename(path)} as a .docx file (corrupt, or an old .doc renamed?): {e}")
    parts = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    ex.text = "\n".join(parts)
    cp = d.core_properties
    ex.title_hint = _prop(cp.title)
    ex.author_hint = _prop(cp.author)
    if not ex.title_hint:
        for p in d.paragraphs:
            if p.text.strip() and p.style is not None and p.style.name in ("Title", "Heading 1"):
                ex.title_hint = p.text.strip()
                break


def _largest_font_line(page) -> str | None:
    """Text of the largest-font block on a page (a good title guess for papers/reports)."""
    best_size, best_lines = 0.0, []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            txt = "".join(s["text"] for s in line["spans"]).strip()
            if not txt or not line["spans"]:
                continue
            size = round(max(s["size"] for s in line["spans"]), 1)
            if size > best_size + 0.5:
                best_size, best_lines = size, [txt]
            elif abs(size - best_size) <= 0.5 and best_lines:
                best_lines.append(txt)
    return " ".join(best_lines) if best_lines else None


def _read_pdf(path: str, ex: Extraction, ocr: bool, threshold: int) -> None:
    import pymupdf as fitz

    try:
        doc = fitz.open(path)
    except Exception as e:
        raise MarsError(f"Cannot open {os.path.basename(path)} as a PDF: {e}")
    if doc.needs_pass:
        raise MarsError(f"{os.path.basename(path)} is password protected.")
    ex.page_count = len(doc)
    meta = doc.metadata or {}
    ex.title_hint = _prop(meta.get("title"))
    ex.author_hint = _prop(meta.get("author"))
    can_ocr = ocr and _tesseract_available()
    skipped_scanned = []
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if i == 0 and not ex.title_hint:
            ex.title_hint = _largest_font_line(page)
        if len(text.strip()) < threshold and page.get_images():
            if can_ocr:
                import io

                import pytesseract
                from PIL import Image

                pix = page.get_pixmap(dpi=200)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text = (text + "\n" + pytesseract.image_to_string(img)).strip()
                ex.ocr_pages.append(i + 1)
            else:
                skipped_scanned.append(i + 1)
        pages.append(text)
    doc.close()
    if skipped_scanned:
        why = "OCR disabled (--no-ocr)" if not ocr else "Tesseract/pytesseract not installed"
        ex.warnings.append(
            f"{len(skipped_scanned)} page(s) look scanned (little text, has images) but were not OCR'd "
            f"because {why}: pages {skipped_scanned[:10]}{'...' if len(skipped_scanned) > 10 else ''}."
        )
    ex.text = "\n\n".join(pages)


def extract_text(path: str, ocr: bool = True, ocr_threshold: int = 200) -> Extraction:
    if not os.path.isfile(path):
        raise MarsError(f"File not found: {path}")
    ft = file_type(path)
    if ft == ".doc":
        raise MarsError("Legacy .doc files are not supported; save the file as .docx first.")
    if ft not in SUPPORTED:
        raise MarsError(f"Unsupported file type '{ft or '(none)'}'. Supported: {', '.join(SUPPORTED)}.")
    if os.path.getsize(path) == 0:
        raise MarsError(f"{os.path.basename(path)} is empty (0 bytes).")
    ex = Extraction(text="", file_type=ft.lstrip("."))
    if ft == ".txt":
        _read_txt(path, ex)
    elif ft == ".docx":
        _read_docx(path, ex)
    else:
        _read_pdf(path, ex, ocr, ocr_threshold)
    ex.text = ex.text.replace("\x00", "")
    if len(ex.text.split()) < 5:
        ex.warnings.append("Very little text could be extracted (<5 words); metadata will be unreliable.")
    return ex
