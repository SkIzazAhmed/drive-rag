"""File bytes -> ordered blocks (title, heading, text, table row). One function per file type."""

import io
import re
from collections import Counter
from dataclasses import dataclass

from .clean import normalize

PDF = "application/pdf"
TXT = "text/plain"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
GOOGLE_DOC = "application/vnd.google-apps.document"
FILE_TYPES = {PDF: "pdf", TXT: "txt", DOCX: "docx", GOOGLE_DOC: "gdoc"}


@dataclass
class Block:
    kind: str  # title | heading | text | row
    text: str
    page: int | None = None


class Unreadable(Exception):
    """This file cannot be read. `retry` is True when trying again later could help."""

    def __init__(self, reason: str, retry: bool = False):
        super().__init__(reason)
        self.reason, self.retry = reason, retry


def extract(data: bytes, mime: str) -> list[Block]:
    if not data:
        raise Unreadable("the file is empty")
    reader = {PDF: _pdf, TXT: _txt, DOCX: _docx, GOOGLE_DOC: _docx}[mime]
    blocks = [Block(b.kind, t, b.page) for b in reader(data) if (t := normalize(b.text))]
    if not blocks:
        raise Unreadable("no text was found in the file")
    return blocks


# --- tables (shared by PDF and Word) -------------------------------------------------
def table_rows(rows, header: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Write every row together with its column names, so a row still makes sense alone:
    'Grade and city tier: G7, Tier 2; Hotel (INR): 6400'. `header` is the one from the previous
    page, used when a table continues without repeating it."""
    rows = [[re.sub(r"\s+", " ", c or "").strip() for c in r] for r in rows]
    if not rows:
        return [], header or []
    continues = header and len(header) == len(rows[0]) and any(re.search(r"\d", c) for c in rows[0][1:])
    if not continues:
        header, rows = rows[0], rows[1:]
    return ["; ".join(f"{h}: {c}" if h else c for h, c in zip(header, r) if c) + "." for r in rows if any(r)], header


# --- PDF ----------------------------------------------------------------------------
def _pdf(data: bytes):
    import pymupdf

    pymupdf.TOOLS.mupdf_display_errors(False)
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        raise Unreadable("the PDF is damaged") from e
    if doc.needs_pass:
        raise Unreadable("the PDF is password-protected")
    if doc.page_count == 0:
        raise Unreadable("the PDF is damaged")

    lines_by_page = [_lines(p) for p in doc]
    sizes = Counter()
    for lines in lines_by_page:
        for ln in lines:
            sizes[ln["size"]] += len(ln["text"])
    body = sizes.most_common(1)[0][0] if sizes else 0
    margin = Counter(t for lines in lines_by_page for t in {_shape(ln["text"]) for ln in lines if ln["margin"]})

    header, para, blocks = None, [], []

    def flush():
        if para:
            blocks.append(Block("text", " ".join(t for t, _ in para), para[0][1]))
            para.clear()

    for number, (page, lines) in enumerate(zip(doc, lines_by_page), 1):
        if sum(len(ln["text"]) for ln in lines) < 20:
            flush()
            blocks += [Block("text", t, number) for t in _ocr(page)]
            continue
        tables = [(pymupdf.Rect(t.bbox), t.extract()) for t in page.find_tables().tables]
        items = [("table", r.y0, rows) for r, rows in tables]
        for ln in lines:
            if any(pymupdf.Rect(ln["bbox"]) in r for r, _ in tables):
                continue
            # Running headers and footers: in the page margin AND (repeated, small, or a page number)
            if ln["margin"] and (margin[_shape(ln["text"])] > 1 or ln["size"] < body * 0.95
                                 or re.fullmatch(r"(page )?\d+( of \d+)?", ln["text"].strip(), re.I)):
                continue
            items.append(("line", ln["bbox"][1], ln))
        last_y = None
        for kind, y, item in sorted(items, key=lambda i: i[1]):
            if kind == "table":
                flush()
                rows, header = table_rows(item, header)
                blocks += [Block("row", r, number) for r in rows]
            elif item["size"] > body * 1.15 or (item["bold"] and len(item["text"].split()) <= 12):
                flush()
                blocks.append(Block("title" if not blocks else "heading", item["text"], number))
            else:
                if last_y is not None and y - last_y > item["size"] * 1.8:  # a gap starts a new paragraph
                    flush()
                para.append((item["text"], number))
            last_y = y
    flush()
    return blocks


def _shape(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip())


def _lines(page):
    out, h = [], page.rect.height
    for block in page.get_text("dict")["blocks"]:
        for ln in block.get("lines", []):
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if spans:
                out.append({
                    "text": "".join(s["text"] for s in ln["spans"]),
                    "bbox": ln["bbox"],
                    "size": round(max(s["size"] for s in spans), 1),
                    "bold": all("bold" in s["font"].lower() for s in spans),
                    "margin": ln["bbox"][3] < h * 0.06 or ln["bbox"][1] > h * 0.94,
                })
    return out


def _ocr(page) -> list[str]:
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=200)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    try:
        text = pytesseract.image_to_string(image)
    except pytesseract.TesseractNotFoundError as e:
        raise Unreadable("this is a scan and needs OCR: install Tesseract, then sync again", retry=True) from e
    return [ln for ln in text.splitlines() if ln.strip()]


# --- Word and Google Docs ------------------------------------------------------------
def _docx(data: bytes):
    import docx
    from docx.table import Table

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as e:
        raise Unreadable("the Word file is damaged") from e
    blocks = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            rows, _ = table_rows([[c.text for c in r.cells] for r in item.rows])
            blocks += [Block("row", r) for r in rows]
            continue
        style = (item.style.name if item.style is not None else "").lower()
        if style.startswith(("heading", "title")):
            blocks.append(Block("title" if not blocks else "heading", item.text))
        else:
            blocks.append(Block("text", item.text))
    return blocks


# --- plain text ----------------------------------------------------------------------
def _txt(data: bytes):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")  # old Windows files: é, £, curly quotes
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    blocks = [Block("text", ln) for ln in lines]
    if len(lines) > 1 and len(lines[0].split()) <= 12 and lines[0][-1] not in ".!?":
        blocks[0].kind = "title"
    return blocks
