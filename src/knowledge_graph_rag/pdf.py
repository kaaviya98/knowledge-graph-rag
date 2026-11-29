"""PDF ingestion: download a PDF and extract its text blocks with layout hints."""

import hashlib
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlparse

import httpx
import pymupdf

# Blocks starting in the top or bottom 6% of a page are treated as running
# headers/footers (page numbers, journal names) and skipped.
MARGIN_RATIO = 0.06


@dataclass(frozen=True)
class TextBlock:
    """A paragraph-like block of text from one page."""

    page: int  # 1-based page number
    text: str
    font_size: float  # largest font size in the block, used to detect headings


@dataclass(frozen=True)
class PdfDocument:
    id: str  # SHA-256 of the PDF bytes
    url: str
    title: str
    page_count: int
    blocks: list[TextBlock]


def download_pdf(url: str) -> bytes:
    response = httpx.get(url, follow_redirects=True, timeout=60)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        raise ValueError(f"URL did not return a PDF: {url}")
    return response.content


def compute_document_id(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()


def read_pdf(pdf_bytes: bytes, url: str) -> PdfDocument:
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        blocks = [
            block
            for page_index, page in enumerate(pdf)
            for block in _extract_page_blocks(page, page_number=page_index + 1)
        ]
        title = (pdf.metadata or {}).get("title") or _title_from_url(url)
        return PdfDocument(
            id=compute_document_id(pdf_bytes),
            url=url,
            title=title.strip(),
            page_count=pdf.page_count,
            blocks=blocks,
        )


def _extract_page_blocks(page: pymupdf.Page, page_number: int) -> list[TextBlock]:
    page_height = page.rect.height
    blocks: list[TextBlock] = []

    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:  # 0 = text, 1 = image
            continue

        top, bottom = block["bbox"][1], block["bbox"][3]
        if bottom < page_height * MARGIN_RATIO or top > page_height * (1 - MARGIN_RATIO):
            continue

        spans = [span for line in block["lines"] for span in line["spans"]]
        text = _join_lines(block["lines"])
        if not text:
            continue

        blocks.append(
            TextBlock(
                page=page_number,
                text=text,
                font_size=max(span["size"] for span in spans),
            )
        )

    return blocks


def _join_lines(lines: list[dict]) -> str:
    """Join a block's lines into one string, repairing words hyphenated across lines."""
    text = ""
    for line in lines:
        line_text = "".join(span["text"] for span in line["spans"]).strip()
        if not line_text:
            continue
        if text.endswith("-"):
            text = text[:-1] + line_text
        elif text:
            text = f"{text} {line_text}"
        else:
            text = line_text
    return text


def _title_from_url(url: str) -> str:
    return PurePosixPath(urlparse(url).path).stem or url
