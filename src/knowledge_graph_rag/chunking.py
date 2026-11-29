"""Section-aware chunking: split PDF text blocks into retrieval-sized chunks.

Rules (adapted from the video-pdf-rag-assistant parser):
- A heading closes the current chunk, so a chunk never spans two sections.
- Paragraphs are packed into a chunk until it reaches `max_chars`.
- When a chunk is closed for size, its last paragraph is repeated at the start of
  the next chunk (overlap), so a fact split across the boundary is not lost.
- Every chunk keeps its section title and page range for provenance.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

from knowledge_graph_rag.pdf import TextBlock

DEFAULT_MAX_CHARS = 1200
HEADING_SIZE_RATIO = 1.15  # 15% larger than body text => heading
MAX_HEADING_CHARS = 120

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    chunk_index: int
    section: str
    text: str
    page_start: int
    page_end: int

    @property
    def text_for_embedding(self) -> str:
        """Prefix the section title so the embedding knows the chunk's topic."""
        return f"{self.section}\n\n{self.text}" if self.section else self.text


@dataclass
class _Paragraph:
    text: str
    page: int


@dataclass
class _ChunkBuilder:
    section: str = ""
    paragraphs: list[_Paragraph] = field(default_factory=list)

    @property
    def size(self) -> int:
        return sum(len(paragraph.text) for paragraph in self.paragraphs)


def chunk_blocks(
    blocks: list[TextBlock],
    document_id: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Chunk]:
    body_font_size = _most_common_font_size(blocks)
    chunks: list[Chunk] = []
    builder = _ChunkBuilder()

    def close_chunk() -> None:
        if builder.paragraphs:
            chunks.append(_build_chunk(builder, document_id, chunk_index=len(chunks)))

    for block in blocks:
        if _is_heading(block, body_font_size):
            close_chunk()
            builder = _ChunkBuilder(section=block.text)
            continue

        for piece in _split_long_text(block.text, max_chars):
            if builder.paragraphs and builder.size + len(piece) > max_chars:
                close_chunk()
                last_paragraph = builder.paragraphs[-1]
                overlap_fits = len(last_paragraph.text) + len(piece) <= max_chars
                builder = _ChunkBuilder(
                    section=builder.section,
                    paragraphs=[last_paragraph] if overlap_fits else [],
                )
            builder.paragraphs.append(_Paragraph(text=piece, page=block.page))

    close_chunk()
    return chunks


def _most_common_font_size(blocks: list[TextBlock]) -> float:
    """Body text is the font size covering the most characters."""
    sizes = Counter()
    for block in blocks:
        sizes[round(block.font_size, 1)] += len(block.text)
    return sizes.most_common(1)[0][0] if sizes else 0.0


def _is_heading(block: TextBlock, body_font_size: float) -> bool:
    return (
        body_font_size > 0
        and block.font_size >= body_font_size * HEADING_SIZE_RATIO
        and len(block.text) <= MAX_HEADING_CHARS
    )


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """Split a paragraph longer than max_chars at sentence boundaries."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_BOUNDARY.split(text):
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _build_chunk(builder: _ChunkBuilder, document_id: str, chunk_index: int) -> Chunk:
    pages = [paragraph.page for paragraph in builder.paragraphs]
    return Chunk(
        id=f"{document_id}:{chunk_index}",
        document_id=document_id,
        chunk_index=chunk_index,
        section=builder.section,
        text="\n\n".join(paragraph.text for paragraph in builder.paragraphs),
        page_start=min(pages),
        page_end=max(pages),
    )
