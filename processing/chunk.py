"""Blocks -> chunks that make sense on their own."""

from dataclasses import dataclass, field

from .clean import remove_injections, sentences
from .extract import Block


@dataclass
class Chunk:
    text: str
    title: str
    section: str
    pages: list[int] = field(default_factory=list)

    @property
    def embed_text(self) -> str:
        """The document title gives a short chunk its topic. The file name is left out on purpose:
        renaming a file must not change its embeddings."""
        return f"{self.title}. {self.text}" if self.title else self.text


@dataclass
class _Unit:
    text: str
    page: int | None
    section: str
    row: bool

    @property
    def words(self) -> int:
        return len(self.text.split())


def _units(blocks: list[Block]) -> tuple[str, list[_Unit], bool]:
    title, section, seen, units, flagged = "", "", set(), [], False
    carry = ""  # a sentence cut in half by a page break
    for i, b in enumerate(blocks):
        if b.kind == "title":
            title = b.text
            continue
        if b.kind == "heading":
            section, seen, carry = b.text, set(), ""
            continue
        text, hit = remove_injections(b.text)
        flagged |= hit
        if not text:
            continue
        if b.kind == "row":
            units.append(_Unit(text, b.page, section, True))
            continue
        parts = sentences(f"{carry} {text}".strip())
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        cut = nxt and nxt.kind == "text" and nxt.page != b.page and text[-1] not in ".!?:;"
        carry = parts.pop() if cut else ""
        for s in parts:
            if s not in seen:  # boilerplate repeated inside one section hides the sentence that matters
                seen.add(s)
                units.append(_Unit(s, b.page, section, False))
    return title, units, flagged


def chunk_blocks(blocks: list[Block], target: int = 140, overlap: int = 30) -> tuple[list[Chunk], bool]:
    """About `target` words each. Never cuts a sentence or a table row. Short neighbouring sections share
    a chunk; a long section is split with `overlap` words repeated. Also returns whether instructions to
    an AI were removed."""
    title, units, flagged = _units(blocks)
    chunks: list[Chunk] = []
    buf: list[_Unit] = []

    def emit():
        lines, section = [], None
        for u in buf:
            if u.section != section:
                section = u.section
                if section:
                    lines.append(f"[{section}]")
            lines.append(u.text)
        names = list(dict.fromkeys(u.section for u in buf if u.section))
        pages = sorted({u.page for u in buf if u.page})
        chunks.append(Chunk("\n".join(lines), title, " / ".join(names), pages))

    for i, u in enumerate(units):
        if buf and sum(x.words for x in buf) + u.words > target:
            emit()
            tail, n = [], 0
            if u.section == buf[-1].section and not u.row:  # overlap only inside one running text
                for x in reversed(buf):
                    if x.section != u.section or x.row or n + x.words > overlap * 1.5:
                        break
                    tail.insert(0, x)
                    n += x.words
            buf = tail
        elif buf and u.section != buf[-1].section:
            # Keep a section whole when it fits in a chunk of its own but not in this one
            size = 0
            for x in units[i:]:
                if x.section != u.section:
                    break
                size += x.words
            if sum(x.words for x in buf) + size > target >= size:
                emit()
                buf = []
        buf.append(u)
    if buf:
        emit()
    return chunks, flagged
