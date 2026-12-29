"""The search interface. FAISS and OpenSearch both implement it, so the rest of the app never knows which is used."""

import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np

STOP = set("""a about all am an and any are as at be been but by can could did do does for from get gets give had has
have how i if in into is it its me my no not of on or our ours please s shall should so some tell than that the their
them then there these they this to us was we were what when where which who whom why will with would you your""".split())


class SearchError(RuntimeError):
    """The index is unavailable. The message is safe to show to the user."""


@dataclass(frozen=True)
class Filters:
    folder: str | None = None
    file_type: str | None = None
    file_name: str | None = None
    doc_id: str | None = None
    modified_after: str | None = None  # RFC 3339, same format as Drive
    include_archived: bool = False


@dataclass
class Hit:
    chunk: dict
    cosine: float


class SearchIndex(Protocol):
    name: str

    def replace_doc(self, doc_id: str, chunks: list[dict], vectors: np.ndarray) -> None: ...

    def update_doc(self, doc_id: str, fields: dict) -> None: ...

    def delete_doc(self, doc_id: str) -> None: ...

    def search(self, vector: np.ndarray, words: set[str], filters: Filters, n: int) -> list[Hit]:
        """The best `n` chunks by meaning plus the best `n` by keyword, without repeats."""

    def doc_freq(self, words: set[str]) -> tuple[int, dict[str, int]]:
        """Number of chunks, and how many of them contain each word."""

    def count(self) -> int: ...

    def clear(self) -> None: ...


def stem(word: str) -> str:
    for end, new in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("s", "")):
        if word.endswith(end) and len(word) - len(end) >= 3 and not (end == "s" and word.endswith("ss")):
            return word[: -len(end)] + new
    return word


def keywords(text: str) -> set[str]:
    """Lower-case word stems. Codes such as SOP-SEC-014 are kept whole as well as split."""
    out = set()
    for w in re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.lower()):
        for part in {w, *w.split("-")}:
            if part not in STOP:
                out.add(stem(part))
    return out


def chunk_words(chunk: dict) -> set[str]:
    return keywords(f"{chunk['file_name']} {chunk['title']} {chunk['chunk_text']}")
