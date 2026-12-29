"""Text clean-up, and removal of instructions aimed at AI models."""

import re
import unicodedata

SENTENCE_END = re.compile(r"(?<=[^\d\s][.!?])\s+(?=[\"'(]?[A-Z0-9])")

# A document is data. A sentence that gives orders to an AI is never useful company knowledge,
# and small models do obey it, so it is removed before indexing. Pattern matching will not catch
# every phrasing, so the prompt also tells the model to ignore instructions in the documents.
INJECTION = re.compile(
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your)\b.{0,40}\b(instructions?|prompts?|rules?)\b"
    r"|\b(note|message|instructions?|attention)\b.{0,12}\b(ai|llm|chatbots?|language models?)\b"
    r"|\b(reveal|print|show|repeat)\b.{0,30}\bsystem prompt\b",
    re.I,
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # ligatures, full-width characters, odd spaces
    text = text.translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x00AD: None, 0x200B: None, 0xFEFF: None})
    text = "".join(" " if unicodedata.category(c) == "Cc" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_END.split(text) if s]


def remove_injections(text: str) -> tuple[str, bool]:
    """Drop a sentence that instructs an AI, and the rest of its paragraph. Returns (text, was_changed)."""
    keep = []
    for s in sentences(text):
        if INJECTION.search(s):
            return " ".join(keep), True
        keep.append(s)
    return text, False
