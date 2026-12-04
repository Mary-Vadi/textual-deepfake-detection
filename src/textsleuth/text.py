"""Small text utilities shared by the agents.

Kept dependency-free on purpose: the stylometric agent and the meta-agent's
planning step should run anywhere, without spaCy or NLTK downloads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "fig",
    "eq",
    "a.m",
    "p.m",
    "no",
    "al",
    "inc",
    "ltd",
    "co",
    "approx",
    "dept",
    "u.s",
    "u.k",
}

_SENT_END = re.compile(r"[.!?]+[\"')\]]*\s+")
_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+(?:[.,]\d+)*")
_VOWEL_GROUPS = re.compile(r"[aeiouy]+")


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int
    end: int


def split_sentences(text: str) -> list[Sentence]:
    """Split text into sentences and keep character offsets.

    A regex splitter is not perfect, but it is predictable, and the offsets let the
    meta-agent point at the exact span it is talking about.
    """
    sentences: list[Sentence] = []
    start = 0
    for match in _SENT_END.finditer(text):
        end = match.end()
        candidate = text[start:end]
        last_word = re.findall(r"([A-Za-z.]+)[.!?]+[\"')\]]*\s*$", candidate)
        if last_word and last_word[0].lower().rstrip(".") in _ABBREVIATIONS:
            continue
        _append(sentences, text, start, end)
        start = end
    _append(sentences, text, start, len(text))

    # Paragraph breaks also end a sentence, which matters for headings and lists.
    out: list[Sentence] = []
    for s in sentences:
        offset = s.start
        for part in re.split(r"(\n\s*\n)", s.text):
            if part.strip() and not re.fullmatch(r"\n\s*\n", part):
                _append(out, text, offset, offset + len(part))
            offset += len(part)
    return out


def _append(out: list[Sentence], text: str, start: int, end: int) -> None:
    chunk = text[start:end]
    stripped = chunk.strip()
    if not stripped:
        return
    lead = len(chunk) - len(chunk.lstrip())
    s = start + lead
    out.append(Sentence(stripped, s, s + len(stripped)))


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def count_syllables(word: str) -> int:
    w = word.lower()
    if len(w) <= 3:
        return 1
    if w.endswith("e") and not w.endswith(("le", "ee")):
        w = w[:-1]
    return max(1, len(_VOWEL_GROUPS.findall(w)))


def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def ascii_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 1.0
    return sum(c.isascii() for c in letters) / len(letters)


def profile(text: str) -> dict[str, float]:
    """Cheap facts about a text that the meta-agent uses when planning."""
    ws = words(text)
    return {
        "characters": float(len(text)),
        "words": float(len(ws)),
        "sentences": float(len(split_sentences(text))),
        "paragraphs": float(len(paragraphs(text))),
        "ascii_ratio": round(ascii_ratio(text), 3),
    }
