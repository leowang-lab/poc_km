"""Small text helpers shared by retrieval, generation and validation."""

from __future__ import annotations

import re

STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been",
    "by", "can", "could", "did", "do", "does", "each", "for", "from", "give", "has", "have",
    "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our",
    "please", "say", "says", "show", "so", "summarize", "tell", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "us", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
}

_WORD = re.compile(r"[A-Za-z]+")
# Integers, decimals and comma-grouped numbers that stand alone ("Q3" and "p.1" are excluded).
_NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

_SUFFIXES = (
    ("ations", ""), ("ation", ""), ("ments", ""), ("ment", ""), ("ings", ""), ("ing", ""),
    ("ions", ""), ("ion", ""), ("ies", "y"), ("ied", "y"), ("ers", ""), ("er", ""),
    ("es", ""), ("ed", ""), ("s", ""),
)


def stem(word: str) -> str:
    """Very light suffix stripping so 'reviews', 'reviewed' and 'review' compare equal."""
    w = word.lower()
    for suffix, replacement in _SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            if suffix == "s" and w.endswith("ss"):
                continue
            w = w[: -len(suffix)] + replacement
            break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def terms(text: str) -> list[str]:
    """Unique, meaningful lowercase words in their original order."""
    seen: set[str] = set()
    out: list[str] = []
    for token in _WORD.findall(text.lower()):
        if len(token) < 2 or token in STOPWORDS or token in seen:
            continue
        seen.add(token)
        out.append(token)
    return out


def stem_set(text: str) -> set[str]:
    return {stem(t) for t in terms(text)}


def numbers(text: str) -> set[float]:
    return {float(m.group(0).replace(",", "")) for m in _NUMBER.finditer(text)}


def sentences(text: str, max_chars: int = 650) -> list[str]:
    """Split extracted text into answer-sized, verbatim fragments."""
    parts = _SENTENCE_SPLIT.split(text)
    return [re.sub(r"\s+", " ", p).strip()[:max_chars] for p in parts if p and p.strip()]


def format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)
