"""Small, dependency-free text utilities shared by metrics, retrievers and the mock provider."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "do",
        "does",
        "did",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "about",
        "into",
        "after",
        "before",
        "over",
        "under",
        "o",
        "os",
        "as",
        "um",
        "uma",
        "de",
        "da",
        "do",
        "das",
        "dos",
        "e",
        "em",
        "no",
        "na",
        "nos",
        "nas",
        "para",
        "por",
        "com",
        "que",
        "se",
        "ao",
        "à",
        "é",
        "eu",
        "meu",
        "minha",
        "seu",
        "sua",
        "como",
        "qual",
        "quais",
        "quando",
        "onde",
        "porque",
        "pelo",
        "pela",
        "ser",
        "foi",
        "são",
        "está",
        "estão",
        "tem",
        "ter",
        "isso",
    ]
)

_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def normalize(text: str) -> str:
    return " ".join(_WORD.findall(strip_accents(text.lower())))


def stem(word: str) -> str:
    """Tiny suffix stripper: refunded/refundable/refunds -> refund, updates/updated -> updat.

    Deliberately crude (no dictionary); good enough to stop trivial inflection from breaking
    lexical matching, and fully deterministic.
    """
    if word.isdigit() or len(word) <= 3:
        return word
    for suffix in ("able", "ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def tokens(text: str, *, drop_stopwords: bool = True, stemmed: bool = True) -> list[str]:
    words = _WORD.findall(strip_accents(text.lower()))
    kept = [w for w in words if not (drop_stopwords and w in STOPWORDS)]
    return [stem(w) for w in kept] if stemmed else kept


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def overlap(a: str, b: str) -> float:
    """Share of content words of ``a`` that also appear in ``b`` (0..1)."""
    ta = set(tokens(a))
    if not ta:
        return 0.0
    return len(ta & set(tokens(b))) / len(ta)


def contains_fact(answer: str, fact: str, *, min_overlap: float = 0.8) -> bool:
    """A fact is present if it appears verbatim (normalized) or most of its content words do.

    Deterministic and explainable, but not semantic: paraphrases with different words are
    missed. That gap is exactly what the LLM judge is for (``docs/metrics.md``).
    """
    na, nf = normalize(answer), normalize(fact)
    if nf and nf in na:
        return True
    return overlap(fact, answer) >= min_overlap
