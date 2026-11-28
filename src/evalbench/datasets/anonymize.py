"""Deterministic PII pseudonymization.

Production traces and support tickets are the best source of realistic evaluation cases, and
also the most dangerous one. Before any text enters a dataset (or a stored trace) we replace
personal data with *stable pseudonyms*::

    "Contact ana.souza@example.com"  ->  "Contact <EMAIL_3f9a1c2e>"

The token is ``HMAC-SHA256(salt, value)`` truncated, so

* the same value always maps to the same token (references across cases stay consistent);
* without the salt the token cannot be reversed or brute-forced from a dictionary cheaply;
* rotating the salt breaks linkability between datasets on purpose.

Regexes are a floor, not a guarantee: free-text names, addresses and rare identifiers can
slip through. ``docs/threat-model.md`` lists the residual risk and the human check that
approval requires.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Callable
from dataclasses import dataclass

from evalbench.datasets.schema import EvalCase


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _card_ok(match: str) -> bool:
    digits = re.sub(r"\D", "", match)
    return 13 <= len(digits) <= 19 and _luhn_ok(digits)


@dataclass(frozen=True)
class PiiPattern:
    kind: str
    regex: re.Pattern[str]
    validator: Callable[[str], bool] | None = None


# Order matters: more specific patterns first so a card number is not half-eaten as a phone.
PII_PATTERNS: tuple[PiiPattern, ...] = (
    PiiPattern("SECRET", re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}\b")),
    PiiPattern("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    PiiPattern("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), _card_ok),
    PiiPattern("CPF", re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")),
    PiiPattern("CNPJ", re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b")),
    PiiPattern("IP", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    PiiPattern(
        "PHONE",
        re.compile(r"(?<![\w-])(?:\+\d{1,3}[ .-]?)?\(?\d{2,3}\)?[ .-]?\d{4,5}[ .-]?\d{4}(?![\w-])"),
    ),
)


@dataclass(frozen=True)
class PiiFinding:
    kind: str
    start: int
    end: int


class Anonymizer:
    def __init__(self, salt: str, patterns: tuple[PiiPattern, ...] = PII_PATTERNS) -> None:
        if not salt:
            raise ValueError("an anonymization salt is required")
        self._key = salt.encode("utf-8")
        self._patterns = patterns

    def token(self, kind: str, value: str) -> str:
        digest = hmac.new(self._key, value.encode("utf-8"), hashlib.sha256).hexdigest()[:8]
        return f"<{kind}_{digest}>"

    def scan(self, text: str) -> list[PiiFinding]:
        findings: list[PiiFinding] = []
        taken: list[tuple[int, int]] = []
        for pattern in self._patterns:
            for match in pattern.regex.finditer(text):
                if pattern.validator and not pattern.validator(match.group(0)):
                    continue
                span = (match.start(), match.end())
                if any(s < span[1] and span[0] < e for s, e in taken):
                    continue
                taken.append(span)
                findings.append(PiiFinding(pattern.kind, *span))
        return sorted(findings, key=lambda f: f.start)

    def anonymize(self, text: str) -> str:
        findings = self.scan(text)
        out: list[str] = []
        cursor = 0
        for f in findings:
            out.append(text[cursor : f.start])
            out.append(self.token(f.kind, text[f.start : f.end]))
            cursor = f.end
        out.append(text[cursor:])
        return "".join(out)

    def anonymize_case(self, case: EvalCase) -> EvalCase:
        def a(value: str | None) -> str | None:
            return None if value is None else self.anonymize(value)

        return case.model_copy(
            update={
                "input": self.anonymize(case.input),
                "expected_answer": a(case.expected_answer),
                "expected_facts": tuple(self.anonymize(x) for x in case.expected_facts),
                "forbidden_claims": tuple(self.anonymize(x) for x in case.forbidden_claims),
                "notes": a(case.notes),
            }
        )

    def case_findings(self, case: EvalCase) -> list[tuple[str, PiiFinding]]:
        fields: dict[str, str] = {"input": case.input}
        if case.expected_answer:
            fields["expected_answer"] = case.expected_answer
        for i, fact in enumerate(case.expected_facts):
            fields[f"expected_facts[{i}]"] = fact
        for i, claim in enumerate(case.forbidden_claims):
            fields[f"forbidden_claims[{i}]"] = claim
        if case.notes:
            fields["notes"] = case.notes
        return [(name, f) for name, text in fields.items() for f in self.scan(text)]
