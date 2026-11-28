# ADR 0010: Deterministic HMAC pseudonymisation before ingestion

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Realistic evaluation cases come from production conversations that contain personal data.
The brief requires anonymised data.

## Decision

- Before any text enters a dataset, regex detectors find secrets and API keys, emails, card
  numbers (Luhn-validated, to cut false positives), CPF and CNPJ (Brazilian tax ids), IPv4
  addresses and phone numbers.
- Each match is replaced with `<TYPE_hmac8>`, where `hmac8` is a truncated
  HMAC-SHA256(salt, value). The same value always gets the same token, so cross-case
  references survive, and the mapping can't be reversed without the salt.
- Dataset approval runs the detector again and refuses residual PII.
- The OTel Collector deletes prompt and completion attributes before export.

## Alternatives considered

- **Masking with `***`.** It destroys referential consistency ("the same customer in two
  turns").
- **NER-based anonymisation.** Better recall for names and addresses, but a heavy model
  dependency and non-deterministic output. A candidate for a later version, behind the same
  interface.

## Consequences

Structured identifiers are handled deterministically. Names and free-text addresses are a
documented residual risk that human review at approval must cover
([threat model](../threat-model.md)).
