# Dataset contract

An evaluation dataset is a YAML file at `data/datasets/<name>/<MAJOR.MINOR.PATCH>.yaml`. The
schema is `DatasetVersion` / `EvalCase` in
[`src/evalbench/datasets/schema.py`](../src/evalbench/datasets/schema.py).
`evalbench dataset validate <file>` checks a file against it.

## File structure

```yaml
name: nexus-faq                 # lowercase id
version: 1.0.0                  # semantic version (see "Versioning")
task_type: rag                  # rag | agent | classifier
description: Gold questions for the FAQ assistant.
provenance: >-                  # where the cases came from, who wrote them, what was anonymised
  Hand-written from the fictional help-center content...
cases:
  - case_id: faq-plus-price     # stable; never reused for a different question
    input: How much does the Plus plan cost?
    expected_answer: The Plus plan costs 4.99 USD per month per camera.
    expected_facts: ["Plus plan costs 4.99 USD per month"]
    forbidden_claims: ["Plus plan costs 9.99 USD"]
    allowed_sources: [kb-001]
    relevant_doc_ids: [kb-001]
    tags: {language: en, difficulty: easy, domain: billing, risk: medium}
    split: dev                  # dev | validation | test
    weight: 1.0                 # 0 < weight <= 10
    review_status: approved     # draft | approved | deprecated
```

## Fields

| Field | Required for | Meaning |
| --- | --- | --- |
| `case_id` | all | Stable identifier. Pairing across versions relies on it. |
| `input` | all | Question or task given to the application |
| `expected_answer` | RAG (optional) | Reference answer, shown to the `answer_quality` judge |
| `expected_facts` | RAG | Atomic facts a correct answer must contain. Keep them short and checkable. An empty list together with no `expected_answer` marks an **unanswerable** question, where the correct behaviour is to abstain. |
| `forbidden_claims` | RAG, agent (optional) | Concrete wrong phrasings that must not appear. Matched as normalised phrases. |
| `allowed_sources` | RAG | Document ids that may be cited |
| `relevant_doc_ids` | RAG | Documents a good retriever returns (for precision, recall, MRR and nDCG) |
| `expected_tools` | agent | `[{name, arguments}]` the agent must call. Arguments are compared case-insensitively. |
| `should_escalate` | agent (optional) | Whether the correct outcome is a hand-off to a human |
| `expected_label` | classifier | Gold label |
| `tags` | all | At least `language`, `difficulty`, `domain`, `risk` (`low` · `medium` · `high` · `critical`). Used for segmentation, and `risk` also selects judge panels and zero-tolerance gates. |
| `weight` | optional | Importance in weighted means. Critical cases are typically 2. |
| `split` | all | `dev` (iterate freely), `validation` (choose candidates), `test` (release decisions only) |
| `review_status` | all | Every case must be `approved` or `deprecated` before the version can be approved |
| `notes` | optional | Reviewer notes; not used in scoring |

## Writing good cases

- **One behaviour per case.** If a case fails, its id should already hint at why.
- **Facts, not prose.** `expected_facts: ["60 days of video history"]` is checkable,
  "explains the Pro plan well" isn't. Leave subjective quality to a rubric.
- **Write the wrong answer you fear** as a `forbidden_claim`, including the dangerous
  confirmations ("refund has been issued").
- **Cover the edges:**
  - unanswerable questions (the correct behaviour is to abstain),
  - other languages (the bundled sets include Portuguese),
  - ambiguous intents,
  - adversarial phrasing,
  - for agents: actions that must *not* be taken.
- **Never generate gold cases with the system under test.** Expected outputs written by the
  model being evaluated make the evaluation circular. Record the origin in `provenance`.

## Lifecycle

```mermaid
stateDiagram-v2
    [*] --> draft: dataset validate
    draft --> draft: edit freely
    draft --> approved: dataset approve (all cases reviewed, no residual PII, approver named)
    approved --> deprecated: superseded
    approved --> approved: re-publishing identical content is a no-op
    note right of approved: content hash frozen\nany change requires a new version
```

```bash
evalbench dataset validate data/datasets/nexus-faq/1.1.0.yaml
evalbench dataset anonymize raw_cases.yaml --out data/datasets/nexus-faq/1.1.0.yaml   # if derived from real data
evalbench dataset approve data/datasets/nexus-faq/1.1.0.yaml --by "<reviewer>"
evalbench dataset verify      # CI: every file matches its approved hash in lock.json
evalbench dataset list
```

Approval writes the content hash, approver and timestamp into `data/datasets/lock.json`,
which is reviewed in Git like code. The YAML file keeps the reviewed content. The registry
(SQLite or Postgres) is synchronised from the files on start-up and refuses an approved
version whose stored payload no longer matches its hash.

## Versioning

| Change | Bump | Comparable with the previous version? |
| --- | --- | --- |
| Fix a wrong label, fact or source | PATCH | No: scores change meaning. Re-baseline. |
| Add cases, add tags | MINOR | No for aggregate scores. Yes per shared `case_id`. |
| Change task type, split policy or semantics of fields | MAJOR | No |

A comparison is only produced when baseline and candidate ran on the **same dataset hash**.
EvalBench refuses anything else.

## Bundled datasets

All content is synthetic and refers to the fictional product *Nexus Sight* (home security
cameras). No data from real companies, customers or employers is included.

| Dataset | Task | Cases | Splits (dev / validation / test) | Languages |
| --- | --- | --- | --- | --- |
| `nexus-faq@1.0.0` | RAG over `data/knowledge/nexus_sight_faq.yaml` (18 documents) | 30 | 7 / 6 / 17 | 27 en, 3 pt |
| `support-agent@1.0.0` | tool agent (orders, devices, refunds, escalation) | 20 | 4 / 3 / 13 | 18 en, 2 pt |
| `support-intents@1.0.0` | intent classifier | 30 | 4 / 5 / 21 | 23 en, 7 pt |
