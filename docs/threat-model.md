# Threat model

Scope: EvalBench as shipped in this repository. That means the Python package, the API and
worker, the Docker Compose stack and the local Jenkins controller. It is designed to run on a
developer machine or inside a private CI network, **not** on the public internet.

## Assets

| Asset | Why it matters |
| --- | --- |
| Evaluation datasets | May be derived from production conversations and contain personal data. Their integrity decides every release. |
| Provider API keys | Direct financial exposure, and abuse under the key holder's identity |
| Results, traces, reports | Contain prompts, answers and retrieved passages, which can carry sensitive content |
| Gate configuration and rubrics | Weakening them silently lets regressions ship |
| Anonymisation salt | Knowing it makes pseudonyms linkable and, for low-entropy values, reversible |

## Trust boundaries

1. The developer or CI machine and **model providers** (HTTPS, external).
2. **API clients** and the EvalBench API (local HTTP).
3. The EvalBench processes and the **backing services** (Postgres, Redis, MinIO, MLflow,
   collector) on the Compose network.
4. **Dataset authors** and the registry (Git review plus approval).

## Threats and mitigations

| # | Threat (STRIDE) | Mitigation in this repository | Residual risk / what to add in production |
| --- | --- | --- | --- |
| T1 | **Information disclosure:** PII from production data enters datasets, traces or MLflow | HMAC pseudonymisation of emails, cards (Luhn), CPF/CNPJ, IPs, phones and secrets before ingestion. Approval refuses datasets with residual PII. The OTel Collector deletes `gen_ai.prompt` and `gen_ai.completion` attributes. Bundled data is synthetic. | Regexes miss names, free-text addresses and rare identifiers, so human review at approval is still required. Results in Postgres and MLflow artifacts still contain answers: apply retention and access control. |
| T2 | **Information disclosure:** API keys leak | Keys are read from the environment as `SecretStr` (masked in logs and repr). `.env` is git-ignored. Tests never need keys. Jenkins gets no keys by default. | Use a secret manager and per-environment keys with spend limits. |
| T3 | **Tampering:** an approved dataset or rubric is modified to make a candidate pass | Content hashes are frozen at approval and re-checked on every load. Approved hashes sit in a Git-reviewed `lock.json` and `rubrics.lock.json`, and CI runs `dataset verify` and `rubric verify` in parallel with lint. | A maintainer with merge rights can still approve a bad change. Require code-owner review for `data/`, `rubrics/` and `config/gates.yaml`. |
| T4 | **Tampering / elevation:** a gate is relaxed to force a release | Overrides and waivers are printed in the report and MLflow tags. Waivers only apply to `waivable` rules, need a written reason, and trigger manual approval in Jenkins. Zero-tolerance rules reject overrides. | Restrict who can run the pipeline with parameters, and alert on waived builds. |
| T5 | **Spoofing / elevation:** unauthenticated API use | The API binds to localhost through Compose port mapping, and the stack is documented as local only. | **The API has no authentication.** Put it behind an authenticating proxy or add OAuth2/OIDC before any shared deployment. |
| T6 | **Denial of service / cost:** runaway evaluations exhaust the provider budget | Per-run `max_budget_usd`, a concurrency limit, retries only on transient errors with capped backoff, idempotent `run_key` (no duplicate paid runs), and response caching. | No global or tenant budget across runs: add provider-side spend limits. |
| T7 | **Tampering:** prompt injection inside dataset inputs, answers or retrieved documents manipulates the judge | The judge's system prompt is fixed (rubric plus "grade only against the rubric"). Inputs go in labelled sections of the user message, and the reply must be structured JSON. Malformed output is an error, never a default score. Judge calibration is required before a judged metric can gate, and critical cases can use a multi-judge panel. | Inputs are labelled, not delimited as untrusted data, so LLM judges remain injectable. Next step: wrap inputs in explicit delimiters and tell the judge to ignore instructions inside them. Keep deterministic metrics as the primary gates, and review judge rationales on critical failures. |
| T8 | **Repudiation:** nobody can tell who approved a dataset or waived a gate | The approver identity is stored with the dataset version, waiver text is stored in the report, and Jenkins records the build user and parameters. MLflow keeps the run history. | Local Jenkins runs without a security realm (anonymous), so a real deployment needs SSO. |
| T9 | **Elevation:** the container escapes or misuses its privileges | The API image runs as non-root (uid 10001) with a healthcheck, and the image is built with `--no-editable` and a pinned lockfile. | Add image scanning and read-only root filesystems in production. |
| T10 | **Information disclosure:** default credentials in Compose (Postgres, MinIO, Grafana admin) | Documented as local development defaults, and host ports are bound only for local use. | Never reuse these values; inject real secrets in any shared environment. |
| T11 | **Tampering:** the Jenkins controller has no authentication and a relaxed CSP for reports | Local demo only (`profile: ci`). The CSP relaxation allows inline styles but no scripts, and keeps the sandbox. | Do not expose it. Use a hardened controller with RBAC in real CI. |

## Data handling rules

- Only synthetic or anonymised data goes into `data/`. This repository contains **no data from
  real companies, customers or employers**. The product *Nexus Sight* and all of its documents
  are fictional.
- Production-derived cases go through `evalbench dataset anonymize`, then human review, then
  `evalbench dataset approve`.
- Rotate `EVALBENCH_ANONYMIZATION_SALT` per environment. Changing it on purpose breaks
  linkability between datasets.
