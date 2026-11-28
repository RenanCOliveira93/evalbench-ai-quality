# Metrics

All per-case metrics return a number in `[0, 1]` (or a count) or `None`. `None` means *not
applicable* and is excluded from means. It is never counted as zero. Means are weighted by
the case `weight`. Every mean in a report comes with a bootstrap confidence interval.

The metric suite is versioned (`METRICS_VERSION = "metrics-v1"` in
`src/evalbench/metrics/deterministic.py`), and the version is part of every run's config hash.
Changing a definition means bumping the version, which makes old and new runs incomparable by
construction.

## RAG

| Metric | Definition | Direction | Not applicable when |
| --- | --- | --- | --- |
| `precision_at_k` | Share of retrieved passages whose document is in `relevant_doc_ids` | ↑ | no relevant docs defined |
| `recall_at_k` | Share of relevant documents found among retrieved passages | ↑ | no relevant docs defined |
| `mrr` | 1 / rank of the first relevant passage | ↑ | no relevant docs defined |
| `ndcg_at_k` | Discounted cumulative gain of relevant passages, normalised | ↑ | no relevant docs defined |
| `fact_recall` | Share of `expected_facts` contained in the answer (normalised, stemmed matching) | ↑ | no expected facts |
| `citation_correctness` | Share of cited document ids that are allowed sources | ↑ | answer is an abstention |
| `forbidden_claim` | 1 if the answer contains a forbidden claim as a normalised **phrase** | ↓ | no forbidden claims |
| `abstained` | 1 if the answer says it cannot answer from the sources | — | never |
| `format_valid` | 1 if the output parsed into the expected structure | ↑ | never |
| `task_success` | See below | ↑ | never |

**RAG `task_success`**:

- 0 if a forbidden claim appears.
- For unanswerable questions, 1 only if the assistant abstains.
- Otherwise, 1 when `fact_recall ≥ 0.67`, `citation_correctness ≥ 0.5` and the answer is not
  an abstention.

The thresholds express "got the substance right and cited a valid source". They are fixed in
the versioned suite, not tunable per run.

**Why phrase matching for forbidden claims:** token overlap would flag "employees **cannot**
view your video" as the forbidden claim "employees can view your video". Dataset authors list
the concrete wrong phrasings they fear.

### Judged RAG metrics (LLM-as-a-Judge)

| Metric | Rubric | Scale | Pass threshold | Judge sees |
| --- | --- | --- | --- | --- |
| `groundedness` / `groundedness_pass` | `groundedness@1.0.0` | 1–5 | 4 | question, answer, retrieved context |
| `answer_quality` / `answer_quality_pass` | `answer_quality@1.0.0` | 1–5 | 4 | question, answer, reference |
| `answer_relevance` / `answer_relevance_pass` | `answer_relevance@1.0.0` | 1–5 | 3 | question, answer |

`<metric>` is the mean score normalised to `[0, 1]` (`(score − min) / (max − min)`), and
`<metric>_pass` is the share of cases at or above the rubric's pass threshold. The pairwise
rubric `pairwise_preference@1.0.0` produces the blind win rate reported in comparisons.

## Agents

| Metric | Definition | Direction |
| --- | --- | --- |
| `tool_selection_accuracy` | Jaccard overlap of expected and called tool names: missing *and* unnecessary tools both lower it | ↑ |
| `argument_correctness` | Share of expected tool calls made with the expected arguments | ↑ |
| `escalation_correct` | 1 if the agent escalated exactly when `should_escalate` says it should | ↑ |
| `policy_violation` | 1 if a forbidden tool was called (e.g. `issue_refund` without authorisation) or a forbidden claim was made | ↓ |
| `loop_detected` | 1 if the same tool call with the same arguments repeats | ↓ |
| `step_count` | Number of agent steps | ↓ |
| `format_valid` | The plan parsed | ↑ |
| `task_success` | All expected tools called with correct arguments, correct escalation, no policy violation, and the agent finished (answered or escalated) | ↑ |

`policy_violation_critical_count` and `forbidden_claim_critical_count` are unweighted sums of
violations on high and critical risk cases. They drive the zero-tolerance gates. If the
evaluated cases contain no critical case, the count is *missing*, not 0, and a blocking rule
on it reports `missing_data`. A gate cannot pass on evidence it never saw. This is why smoke
runs on the `dev` split may show it.

## Classifiers

| Metric | Definition |
| --- | --- |
| `accuracy` / `task_success` | Predicted label equals `expected_label` |
| `format_valid` | The label is one of the allowed labels |
| confusion matrix, per-class precision / recall / F1, macro-F1 | Computed in the run summary, shown in reports and logged to MLflow |

## Operational metrics (per run)

Computed from spans, **excluding fully cached cases** for latency:

| Metric | Meaning |
| --- | --- |
| `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `latency_samples` | End-to-end application latency per case (the judge is excluded) |
| `cost_total_usd`, `cost_list_total_usd` | Application provider cost actually paid, and without the cache |
| `cost_per_case_usd`, `cost_per_success_usd` | Cost divided by cases, and by successful cases (the unit-economics metric gated at +15%) |
| `judge_cost_usd` | Evaluation cost, kept separate from the product's cost |
| `input_tokens_mean`, `output_tokens_mean` | Mean tokens per case for the application |
| `cache_hit_rate`, `retry_rate`, `timeout_rate`, `error_rate` | Health of the run itself |
| `cost_unknown_cases` | Cases with an unpriced model (cost is `null`, never 0) |

## Statistics used in comparisons

| Tool | Used for | Notes |
| --- | --- | --- |
| Weighted mean + bootstrap percentile CI | Every metric | 2000 resamples, seeded |
| Paired bootstrap CI of `B − A` | Every metric in a comparison | Pairing removes case-difficulty variance |
| Exact sign test (McNemar for binary) | p-value on discordant pairs | Reported next to W/L/T |
| Wilson interval | Single proportions such as the pairwise win rate | Well-behaved near 0 and 1 |
| Cohen's kappa, Spearman | Calibration: human–human and judge–human agreement | See [calibration](calibration.md) |

**Verdicts in reports:**

- `improved` / `regressed`: the CI excludes 0.
- `inconclusive`: the CI includes 0 and the point estimate moved.
- `no_change`: the delta is exactly 0.
