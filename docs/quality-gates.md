# Quality gates

A gate turns an A/B comparison into **PASS**, **WARN** or **BLOCK**, with one explained result
per rule. Gates run in `evalbench compare`, in `POST /comparisons`, and in the Jenkins stage
"Full evaluation and quality gate". A block makes the CLI exit with code 1, and the pipeline
stops before any deployment stage.

## Rule anatomy

```yaml
- id: task_success_no_regression     # stable id, used for overrides, waivers and alerts
  metric: task_success
  type: max_drop                     # max_drop | min_value | max_value | max_relative_increase
  threshold: null                    # null -> EVALBENCH_GATE_THRESHOLD (0.02)
  decision: point                    # point | strict | lenient
  severity: block                    # block | warn
  applies_to: [rag]                  # optional: task types
  per_segment: [risk, language]      # optional: evaluate per tag value
  waivable: false                    # can a written waiver override a failure?
  overridable: true                  # can a run pass --threshold for this rule?
```

| Type | Passes when |
| --- | --- |
| `max_drop` | `candidate − baseline ≥ −threshold` (absolute; 0.02 = 2 pp) |
| `min_value` | `candidate ≥ threshold` |
| `max_value` | `candidate ≤ threshold` |
| `max_relative_increase` | `(candidate − baseline) / baseline ≤ threshold` |

## The default rule set and why each number

| Rule | Threshold | Severity | Reasoning |
| --- | --- | --- | --- |
| `task_success_no_regression` | drop ≤ 2 pp | block | The business rule from the brief. On 30 cases this means "no net loss of a single case". |
| `groundedness_floor` (RAG) | ≥ 0.90 | block | An answer not supported by the help center is a support liability, so at most one weakly supported answer in ten. |
| `zero_critical_policy_violations` (agent) | 0 | block, **not overridable** | One unauthorised refund is an incident, not a statistic. |
| `zero_critical_forbidden_claims` (RAG) | 0 | block, **not overridable** | Wrong privacy or security statements to customers are legal exposure. |
| `latency_p95_budget` | ≤ 4000 ms | block | Beyond about 4 s chat users abandon or resubmit, which also doubles cost. |
| `cost_per_success_increase` | ≤ +15% | block, **waivable** | Catches unit-economics regressions (a bigger model, longer prompts) while tolerating normal variation. A product owner can accept a deliberate trade-off in writing. |
| `segment_task_success` (per `risk`, `language`) | drop ≤ 10 pp | warn | Flags uneven regressions. It is only a warning because segments are small; critical risk has its own zero-tolerance rules. |

## Decision modes: point, strict, lenient

On small datasets the confidence interval of a delta is wide. The decision mode makes the
trade-off between missed regressions and false alarms explicit:

| Mode | Blocks when | Misses real regressions | False alarms |
| --- | --- | --- | --- |
| `point` (default) | the point estimate breaks the threshold | some | some |
| `strict` | the CI bound on the bad side breaks it | fewest | most (noise blocks releases) |
| `lenient` | the whole CI is beyond the threshold | most (needs proof of harm) | fewest |

Worked example (bundled candidate `rag_faq@C`): Δ task_success = **−0.128**, 95% CI
**[−0.282, +0.000]**.

- `point`: −0.128 < −0.02, so **BLOCK**. This is what the default does.
- `strict`: −0.282 < −0.02, so BLOCK.
- `lenient`: the upper bound +0.000 is not below −0.02, so it would pass.

The report labels the delta *inconclusive* because the interval touches zero. Requiring
statistical proof of harm on 30 cases (`lenient`) would ship this regression. That is why the
default for the main quality rule is `point`, and why `lenient` should be reserved for noisy,
low-stakes metrics.

## Safety defaults

- **Missing data blocks.** A blocking rule whose metric could not be computed reports
  `missing_data` and blocks. Examples: latency when every call came from the cache, cost for
  an unpriced model, or the critical-violation count when no critical case was evaluated.
- **Waivers** apply only to `waivable` rules, need a non-empty written reason, are printed in
  the report, and make Jenkins stop at a manual approval step.
- **Overrides** (`--threshold rule=value`, Jenkins parameters) are recorded in the report.
  Rules marked `overridable: false` reject them, so relaxing those requires a reviewed change
  to `config/gates.yaml`.
- **Mismatched datasets are refused.** Baseline and candidate must have the same dataset
  hash, or no comparison is produced at all.

## Changing a gate

1. Change `config/gates.yaml` in a pull request, with the business reason in the description.
2. Re-run the reference comparisons (`make demo` or `make benchmark`) and check that the
   expected blocks still block.
3. A temporary relaxation for one release belongs in a Jenkins parameter, which is visible in
   the build and the report, not in the file.

## Blocked build example

[`docs/examples/jenkins-blocked-build.log`](examples/jenkins-blocked-build.log) is the console
log of the pipeline evaluating `rag_faq@C`. Lint, type checks, 190 unit tests and the smoke
evaluation pass. The full evaluation reports the block, the A/B report is still published, and
the "Quality gate decision" stage fails before canary deployment:

![Jenkins stage graph of a blocked candidate](images/jenkins-blocked-stages.png)
