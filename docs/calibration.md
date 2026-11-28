# Judge calibration

An LLM judge is a measuring instrument. Before its scores are allowed to **block** a release,
you need to know how often it agrees with careful humans, and whether it has systematic
biases. This page describes the procedure and the policy EvalBench enforces.

## Policy

A judged metric (a rubric) may drive a **blocking** gate only when **all** of these hold on
the current rubric version and judge model:

| Criterion | Threshold | Why |
| --- | --- | --- |
| Adjudicated items | ≥ 30 | Below this, kappa's own uncertainty is roughly ±0.2 or more, so the number means little |
| Judge–human Cohen's kappa | ≥ 0.6 ("substantial") | Agreement beyond chance, not raw accuracy, which is inflated when most answers pass |
| Position bias (pairwise) | ≤ 10% of pairs flip when the order is swapped | A judge that prefers a slot measures order, not quality |
| Judge vs human ceiling | judge kappa ≤ human–human kappa + 0.15 | Agreeing with humans more than humans agree with each other suggests leakage (for example, the judge saw the reference that defines the label) |

Otherwise the metric is reported as **advisory**: it is shown in reports and MLflow, but no
gate blocks on it. The constants live in `src/evalbench/judges/calibration.py`.

Calibration must be **repeated** whenever any of these change:

- the rubric version
- the judge model or provider
- the judge temperature
- the judge prompt template

All of them are part of the run's config hash, so stale calibration can't be silently reused.

## Procedure

1. **Create a blind batch.** Critical-risk cases are sampled first.

   ```bash
   evalbench review create rag_faq --size 20                  # pointwise: one answer per item
   evalbench review create rag_faq --candidate B --size 20    # pairwise: two answers, random order
   ```

   or `POST /reviews/batches`.
2. **Two reviewers label independently.** Each opens
   `http://localhost:8010/review?batch=<id>&reviewer=<name>`, or works offline:

   ```bash
   evalbench review export <batch> > items.jsonl
   # reviewer adds: {"review_id": ..., "reviewer": ..., "value": "4", "comment": ...}
   evalbench review import labels.jsonl
   ```

   Reviewers see the question, the reference facts and the answer(s). They never see the
   application, the version or the judge's score.
3. **Adjudicate disagreements.** Items where the two labels differ move to
   `needs_adjudication`, and a third person decides (`POST /reviews/{id}/adjudicate`).
4. **Reveal and calibrate.** Only a complete batch can be unblinded.

   ```bash
   evalbench review calibrate <batch> --rubric groundedness@1.0.0
   # or GET /reviews/batches/<batch>/calibration?rubric=groundedness@1.0.0
   ```

   The output contains `inter_annotator_kappa`, `judge_human_kappa`, `judge_human_accuracy`,
   `score_spearman`, `verbosity_bias`, `gating_allowed` and `reasons`. For pairwise batches,
   `calibrate_pairwise()` combines the revealed labels with the comparison's pairwise verdicts
   and adds `position_bias_rate`.
5. **Record the result.** Commit the JSON report next to the rubric (for example
   `rubrics/groundedness/calibration-1.0.0.json`) and reference it in the pull request that
   promotes the rubric to a blocking gate.

## Reading the numbers

| Kappa | Label |
| --- | --- |
| ≥ 0.8 | almost perfect |
| 0.6 – 0.8 | substantial |
| 0.4 – 0.6 | moderate |
| 0.2 – 0.4 | fair |
| < 0.2 | slight |

- **Low human–human kappa** means the rubric is ambiguous. Fix the rubric's anchors and
  examples before blaming the judge.
- **High accuracy with low kappa** means the labels are imbalanced. For example, 90% of answers
  pass, so "always pass" scores 90% accuracy and 0 kappa.
- **Positive `verbosity_bias`** means the judge's score correlates with answer length more than
  human scores do. Typical fixes are rubric anchors that penalise padding, or length-normalised
  comparisons.
- **High position bias** means you should keep `swap_check` on. Inconsistent pairs are already
  scored as ties and counted, but a high rate means the pairwise win rate is weak evidence.

## Status in this repository

The bundled judge is the offline **mock** judge: a transparent heuristic, so the pipeline runs
without keys. It has **not** been calibrated against humans, and no rubric-based metric in
`config/gates.yaml` is used as a sole blocking signal for a real model. The groundedness floor
blocks in the demo to show the mechanism. Before using a real judge, run the procedure above
and keep groundedness advisory until it passes the policy.
