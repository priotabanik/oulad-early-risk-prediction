# Research log

## 2026-07: Primary pipeline

- Loaded all seven OULAD tables.
- Identified a parsing issue caused by `?` missing-value markers and corrected numeric conversion.
- Built time-indexed VLE and assessment features.
- Corrected an indexing issue in the fail-only sensitivity analysis.
- Detected and corrected a more important design issue: students who had already withdrawn were originally retained at later checkpoints.
- Rebuilt the experiment as a landmark analysis that removes already-observed withdrawals.
- Generated model comparison, calibration, ablation, feature importance, subgroup error, and sensitivity results.

## Primary finding

Validation selected gradient boosting at day 84. It produced high recall but low specificity, demonstrating that a recall-oriented threshold can create an unsustainably large intervention workload.

## Current research question refinement

The project is no longer framed as a generic OULAD classifier comparison. The stronger methodological focus is:

> How do landmark eligibility, course-presentation shift, outcome definition, and intervention capacity change the apparent value and burden of an academic-risk early-warning model?

## Next analysis

Run repeated presentation splits, bootstrap confidence intervals, capacity-aware alerting, and separate withdrawal/failure outcomes.
