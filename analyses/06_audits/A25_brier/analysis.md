# Image-level choice distributions and Brier scores

- ID | A25
- Status | Reported
- Context | Behavioral audit

## Analysis

The comparison uses actual responses, within-condition random realignment, input at decision time and human benchmarks. Equal image weighting and equal response weighting answer different questions.

## Finding

With DT3 screening and equal response weights, the three-choice Brier score was 1.062 for the model and 0.667 for the uniform reference. Lower scores indicate better probabilistic predictions.

## Evidence

- [A04 — Integrated audit report](<../../08_sources/A04_audit/review.md>)
- [Comparators](<files/comparators.json>)
- [Brier](<files/brier.csv>)
