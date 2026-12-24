# Circuit controls, timing bounds and confidence

- ID | A27
- Status | Reported
- Context | Circuit audit

## Analysis

The checks reconstruct decisions from spikes, verify circuit calculations, compare background and preferred inputs, and change one readout rule at a time.

## Finding

In the three-choice task the earliest permitted departure was 662.84 ms. Of the unique decisions, 70.51% occurred at the first permitted instant.

## Evidence

- [A04 — Integrated audit report](<../../08_sources/A04_audit/review.md>)
- [Circuit](<files/circuit.json>)
- [Parity](<files/parity.csv>)
- [Limits](<files/limits.json>)
- [Repeats](<files/repeats.csv>)
- [Sensitivity](<../../05_neural/A15_rivals/files/sensitivity.csv>)
