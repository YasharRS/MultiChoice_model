# Uncertainty, object composition and calibration

- ID | A28
- Status | Reported
- Context | Statistical audit

## Analysis

The review covers behavioral changes, sensitivity to object composition, human margins, rule selection, the time mapping and sigmoid confidence calibration. Differences in changes use human minus model.

## Finding

Intervals conditional on fixed images address a different source of uncertainty from sensitivity to which objects were sampled. Identify the resampling unit with each interval.

## Evidence

- [Statistical audit](<statistics.md>)
- [Statistical audit estimates](<../../02_timing/A08_departure/files/metrics.json>)
- [Calibration](<files/calibration.json>)
- [Selection](<files/selection.json>)
