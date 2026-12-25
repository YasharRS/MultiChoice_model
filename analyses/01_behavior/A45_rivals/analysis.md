# When both people and Wang err, do they choose the same rival?

- ID | A45
- Status | Reported
- Context | Named errors across 35 target and degradation conditions

## Analysis

A binary error has only one possible rival. With three or four alternatives we can compare the distributions of named errors, then ask whether matching the same images adds agreement beyond matching the target and replacement level. We also traced the most frequent human rivals through Conv3, integrated input and selective activity. All ten R10 repeats were retained. Timeouts count against accuracy but identify no rival.

## Finding

The mean conditional total variation was 14.47 and 48.24 percentage points for three and four choices. On 219 and 113 shared-error images, agreement exceeded the within-condition permutation expectation by -0.25 and +4.75 percentage points, respectively. Both crossed 95% bootstrap intervals included zero. On pear images at 68% through 86% replacement, observers chose cup on 283 of 378 errors, compared with 0 of 214 model errors. This example was selected after inspection.

## Limits

Sparse errors can inflate distances. Requiring at least five images with errors in each source retained 10 of 20 four-choice conditions and reduced their mean distance to 36.27 points. Task comparisons also reflect different targets and fitted settings. Within-category image alignment remains uncertain for three choices. Results describe fitted data.

## Evidence

- [Definitions, uncertainty and reproduction](<README.md>)
- [Rival agreement plot, 173.8 by 100 mm](<files/rival_agreement.pdf>)
- [Editable plot](<files/rival_agreement.svg>)
- [Task estimates and schedule sensitivity](<files/rival_summary.csv>)
- [Condition-level distances and coverage](<files/rival_cells.csv>)
- [Rival counts and shares](<files/rival_rivals.csv>)
- [Bootstrap intervals by sampling scheme](<files/rival_bootstrap.csv>)
- [Shared-image sensitivity](<files/rival_support_checks.csv>)
- [Distance sensitivity to sparse errors](<files/rival_tv_checks.csv>)
- [Rival leadership by processing stage](<files/rival_stages.csv>)
- [Pear and cup case study](<files/pear_check.csv>)
- [Public input digests and checks](<files/rival_verification.json>)
- [Agreement and bootstrap code](<rival_analysis.py>)
- [Stage tracing code](<trace_rivals.py>)
- [Plotting from public aggregates](<rival_figure.py>)
