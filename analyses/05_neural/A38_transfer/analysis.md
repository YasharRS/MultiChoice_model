# How Conv3 evidence reached the Wang circuit

- ID | A38
- Status | Reported
- Context | R10 sensory transfer, steps 4.1–4.5

## Analysis

The analysis verifies the input rates and timing on 1,260 images and 12,600 circuit paths. It compares each target with each rival, the strongest rival and the average rival. We checked a common window before every recorded decision, exposure through individual decisions and full stimulus schedules.

## Finding

The cumulative Conv3 count and instantaneous rate had the same leading option or tied leaders in every active bin. Integrating the input over time yielded a different leader from the final count on 117/510 and 57/704 images with two unique leaders.

At the decision, the leading input matched 97.37% and 98.69% of choices in the three- and four-choice tasks. At the common 101.7 ms cutoff, agreement was 75.23% and 58.32%. Within conditions, early rival evidence tracked choosing that rival more closely in the fitted circuit than in human observers.

## Limits

The circuit determines its decision time. Full-presentation input includes evidence that can arrive after a choice. Human choices also contributed to selecting the visual populations. The comparisons describe the fitted network and do not establish a causal mechanism in humans.

## Evidence

- [Five-page report](<files/transfer.pdf>)
- [All 35 conditions, timing and accuracy contrasts](<files/transfer_cells.csv>)
- [Main findings and figures](<README.md>)
- [Methods and reproduction](<methods.md>)
- [Input available at recorded decisions](<exposure.md>)
- [Directional errors and A15 replication](<rivals.md>)
- [Target and rival rates — PDF](<files/rates.pdf>)
- [Target and rival rates — SVG](<files/rates.svg>)
- [Advantage across conditions — PDF](<files/margins.pdf>)
- [Advantage across conditions — SVG](<files/margins.svg>)
- [Concentration and changes of leader — PDF](<files/shape.pdf>)
- [Concentration and changes of leader — SVG](<files/shape.svg>)
- [Timing and leader agreement — PDF](<files/exposure.pdf>)
- [Timing and leader agreement — SVG](<files/exposure.svg>)
- [Rival evidence vs. choices — PDF](<files/rivals.pdf>)
- [Rival evidence vs. choices — SVG](<files/rivals.svg>)
- [Rate and delivery schedule verification](<files/rate_checks.csv>)
- [Conv3 events, softmax shares and rates per option](<files/option_bins.csv>)
- [Target, strongest rival and mean rival over time](<files/timecourse.csv>)
- [Rate, integral, onset, peak and duration by window](<files/windows.csv>)
- [Integrated input by response option](<files/option_windows.csv>)
- [Entropy, concentration, silence and ties](<files/shape.csv>)
- [Cumulative count and integrated input leaders](<files/leader_changes.csv>)
- [Leader changes under object resampling](<files/leader_sensitivity.csv>)
- [Paired endpoint changes by object](<files/paired_changes.csv>)
- [Exposure before choice](<files/exposure_summary.csv>)
- [Correct and incorrect decisions](<files/exposure_outcomes.csv>)
- [Crossing intervals and remaining paths](<files/exposure_timing.csv>)
- [All ten repeats](<files/exposure_repeats.csv>)
- [Whole-repeat intervals](<files/exposure_intervals.csv>)
- [Early to final input leader](<files/exposure_transitions.csv>)
- [Cutoff sensitivity](<files/cutoffs.csv>)
- [Directional correlations and sensitivity](<files/rival_association.csv>)
- [Binned rival evidence and response rates](<files/rival_bins.csv>)
- [A15 full-window Spearman check](<files/rival_reference.csv>)
- [Input reconstruction and fixed windows code](<transfer.py>)
- [Decision exposure code](<exposure.py>)
- [Rival analysis code](<rivals.py>)
- [Merged conditions and timing checks code](<conditions.py>)
- [Aggregate verification code](<verify.py>)
- [Figure generation code](<plots.py>)
- [Report assembly code](<report.py>)
- [Python dependencies](<requirements.txt>)
