# Tracing wrong choices and behavioral gaps from Conv3 through Wang

- ID | A41
- Status | Reported
- Context | Integrated R10 error analysis across 35 conditions

## Analysis

We joined the selected Conv3 counts, accumulated input, selective population activity and recorded outcomes for 12,600 paths. We compared wrong choices and unresolved paths with 25,109 eligible human trials. The analysis separates accuracy, choice distribution, departure time and confidence differences.

## Finding

At decision, the chosen rival led in counts, integrated input and 50 ms activity on 1,641/1,914 three-choice errors and 433/941 four-choice errors. In 82 and 334 errors, the latest counts favored the target while integrated input favored the chosen rival. A large difference in later target leads shrank substantially when the comparison used the same images.

The Brier score increased from native activity shares to recorded choice frequencies in 31 of 35 conditions. All 147 three-choice timeouts missed the gap criterion. Of 256 four-choice timeouts, 244 missed the rate threshold and 12 fell short of the required dwell.

## Limits

Measurements at choice depend on the recorded stopping rule. New input often favored the target after a wrong decision. Only 13 and 17 images supported a comparison of both histories within image. The neural shares are uncalibrated. The fitted sample, visual selection and three-choice assignment uncertainty limit inference. The analysis cannot establish a unique causal mechanism.

## Evidence

- [Eight-page illustrated report](<files/origins.pdf>)
- [Integrated results and figures](<README.md>)
- [Measurement, uncertainty and reproduction](<methods.md>)
- [Condition grid across all stages](<files/integrated_cells.csv>)
- [Error paths in each condition](<files/origins_cells.csv>)
- [Error paths by task and replacement level](<files/origins_summary.csv>)
- [Common times and recorded decisions](<files/checkpoints.csv>)
- [Window sensitivity by outcome](<files/window_check.csv>)
- [Joint leaders at decision and after 100 ms](<files/sequences.csv>)
- [Evidence history, timing and response support](<files/rival_history.csv>)
- [New input and activity through 100 ms after choice](<files/followup.csv>)
- [Same-image history contrasts](<files/overlap.csv>)
- [Object intervals and leave-one-object-out estimates](<files/object_checks.csv>)
- [Named rival counts and human responses](<files/rivals.csv>)
- [Signals and image support by outcome](<files/outcome_support.csv>)
- [Human response accounting](<files/human_balance.csv>)
- [Target shares and signed changes](<files/target_shares.csv>)
- [Absolute distances to condition accuracy](<files/target_distances.csv>)
- [Choice score interpretation](<scores.md>)
- [Brier scores by stage](<files/scores_stages.csv>)
- [Paired changes in Brier score](<files/scores_changes.csv>)
- [Time contrasts with matched omissions](<files/scores_cutoffs.csv>)
- [Common window, native window and choice](<files/scores_readout.csv>)
- [Image and trial support sensitivity](<files/scores_sensitivity.csv>)
- [Timing analysis](<timeparts.md>)
- [Departure terms in each condition](<files/timeparts_cells.csv>)
- [Timing across levels and endpoint changes](<files/timeparts_summary.csv>)
- [Paired source views across endpoints](<files/timeparts_paired.csv>)
- [Early evidence and departure within conditions](<files/timeparts_slopes.csv>)
- [Timing differences across repeats of the same image](<files/timeparts_repeats.csv>)
- [Confidence interpretation](<confidence.md>)
- [Confidence terms by condition and screen](<files/confidence_cells.csv>)
- [Confidence estimates and intervals](<files/confidence_summary.csv>)
- [Input and population leaders by confidence group](<files/confidence_paths.csv>)
- [Classification and evidence histories](<trace.py>)
- [Accounting and object resampling](<account.py>)
- [Choice score calculations](<scores.py>)
- [Timing calculations](<timeparts.py>)
- [Confidence calculations](<confidence.py>)
- [Chart production](<plots.py>)
- [Report assembly](<report.py>)
- [Independent aggregate and artwork checks](<verify.py>)
- [Python package versions](<requirements.txt>)
- [Figure 1 · Agreement at decision · 173.8 × 164 mm](<files/routes.pdf>)
- [Figure 1 · Editable SVG master](<files/routes.svg>)
- [Figure 2 · Input and activity after choice · 173.8 × 164 mm](<files/histories.pdf>)
- [Figure 2 · Editable SVG master](<files/histories.svg>)
- [Figure 3 · Named rival patterns · 173.8 × 164 mm](<files/alternatives.pdf>)
- [Figure 3 · Editable SVG master](<files/alternatives.svg>)
- [Figure 4 · Wrong and unresolved responses · 173.8 × 164 mm](<files/conditions.pdf>)
- [Figure 4 · Editable SVG master](<files/conditions.svg>)
- [Figure 5 · Accuracy accounting · 173.8 × 164 mm](<files/balance.pdf>)
- [Figure 5 · Editable SVG master](<files/balance.svg>)
- [Figure 6 · Choice distributions · 173.8 × 164 mm](<files/distribution.pdf>)
- [Figure 6 · Editable SVG master](<files/distribution.svg>)
- [Figure 7 · Departure time · 173.8 × 164 mm](<files/timing.pdf>)
- [Figure 7 · Editable SVG master](<files/timing.svg>)
- [Figure 8 · Confidence and evidence · 173.8 × 164 mm](<files/confidence.pdf>)
- [Figure 8 · Editable SVG master](<files/confidence.svg>)
