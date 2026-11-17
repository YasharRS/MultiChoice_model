Behavioral DT preprocessing and frozen native Wang comparison, 2026-11-17

This folder records the completed retrospective, same-cohort analysis. It contains aggregate results, plots, method policy and source snapshots only. Individual participant records, per-trial masks and per-person thresholds remain local; they are intentionally excluded from Git.

Primary preprocessing
- Verify the canonical preserved 25,200-row source hash (590c2c6d5cca779476997af94557e560766297ae6a45e1f734850b3336c6ef45).
- Within each participant and task, pool all classes/noises and calculate Q1/Q3 of positive finite natural-log DT.
- Mask DT when log(DT) > Q3 + 3*(Q3-Q1). This is statistical slow-tail trimming, not proof of an invalid acquisition.
- Preserve all original measured values, all choices including errors, RT and confidence. DT/joint/time-pair validity masks record the exclusion. No whole trial is removed from the primary analysis.
- No hard minimum DT is imposed: the inspected acquisition clock starts in the post-mask response stage, and stored mouse trajectory cadence is not the DT sampling resolution.
- Fixed sensitivity: two-sided 4 scaled-MAD on log DT. It is not substituted for the primary rule based on better fit.

Comparison
The previous complete, technically eligible R3 native models are frozen: t11 ac684518e588c8999d6b2007b7f896d85c909e24cdfed549aebdf639578cd262 and W0 99cb87fa546009491aa77fcb67081a4ecf7fa28f3042eee60a5abb2008ea1aa9. These are the archived 2000-neuron, 1000-ms input, 20-Hz/50-ms-dwell models. Choices are native circuit winners; DT uses the previous fixed additive offset. No probabilistic choice decoder, DT regression, model refit or new GPU run occurs here.
Human means first balance valid sources within participant/cell and then participants/cells. Human-human margins are rerun with the exact registered 200 common-source/independent-subject resamples. Human plot intervals use 2000 resamples; native intervals use three actual repeat blocks.

Primary result
3class: 15/10800 DT exclusions (0.139%); native DT MAE 46.5696 -> 46.6158 ms.
4class: 76/14400 DT exclusions (0.528%); native DT MAE 46.9048 -> 39.0661 ms.
Accuracy MAE is unchanged: 10.7932 and 8.9907 percentage points. All images remain represented. Both previously failed choice safeguards remain failed; no model is newly accepted.

Additional user-requested diagnostic
whole_trial_sensitivity.json hypothetically masks all endpoints of the SAME 91 flagged trials. It is not the adopted dataset. Accuracy MAE changes 10.7932 -> 10.7770 pp and 8.9907 -> 8.8458 pp. This changes the analyzed human response sample, not the circuit. Statistical slow DT alone is not evidence that choice and confidence are invalid.

Reproduction
The source/ files are unmodified snapshots of the scripts that generated the local artifacts. To rerun, copy both scripts and protocol.json to a fresh local OUTPUT directory outside the repository; configure the local canonical source, prior native display report and BASE project-library paths. Use the existing NumPy/SciPy project interpreter to run preprocess_compare.py, then plot_comparison.py <OUTPUT/comparison.json>. Do not overwrite a previous output. Original raw human and heavy native artifacts must be available locally at the pinned hashes; they are not distributed here.
The JSON path/hash pins describe the original local artifacts. Referenced private inputs are intentionally absent from this publication bundle. Local workstation paths are retained for provenance; configure them on a different computer.

Limitations
This is a retrospective sensitivity analysis after substantial model development, not a new independent validation. Statistical trimming can remove genuine slow decisions. Historical acquisition code provenance and some 3class session/chronology evidence remain incomplete. Preserve and report the untrimmed results alongside the trimmed results. No individual responses were uploaded.
