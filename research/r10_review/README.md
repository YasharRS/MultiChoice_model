# R10 analysis update

> **Archived R10 evidence.** The [current two-stage results and replay](../../publication/two_stage_r10/README.md) use independent simulation seeds. The files below remain tied to the original release.

[Compare the three-choice and four-choice selection losses](conv3_selection_losses.md)

[How the three-choice Conv3 groups grew and shrank from 24 initial members](conv3_group_sizes.md) · [All 132 accepted changes](conv3_group_sizes.csv)

The [access-controlled manuscript](https://github.com/YasharRS/multi-alternative-model-manuscript/blob/main/manuscript.pdf) reports the ten repeats in the [original registration](https://github.com/YasharRS/MultiChoice_model/tree/c207243796121c2ee760324b3dde952b1f9d9fbc). Frozen review files retain their original hashes.

The updated code is under work/ at the repository root. The three-choice analysis handles JSON serialization. The four-choice checks separate required mean accuracy and departure bounds from optional uncertainty comparisons and test the data and control paths separately. The original three-choice exception remains 395 of 418 in repeat 10. Its upper accuracy error bound was 8.539 pp against 8.144 pp. All ten repeats were retained for both tasks.

[Replay instructions](../../work/manuscript_extensions_20261127/REPLAY.md) cover corrected type-2 ROC integration, image agreement, timing, neural summaries and exploratory estimates. The CSV files here contain aggregate results. ROC_verification.csv compares the areas of the plotted curves with pairwise estimates. The manuscript repository contains the complementary plotting and confidence scripts under generated/.

Use an authorized copy of the original workspace for data-dependent tests and replay. The [release](REPRODUCIBILITY.md) includes screened native batches and a portable replay. The original workspace, individual observations and machine-specific caches remain private. Keep the historical payload code intact for hash verification. The updated scripts are provided separately from those inputs. No new fit or simulation was performed for this revision.
