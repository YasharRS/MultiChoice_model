# R10 analysis summary for the manuscript

**The planned analyses of the fitted R10 models are complete.** The next step is to revise the Results and Discussion for *Neural Networks*. The figures and tables below refer to the 55-page working draft. The [analysis revision](https://github.com/YasharRS/MultiChoice_model/tree/081fbabb84c746047698eae2f2f6de740182cbe3/analyses) preserves the evidence used for that draft.

## Central question

How well does a visual decision model extended from two alternatives to three and four reproduce human choices, cursor-departure times and confidence when fitted to behavior across 35 conditions?

Each task included 20 participants and five levels of foreground replacement. The 15 three-choice and 20 four-choice conditions contributed equally within each task. Accuracy and cursor-departure time were primary. Confidence was secondary and informed readout selection. Ten simulation repeats per image yielded 12,600 paths. Fitting and evaluation used the same cohort and images.

## What the fits support

| Task | Accuracy MAE | Departure MAE | Confidence MAE | Original protocol |
|---|---:|---:|---:|---|
| Three choices | 5.12 percentage points | 48.20 ms | 7.15 points | Coverage criterion missed |
| Four choices | 3.61 percentage points | 33.17 ms | 4.29 points | Met |

Both primary mean errors fell within their margins in both tasks. In three choices, repeat ten supplied 395 of 418 eligible confidence reports, below the required 398. Separately, the one-sided 95% upper bound on accuracy error was 8.54 percentage points against a margin of 8.14. All ten repeats remain in the analysis. See [estimates](../A40_fit/files/fit_summary.csv) and [original decisions](../A40_fit/files/configuration.csv).

## Results in reading order

1. **Human behavior and fit.** Start with the 35 conditions in Figures 4–7 and Table 2. From 68% to 92% replacement, human cursor departure slowed by 171.89 ms in three choices. Wang slowed by 46.25 ms. The shortfall was 125.64 ms, with a pointwise 95% interval of 44.78–217.02 ms. A close overall mean can conceal a much flatter response to degradation. [Human data](../A36_human/analysis.md) · [Fit](../A40_fit/analysis.md) · [Endpoint changes](files/endpoints.csv)
2. **Confidence and timing.** Figures 8–10 compare matched images, individual observers and discrimination of correct versus incorrect responses. For correct choices, modeled departure times were much less variable than human times. One of 35 exploratory confidence contrasts survived Holm correction. For dog images at 92% replacement in three choices, Wang exceeded mean human confidence by 20.16 points. The other tests leave equivalence unresolved. [Confidence tests](confidence.md) · [Statistical tables](statistical_evidence.md)
3. **What Wang added.** In Figure 11, the difference in Brier loss between Wang and the simple accumulator varied with replacement in both tasks (adjusted p < .001). With images and predictions fixed, Wang had lower loss at all five three-choice levels and the two highest four-choice levels. Both three-choice models had higher loss than uniform choice. When objects and simulation repeats also varied, the four-choice Brier interval included zero. Report these qualifications alongside the advantages. [Model comparison](../../04_statistics/A44_strengths/analysis.md) · [Adjusted estimates](competition.md)
4. **How decisions formed.** Figures 3 and 12 trace visual counts, input delivered to Wang and competition between populations. With three choices, waiting for a sufficient lead over the strongest rival accounted for the modeled slowing. With four choices, the firing-rate threshold accounted for 119.18 of 122.16 ms. The tasks also differed in categories, training and circuit settings. [Vision](../../05_neural/A37_vision/analysis.md) · [Transfer](../../05_neural/A38_transfer/analysis.md) · [Wang](../../05_neural/A39_wang/analysis.md) · [Errors](../../05_neural/A41_origins/analysis.md)
5. **Continued competition.** Among errors where the chosen population led at commitment on a common 50 ms measure, the correct population led more often at 100 ms than at 50 ms. Increases were 3.91 and 10.28 percentage points, with adjusted intervals [1.39, 6.53] and [3.37, 17.19]. Input could still favor the target. Figure S20 describes activity after commitment. No recorded choice changed, and the experiment did not collect paired human judgments. [Paired analysis](../../05_neural/A39_wang/postchoice_stats.md)
6. **Sensitivity.** All 1,023 nonempty subsets of repeats per task kept both primary point estimates within their margins. When participants, objects and repeats varied together, both estimates stayed within their margins in 34.24% and 50.90% of draws. Table S10 shows how strongly accuracy depends on the object sample. These frequencies cannot predict performance on new objects. [Stability](../../04_statistics/A42_stability/analysis.md)

## Scope for the next draft

Lead with the extension of the binary framework and the quantitative fit to behavior. Use timing and error patterns to explain where the model succeeds and where it falls short. Keep the conditional comparisons distinct from generalization, and describe the neural results as properties of the fitted circuits. The comparisons do not isolate a causal effect of the number of alternatives or recurrence.

Three separate research proposals remain optional for this paper. They address [unseen participants and objects](../../07_proposals/P01_generalization/analysis.md), [the contribution of R-STDP](../../07_proposals/P02_learning/analysis.md) and [the contribution of recurrence](../../07_proposals/P03_recurrence/analysis.md). No new fit or simulation is required to report the present analyses.
