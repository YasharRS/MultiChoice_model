# Multi-alternative competition and decision difficulty

**1 January 2027 · Research log · Exploratory analysis of the fitted sample**

At a given degradation level, images with a larger share of votes for one wrong option tended to elicit lower human accuracy, longer decision times and lower confidence. Once peer accuracy was also held fixed, the evidence for a separate contribution of the distribution of errors was inconclusive. The data do not establish that three weak competitors make a decision harder or easier than one strong competitor.

[Machine-readable record](review.json) · [Seven analyses](figures/Competition-review.pdf) · [Fixed-noise comparisons](figures/Competition-within-noise.pdf) · [One versus three](evidence/one_vs_three.csv)

## Two questions about difficulty

**Q01. What else varies when image degradation is fixed?** Among 31 cow images with 20 responses each at 86% degradation in 4AFC, accuracy ranged from 8/20 to 18/20 (40–90%). This is an observed range across images. Sampling variation also contributes. The data leave open how much is due to viewpoint, class similarity, retained diagnostic features or the relative evidence for different classes. We did not isolate those factors. [Ranges by class and level](evidence/accuracy_ranges.csv)

**Q02. At the same degradation and accuracy, do errors concentrated on one alternative differ from errors split equally across three?** In 4AFC we compared image means for all decisions when all errors went to one wrong class versus equal counts on all three wrong classes. These are observed response patterns across people. They do not measure the strength of individual neural competitors.

| Human outcome | Images with one wrong class | Images with three equal classes | Three minus one | 95% interval |
|---|---:|---:|---:|---:|
| Decision time | 11 | 10 | −43.01 ms | −92.93 to +14.73 |
| Confidence | 10 | 8 | −1.92 points | −7.95 to +4.64 |

Only **17/20 correct (85%)** supported both patterns at a common degradation level. The error counts were 3–0–0 versus 1–1–1 at 68%, 80%, 86% and 92%. The earlier 70% illustration, 6–0–0 versus 2–2–2, had no overlapping level. Both intervals include zero. This small comparison neither establishes a difference nor demonstrates equivalence. Accuracy is fixed by design, so it cannot be an outcome here.

The primary comparison matched the degradation level, number of votes and number correct, leaving class and view unmatched. It used 21 images from 16 objects for time and 18 images from 13 objects for confidence. The within-stratum difference is weighted by n₁n₃/(n₁+n₃). With any three occupied wrong classes, including uneven splits, the estimates changed to +5.67 ms and −1.85 points. The time direction is sensitive to the definition. The matching question is specific to four choices.

[Contrasts and sensitivity](evidence/one_vs_three.csv) · [Level-specific means](evidence/matched_strata.csv) · [Eligibility](evidence/support.json) · [Reproduction code](matched_errors.py)

## Questions tested in human behavior and the model

| ID | Question | Finding and limit | Evidence |
|---|---|---|---|
| Q03 | What does a response count of two mean? | Two distinct alternatives received votes in a task offering three or four. At 92% in 3AFC, all 108 images received all three responses. Leaving out one observer yielded just four focal reports with two peer options, including only two C1 ratings. | [Full-panel counts](evidence/all_votes.csv) · [Means and sample sizes](evidence/means.csv) |
| Q04 | Within each noise level, does a wider spread of choices track performance? | Across ten task-by-level estimates, the human slope was negative for accuracy in nine, positive for DT in ten and negative for confidence in nine. The two reversals occurred in the sparse 3AFC comparison at 92%. | [Trends](evidence/slopes.csv) · [Directions and intervals](evidence/direction.csv) |
| Q05 | Does the leading wrong option predict behavior at fixed noise? | A larger share of all peer votes for the leading wrong option tracked lower accuracy, higher DT and lower confidence in all ten human comparisons. Of 30 pointwise intervals, 29 excluded zero. The 3AFC DT interval at 92% included zero. In 4AFC each additional ten percentage points of share corresponded to −5.52 confidence points in humans and −1.00 in the model. | [Pooled slopes within levels](evidence/pooled.csv) · [Fixed-noise figures](figures/Competition-within-noise.pdf) |
| Q06 | Does either association persist at equal observed peer accuracy? | After matching on target class, degradation, number of peers and correct votes, all twelve pooled human intervals across the two predictors, two tasks and three outcomes included zero. There was less variation left to compare. | [Adjusted estimates](evidence/peer_adjusted.csv) |
| Q07 | When both sources choose the same wrong class on the same image, do their confidence ratings agree? | Model minus human was −0.77 points on 160 images in 3AFC and +28.05 on 50 in 4AFC. In 4AFC, 738 of 1,180 screened human error scores fell below the model minimum of 54.24. | [Exact matching](evidence/paired_summary.csv) · [Rating limits](evidence/limits.csv) |
| Q08 | Are rare errors slower or less confident than common ones? | Relative to the modal human error, rare human errors had −6.55 and −11.66 confidence points in 3AFC and 4AFC. The 3AFC model difference changed sign when model repeats defined rarity. Very few model images supported both error types. | [Contrasts](evidence/rare_contrasts.csv) · [Figures](figures/Competition-review.pdf) |
| Q09 | What changes from 68% to 92% degradation for the same views? | Accuracy fell by 26.63 and 28.39 percentage points in humans and 24.07 and 32.29 in the model. DT rose by 172.50 and 168.78 ms in humans versus 63.41 and 132.65 in the model. Confidence fell by 30.42 and 18.99 points in humans versus 27.08 and 7.86 in the model. View counts vary by measure. | [Matched views](evidence/paired_summary.csv) |
| Q10 | Does the most frequent wrong choice change with degradation? | The modal human error changed for 39/83 and 30/50 qualifying views. Split-panel disagreement across levels exceeded same-level disagreement by only 2.77 and 0.25 percentage points. Both intervals included zero. The 4AFC model endpoint estimate used eight views. | [Observed switches](evidence/noise_identity.csv) · [Split reliability](evidence/noise_reliability.csv) |

## Questions about the model’s dynamics

| ID | Question | Finding and limit | Evidence |
|---|---|---|---|
| Q11 | Can an alternative outside the early top two win? | At 35 ms after circuit input began, the eventual correct choice was strictly outside the top two on 415/3,314 and 1,880/6,006 correct model decisions. | [Rank analysis](figures/Early-competition.pdf) · [Time course](evidence/timecourse.csv) |
| Q12 | What narrows the final firing rate difference as degradation increases? | On matched correct C1 views the chosen rate fell by 9.86 and 38.23 Hz. The strongest unchosen rate changed by −0.62 and +2.66 Hz. The resulting gap narrowed by 9.24 and 40.89 Hz. | [Matched rates](evidence/paired_summary.csv) |
| Q13 | Can the strongest competitor change while the chosen class stays ahead? | During the last 20 ms, 304/2,072 and 556/5,030 eligible decisions included a sustained switch, counting returns. Keeping the initial competitor for the confidence calculation raised mean scores by 2.70 and 0.19 points on eligible correct C1 trials with different endpoint competitors. | [Trajectories](figures/Competitor-switches.pdf) · [Correct decisions](evidence/whole_interval.csv) · [Confidence check](evidence/confidence_check.csv) |
| Q14 | Do switches track the three outcomes? | Pooled switch-related accuracy differences of −5.99 and −13.36 percentage points shrank to −0.89 and −1.30 on the same image. Matched DT differences were −5.08 and +8.53 ms and confidence differences were +0.30 and −0.06. The six adjusted human image associations included zero. | [Stable versus switched](evidence/paired_summary.csv) · [Human image check](evidence/image_switch_slope.csv) |
| Q15 | Does error-trial switching decline at higher degradation? | The 92% minus 68% estimates were −10.39 and −18.42 percentage points. Both intervals included zero when resampling objects and repeats. | [Rates](evidence/rates.csv) · [Changes](evidence/changes.csv) · [Figure](figures/Switch-probability.pdf) |
| Q16 | Do lower-ranked competitors generally weaken? | That explanation was unsupported. On eligible errors the second competitor changed by +0.09 Hz in 3AFC and +0.54 Hz in 4AFC. The third changed by +0.30 Hz in 4AFC. | [Rate contrasts](evidence/contrasts.csv) · [Ranked activity](figures/Competitor-activity.pdf) |
| Q17 | On errors, can the true class become the strongest competitor late? | Among 4AFC errors where the true class started below first among competitors, entry dropped from 20/23 to 28/124. Only four images contributed at 68%. In 3AFC it fell from 17/53 to 8/102 and depended on selection criteria. This was an exploratory follow-up. | [Entry rates](evidence/conditional.csv) · [Directions](evidence/error_switches.csv) · [Sensitivity](evidence/entry_contrasts.csv) |

## Scope and interpretation

Paired numbers above are in 3AFC then 4AFC order unless specified. Both tasks used 20 observers, DT3 and C1, 10,785 and 14,324 human choices, and ten locked R10 repeats per image. Fresh simulation seeds reuse the fitted sample. No model selection, readout, data, manuscript or approval status changed. The questions are exploratory and overlap in their evidence.

- **Human evidence.** Peer measures omit the focal person. The reference panel contains 17–19 others. Model means are paired on the exact degraded image. Q02 instead compares full-panel image means. The vote measures describe disagreement across people. We have no direct measure of changes of mind or individual neural competition in the human data.
- **Model evidence.** The chosen class must lead at all 21 samples from −20 ms through choice. The strongest unchosen population must be unique and stable over the first and last five samples separately. A different competitor must hold that position for at least five consecutive samples. Rates use a trailing 50 ms window. The task-specific decision windows are separate.
- **Uncertainty.** The 95% pointwise percentile intervals use 10,000 bootstrap draws of physical objects within category. The selected exact-error, view-change and switching checks also resample observers or model repeats as identified in the evidence tables. These exploratory intervals do not include fitting uncertainty or a multiplicity adjustment. In Q02, observed image labels stay fixed and draws with no comparison are omitted.
- **Open questions.** How much variation in difficulty can viewpoint, retained diagnostic features and category similarity explain separately? Would the one-versus-three contrast persist with more matched images and target-class balance? Does an individual observer actually change competitors during a trial? The current analyses leave these questions open.

To reproduce Q01–Q02 from the original workspace, run `tmp/human_R10_py/Scripts/python.exe -B repos/MultiChoice_model/research/competition_review_20270101/matched_errors.py`. The record stores aggregate summaries only. The source exports remain in the private workspace. The prior analysis directories and file hashes are listed in [review.json](review.json).
