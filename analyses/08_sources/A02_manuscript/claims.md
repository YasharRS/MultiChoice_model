# What the fitted models explain

The Wang model met the specified mean-error margins for accuracy and cursor-departure time in both tasks. These estimates describe the participants and images used in fitting. Agreement varied across individual images, correct and incorrect responses, and parts of the timing distribution.

## Evidence and limits

| Question | Finding and interpretation | Records |
|---|---|---|
| How closely did the model reproduce condition means? | Mean absolute accuracy errors were 5.122 and 3.607 percentage points for three and four choices. Departure-time errors were 48.204 and 33.170 ms. In a supplementary check, the upper one-sided 95% bound for three-choice accuracy error was 8.539 percentage points, above the 8.144-point margin. | A06, A28 |
| How often was confidence defined? | Nine of ten three-choice repeats reached 95% coverage. In repeat 10, confidence was defined on 395 of 418 eligible paths. The minimum was 398. The decision to accept this exception came after observing the result. All ten repeats remained in the analysis. All ten four-choice repeats met the coverage criterion. | A06, A16 |
| What does the timing fit capture? | The human measure ends when the cursor starts moving. In the three-choice model, 3,704 of 5,253 unique decisions (70.51%) occurred at the first permitted instant. A constant time offset shifts the mean and leaves the narrower model distribution unchanged. | A08, A27 |
| Does confidence agree across images and distinguish correct choices from errors? | After removing the mean of each category and degradation level, Spearman correlations between human and model image means were 0.019 with three choices and 0.200 with four. Four-choice AUROC2 was 0.832 in humans and 0.678 in Wang. | A09, A10 |
| How much does recurrent competition contribute? | A simple accumulator also met the mean-error margins for accuracy and departure time. Each of the six intervals for differences in model errors included zero. This exploratory comparison leaves superiority, equivalence and the necessity of recurrent connections unresolved. | A17, P03 |
| How much does visual learning contribute? | Human accuracy informed the selection of Conv3 groups. Isolating the last reward-modulated learning stage requires matched comparisons with the preceding checkpoint. Estimating the effect of all visual learning additionally requires an untrained control. | A14, A26, P02 |
| Where might the results generalize? | The same cohort and images contributed to selection and evaluation. Repeats measure simulation variability. Training included other views of the evaluation objects. Within-category image order remains uncertain for part of the three-choice data. Several features of the two tasks varied together, so the effect of the number of alternatives remains unresolved. | A05, A12, A24, A26, P01 |

## Reproduction and data access

The [registered replay](../../../publication/r10/README.md) uses fixed rules and archived simulation outputs. The [reproduction guide](../../../research/r10_review/REPRODUCIBILITY.md) and [download manifest](../../../research/r10_review/downloads.json) describe the available files. The [accumulator comparison](../../../publication/wang_simple/README.md) is a separate exploratory analysis. Recomputing participant-resampled intervals and human standard errors requires authorized access to the behavioral records.

See [the quantitative comparisons](analysis_writing.md) and [the evaluation designs](prewriting.md) for details.
