# From first events to the early circuit response

The sensory advantage of the target was smaller at 92% replacement than at 68% in both networks. At the same early checkpoint, Wang population activity also shifted away from the target. These are measurements of successive stages within a coupled model.

## Observations, weights and time

We checked the identity of both trained networks, their archived Conv3 events and their fixed populations against the [release](../../../publication/r10/README.md). Each site contributes one event in its first active bin to every pool containing it. Each pool accumulates these events through time. A softmax with temperature one and zero bias converts the cumulative counts into relative shares. Each bin's input rate is the share multiplied by the total **new** events in that bin, the fixed output gain and the task's dose scale, divided by the bin width in seconds. An empty bin contributes no input even when the softmax is defined.

We independently reconstructed the expected dose and compared the [generated rates](../../../publication/r10/runtime/native_source/unit_causal_generator.py) with all archived data rows in 50 and 60 native batches. The full-window target share is the integrated rate of the target divided by the integrated rate of all pools for an image. It is defined for every image. The 35 means give equal weight to the 36 images per condition. The mean absolute distance between these shares and the human accuracy targets was 2.493 and 0.068 percentage points. The corresponding distance for Wang choices was 5.122 and 3.607 points. These quantities measure different stages. The [search objectives](../../../research/r10_review/conv3_selection_losses.md) explicitly used the human accuracy targets.

**Timing matters.** The input adapter places 30 visual bins on a 50–550 ms observation window and delays delivery by 16.7 ms. The input therefore spans 66.7–566.7 ms. At the existing [A20 checkpoint](../A20_temporal/files/temporal_checkpoints.csv) of 101.7 ms, both tasks still had zero decisions. Only the first two whole bins and 1.7 ms of bin 3 had arrived. The fifth bin ends at 150 ms. Treating all responses by bin 5 as available at 101.7 ms would include later evidence.

## The early comparison

We integrated each option's rate to the common 101.7 ms boundary and computed target minus mean rival in expected source events. No new Poisson draws were made. A zero total gives zero **absolute** difference and an undefined **relative** share. At 92%, this affected 14/108 and 13/144 images. [Option means](files/option_shares.csv) explicitly count images with positive early input and exclude zero totals only for relative input shares. The circuit measure divides each pool's spike count by the total across selective pools in the trailing 50 ms through tick 1017 inclusive. The circuit margin is the target share minus the mean rival share.

We averaged the ten circuit repeats within each image, then views within each object. The image means match [A18](../A18_dynamics/files/time_course.csv) and the equal-object means match [A20](../A20_temporal/files/temporal_checkpoints.csv) at the registered endpoints. Object-weighted results follow.

| Quantity | Three choices, 68% → 92% | Four choices, 68% → 92% |
|---|---:|---:|
| Expected input difference | 3.463 → 0.920 | 3.145 → 0.088 |
| Difference in activity shares | 0.210 → 0.063 | 0.160 → −0.002 |
| Correlation of changes across objects [95% interval] | 0.953 [0.921, 0.975] | 0.969 [0.946, 0.990] |
| After centering changes within category | 0.953 | 0.938 |
| Range after leaving out one object | 0.943–0.958 | 0.962–0.982 |

Each correlation uses one pair of 92% minus 68% changes per object (29 and 39). These associations were explored after inspecting available endpoints. The intervals describe the sensitivity to the set of objects. They condition on the observed repeat averages. The circuit receives these same inputs by construction. The high correlation cannot establish the independent contribution of recurrent processing or any mechanism in humans.

The endpoint differences do not imply a monotone decrease. The three-choice mean circuit advantage was 0.223 at 80%, above the 68% value. The original [A20 pre-choice temporal tests](../A20_temporal/files/temporal_clusters.csv) gave adjusted cluster probabilities of 0.0569 and 0.00032 across the original four comparisons. Only the four-choice pre-choice cluster met that family threshold. No new significance test was performed on the time courses.

For the intervals in [object_changes](files/object_changes.csv) and [early_association](files/early_association.csv), we used 10,000 whole-object bootstrap samples within category, resampling paired endpoints together, preserving views and the number of objects per category. The seeds are 37021 plus choice count for activity and 37022 plus choice count for associations. Fixed population descriptions, matched-image counts and the selected cow example are descriptive summaries of the archive. No sampling interval over individual sites or repeated paths was used.

## N01 · Cow at 80% replacement, three choices

| Response | Human, 720 trials | Wang, 360 paths | Wang minus human | Input share by 114.7 ms | Full input share |
|---|---:|---:|---:|---:|---:|
| Cow | 367 (50.97%) | 251 (69.72%) | +18.75 pp | 58.83% | 52.35% |
| Dog | 162 (22.50%) | 54 (15.00%) | −7.50 pp | 22.78% | 21.30% |
| Horse | 191 (26.53%) | 55 (15.28%) | −11.25 pp | 18.39% | 26.34% |

All percentages of choices use **all** trials or paths, including any unresolved path. This condition had zero unresolved paths. Among errors alone, the horse fractions were 191/353 (54.11%) and 55/109 (50.46%). The model's lower rate of horse choices contributed more to the 18.75-point accuracy difference than the lower rate of dog choices.

The relative sensory evidence changed over time. At the 114.7 ms decision gate, input favored dog over horse on average across the 36 images. The final means favored horse. At the gate, the input leader was cow on 25 images, dog on six and horse on five. By 566.7 ms those counts were 22, six and eight. This shift is consistent with some horse evidence arriving late. It cannot account on its own for the lower frequency of both alternatives.

The gate-time input leader matched 339/360 eventual choices. Among 290 paths decided at the gate, 288 matched that leader. The full-window leader matched 283/360 paths and 223/290 decisions at the gate. The latter is a retrospective comparison containing post-decision input. The paths repeat the same 36 images. They provide no independent replication of 360 stimuli. The human comparison uses aggregate response counts because image assignment within some three-choice categories is uncertain. [Timing counts](files/cow_timing.csv) · [Human audit](../../06_audits/A24_order/order.md) · [Matched conditions](files/vision_cells.csv)
