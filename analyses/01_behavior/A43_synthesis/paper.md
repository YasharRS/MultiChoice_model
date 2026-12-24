# Visual evidence and the timing of human multi-alternative decisions in a spiking network

*Proposed Results and Discussion for the R10 analyses. The title is provisional. Figure numbers refer to the [five synthesis figures](files/synthesis.pdf). The [claim review](claims.md) links each interpretation to the underlying analyses.*

## Central finding

The fitted network reproduced the direction of the behavioral changes associated with visual degradation. Its decision rule constrained when responses could occur, allowing close agreement in mean departure time to coexist with markedly reduced slowing and response variability.

## Results

### Behavioral changes across 35 conditions

We compared 20 participants per task with ten repeats of the fitted network on each of 1,260 images. The analysis included 25,109 eligible human trials and 12,600 network paths. Each of the 15 three-choice and 20 four-choice conditions combined one target category with one of five levels of foreground replacement. We defined movement onset as the first cursor departure and compared it with the mapped network decision time. Unresolved paths counted as incorrect and contributed no departure time. Confidence was a secondary outcome.

Increasing foreground replacement from 68% to 92% reduced human accuracy by 26.63 and 28.34 percentage points in the three- and four-choice tasks, respectively. Participants began moving 171.89 and 168.67 ms later and reported confidence scores 32.37 and 19.12 points lower. The model showed all three trends in both tasks (Fig. 1). In a descriptive comparison of successive levels, the direction of change agreed at all 24 steps after averaging over categories and at 79 of 84 steps within categories.

The magnitude of the changes differed most clearly in the three-choice task. Mean departure times were 678.49 ms in participants and 678.15 ms in the network. Across the two replacement endpoints, however, model departure time increased by only 46.25 ms. The model minus human difference in slowing was −125.64 ms (pointwise 95% bootstrap interval −217.02 to −44.78 ms), resampling participants, objects and repeats together. Model confidence declined by only 14.06 points, yielding a change difference of +18.31 points (10.05 to 26.23). At 92% replacement the model exceeded human confidence in all three categories, by 14.66 to 20.16 points.

### Visual degradation weakened the early target advantage

We examined the representation, the input delivered to the decision circuit and competition between selective populations (Fig. 2). With 92% replacement, fewer Conv3 sites had responded by the fifth visual bin than with 68% replacement for every sampled object. With equal weight per object, the active fraction fell from 46.20% to 17.94% in the three-choice task and from 58.89% to 35.22% in the four-choice task.

To compare circuits before any response, we evaluated input and spiking at 101.7 ms, 35 ms after the start of sensory delivery. Only the first three delivery bins had begun at this point. The target's integrated input advantage over the strongest rival fell from 2.19 to 0.54 expected events per source in three choices and from 2.25 to −0.24 in four. The corresponding endpoint changes in target spike share relative to the strongest rival in the preceding 50 ms were −12.12 percentage points (95% object interval −21.15 to −3.24) and −14.80 (−19.19 to −10.24). These differences describe endpoint contrasts. The three-choice spike advantage peaked at an intermediate replacement level.

### Different decision criteria limited the two fits

Reapplying the original decision rules to the recorded spikes recovered every choice and timeout. In the three-choice circuit the leading population already met the rate criterion when the decision gate opened. At that instant, 3,704 of 5,253 resolved paths also met the required lead over the runner-up (Fig. 3). The gate and the fitted offset placed the earliest departure at 662.84 ms, later than seven of the 15 human condition means. The full 46.25 ms increase in modeled departure time reflected additional waiting for a sufficient lead. All 147 timeouts lacked a qualifying lead.

In four choices the model slowed by 122.16 ms. Waiting for the rate criterion accounted for 119.18 ms of this change. Of 256 timeouts, 244 failed to reach the rate criterion and 12 failed to sustain the required state. At 92% replacement, the model's accuracy was 3.77 percentage points below human accuracy when all paths were included. Restricting the denominator to resolved decisions placed it 7.47 points above human accuracy.

The integrated input leader matched the eventual choice on 75.23% and 58.32% of resolved paths at the common early checkpoint, rising to 97.37% and 98.69% at the recorded decision. On 334 of 941 wrong four-choice decisions, the latest cumulative visual counts already favored the target while the integrated input still favored the selected rival. Only 82 of 1,914 wrong three-choice decisions showed this pattern. Evidence at the time of commitment therefore carried information about earlier input that was absent from the identity of the current count leader alone.

### Agreement depended on the level of comparison

Across conditions, Spearman correlations between human and model accuracy were 0.752 and 0.916 (Fig. 4). After subtracting each series' condition means, correlations across individual images were −0.004 (95% object interval −0.121 to 0.118) and 0.265 (0.153 to 0.354). Uncertainty in the assignment of some three-choice images limits the first estimate. Excluding the known conflicting schedule left it close to zero.

For correct responses, the average within-participant span from the 10th to the 90th percentile of departure time was 643 and 404 ms. Within network repeats it was 14 and 144 ms. The model also separated correct and incorrect responses less strongly in its confidence scores. In four choices, for example, scores on correct responses averaged 82.28 in humans and 81.72 in the model. On errors the corresponding means were 51.94 and 70.01. Within conditions, the model minus human difference in confidence discrimination (type 2 AUROC) was −0.128 (95% interval −0.171 to −0.076) for four choices and −0.008 (−0.038 to 0.023) for three. These distributional intervals keep images fixed.

### Stability and formal fit criteria

Accuracy and departure mean absolute errors were 5.12 percentage points and 48.20 ms in three choices and 3.61 points and 33.17 ms in four. All 1,023 nonempty subsets of the ten repeats per task remained within both numerical references. The original three-choice protocol also required 95% confidence coverage in each repeat. Repeat ten supplied 395 of 418 eligible scores (94.50%), so the run missed this requirement. We retained it in full. The four-choice run met its protocol.

When participants and repeats varied with images fixed, both primary errors remained within reference in 91.82% and 97.38% of bootstrap draws. When objects also varied, these fractions fell to 34.24% and 50.90%. Of six model minus human differences in endpoint changes, only the three-choice departure and confidence intervals excluded zero under joint resampling (Fig. 5). The four-choice accuracy difference of −5.76 percentage points had an interval of −10.40 to −0.57 with images fixed and −15.36 to 4.18 when objects varied. These intervals are pointwise and exploratory.

## Discussion

The behavioral comparison identifies a specific limitation of mean-based evaluation. A constant offset can align average departure times while leaving the change with degradation and the spread of responses unchanged. In three choices, the earliest possible departure already exceeded nearly half of the human condition means. The concentration of decisions at that bound helps explain why the fitted model had little room to reproduce faster responses on clearer images. A useful test of a decision rule is therefore whether it jointly accounts for the level, change and distribution of response times.

The model provides a way to examine how competition unfolds under weak visual evidence. Target selectivity declined in both the integrated input and the early population response. At decision, a rival could retain an accumulated advantage even after the target led in the latest counts. The stopping time itself depends on population activity. Moreover, shifting the input schedule by 16.7 ms while holding spikes fixed reversed the task ordering of three-signal agreement on errors. The recorded trajectories support a description of timing within these circuits. Establishing causal effects would require changing the input and simulating the resulting activity.

Behavioral agreement was most apparent at the scale of task conditions. An observer could estimate each condition from the human means of the other categories at the same replacement level and also meet all six numerical references. This comparison uses the same cohort. It illustrates how much structure is available from degradation alone. The image rankings, narrow time distributions and high confidence on errors impose additional constraints on any account of human decisions.

The tasks differed in images, categories, fitted circuit parameters and decision rules. Their differences cannot be attributed to the number of alternatives alone. Human behavior informed model selection, and the same fitted images and participants contributed to evaluation. The present evidence concerns the model's internal dynamics and behavioral fit. Testing whether these dynamics improve prediction requires a comparison on independently reserved participants and objects, with matched training and readout procedures for a simpler alternative. Establishing a corresponding neural mechanism in humans would require independent neural evidence.

---

[Numerical results](files/endpoints.csv) · [Claims and alternatives](claims.md) · [Methods and reproduction](methods.md) · [Overview](README.md)
