# Visual processing in R10

[Conv1 through behavior](layers/) | [Clean and noisy feature maps](feature_maps/) | [Five-page report](files/vision.pdf) · [35 conditions](files/vision_cells.csv) · [All evidence and code](analysis.md) · [Analysis catalog](../../README.md)

**Degradation changed both whether Conv3 sites responded and when they responded.** All 29 objects in the three-choice task and all 39 in the four-choice task had fewer active sites by bin 5 at 92% than at 68% replacement. Among the same sites responding to the same views at both levels, first events also came later on average for every object.

This report follows the two frozen visual networks from training to the sensory signal entering the decision circuit. It uses the archived 540 and 720 images, 36 per condition, with one Conv3 representation per image. Only the circuit analysis uses the ten downstream repeats. No new training, selection, fit or simulation was performed.

| Measure, 68% → 92% foreground replacement | Three choices | Four choices |
|---|---:|---:|
| Sites active by bin 5 | 46.20% → 17.94% | 58.89% → 35.22% |
| Sites active by bin 30 | 68.19% → 46.90% | 76.08% → 65.64% |
| Mean first bin among responding sites | 5.69 → 11.66 | 4.82 → 8.03 |
| Paired site and view, mean onset shift | +7.27 bins | +4.12 bins |
| Paired responses occurring later | 79.75% | 71.42% |
| Early target advantage in Wang activity at 101.7 ms | 0.210 → 0.063 | 0.160 → −0.002 |

The table weights objects equally. Visual bins describe the order of events. Circuit times are milliseconds on the R10 clock. See [timing and denominators](bridge.md) before comparing them.

## Scope and evidence

| Analysis step | Status | Evidence |
|---|---|---|
| 3.1 · Architecture and learning | Verified | [Encoding, training and layer dimensions](learning.md) · [Weights](files/learning_layers.csv) |
| 3.1 · Earlier layer firing histories | Insufficient data | Full evaluation traces for Conv1 and Conv2 are unavailable. Their weights, geometry and thresholds were checked. |
| 3.2 · Response onset and silence | Verified and extended | [First-event profiles](representation.md) · [30 bins per condition](files/representation_time.csv) · [Paired responses](files/paired_onsets.csv) |
| 3.3 · Selectivity and rank stability | Completed | [Category preference](files/stability.csv) · [Alignment with assigned pool](files/pool_preference.csv) |
| 3.4 · Fixed populations | Completed | [Overlap](files/overlap.csv) · [Member counts and fractions](files/pool_response.csv) |
| 3.5 · Category separation | Completed | [Spatial and channel similarity](files/representation_similarity.csv) · [Human errors](files/representation_pairs.csv) · [Matched cow images](files/matched_cow.csv) |
| A35 and N01 · Early input and the cow accuracy gap | Reviewed | [Analysis of input timing and errors](bridge.md) · [Reconstructed margins](files/early_circuit.csv) |

## 1 · What the visual network learned

The two networks had different starting weights and threshold settings. During the final learning phase, Conv1 and Conv2 weights stayed fixed and 252 and 350 of the 400 Conv3 channels changed. Teaching labels identify groups used during training. The later output pools select individual spatial sites. [Checkpoint analysis](learning.md) details the distinction and the limits of the recorded validation measures.

![Weight changes by teaching group](files/learning.svg)

## 2 · Separating loss of activity from delay

For each view, we paired spatial sites by channel and position across the two endpoints. A site silent at one level has no paired latency. In the three-choice network, 21.36% of sites on average responded at 68% and fell silent at 92%, while 0.07% showed the reverse. With four choices those fractions were 10.48% and 0.04%. Among sites with both responses, we measured the signed bin shift on each view, then averaged views within each object. This isolates timing changes among persistent responders. It does not impute onset times for silent sites.

The bin-5 activity changes were −28.26 percentage points (95% object interval −30.82 to −25.64) and −23.67 (−26.88 to −20.62). The mean first bin among all responders rose even though the peak of the first-event distribution stayed at bin 4 or 3, respectively. [Object changes](files/object_changes.csv) · [Matched sites](files/paired_onsets.csv) · [Silence and onset](files/representation_profile.csv)

![Early and cumulative responses and stability of the top category](files/onset.svg)

## 3 · Which sites preferred which category?

For each of 90,000 sites we counted the images that elicited an event by each cutoff, out of 36 per category. The unique highest count at 68% defined the reference category. We kept this label fixed across replacement levels. At bin 5, 66,468 and 60,143 sites had a unique reference preference. At 92%, 46.74% and 52.17% of these sites retained it as the unique maximum. Another 13.19% and 8.11% tied at the top, including all-zero ties. The rest preferred another category.

Bin 30 defines its own reference sets of 45,846 and 30,342 units. Retention there was 68.41% and 63.50%. Different denominators prevent treating that contrast as a within-unit recovery. The [stability table](files/stability.csv) also gives mean within-site Spearman correlations between category ranks at 68% and each level. Ranks average ties and exclude constant vectors. Defining a preferred category on the same views favors the reference endpoint.

The fixed-pool analysis uses the assigned group as a second reference, independent of this ranking rule. A site can respond more to another category than to its assigned one. By bin 5, cup images activated the largest fraction of sites in **all four pools** when levels were averaged equally. The cup pool had 245 members and the car pool had 185, giving about 70 and 49 active members on cup images. R10 adds events, so unequal pool sizes matter. A shared site counts once in each pool. We count it once in the selected-site summaries.

![Pooled response fractions by category and overlaps between fixed pools](files/pools.svg)

Rows in A–D are assigned pools and columns are displayed categories. E–F give sizes on the diagonal and shared counts elsewhere. Of 142 and 798 memberships, 141 and 770 sites were unique. One and 28 sites served two pools, respectively. None served more. [Multiplicity](files/multiplicity.csv) · [Overlap and Jaccard indices](files/overlap.csv) · [Selectivity against the strongest rival](files/pool_preference.csv)

## 4 · What survives across views?

Raw spatial overlap often ranked the wrong rival first. At bin 5, the most similar rival matched the most common human error in 7/14 and 3/18 cases with unique maxima. Raw correlations mixed the changes in activation density and error frequency across degradation levels. After subtracting each target-by-level rival mean, the spatial correlations were −0.498 and −0.377. The comparison involves dependent category pairs and is exploratory. [Similarity methods](representation.md) · [Raw and centered results](files/representation_correspondence.csv)

We also matched images across tasks by their registered file digests. All 180 matches were cows, comprising nine objects with 36 views at each of five levels. The four-choice network had more active sites by bin 5 on 179 matched images, with one tie. Differences in the images presented cannot explain that contrast. Training, thresholds and task context still differ. [Matched stimulus analysis](files/matched_cow.csv)

![Spatial similarity across views and activity on identical inputs](files/geometry.svg)

## 5 · What reached the circuit before choice?

By 101.7 ms only two full input bins and a fraction of the third had reached the circuit. We integrated the actual delivered rates over that window. Across objects, changes in the target advantage of the input correlated with changes in the early circuit advantage at 0.953 and 0.969. The two measures are coupled by the network design. They describe the same fitted system and cannot isolate a causal mechanism.

The three-choice cow condition at 80% is instructive. The final sensory share for cow was 52.35%, close to the 50.97% correct human response rate. Yet the circuit chose cow on 69.72% of paths. In 290 of 360 paths a choice occurred as soon as the reader allowed it. [Timing analysis and error decomposition](bridge.md) explains what evidence had arrived by that point. [A38](../A38_transfer/README.md) extends this comparison to the input available at each recorded decision.

![Common early window and three-choice cow example](files/evidence.svg)

**Limits for the paper.** The evaluation views were distinct from the training views, but every evaluation object appeared in training through other views. Human choices also influenced [candidate screening](../../06_audits/A26_selection/vision.md) and [pool selection](../../../research/r10_review/conv3_selection_losses.md). The results describe responses to degradation in the fitted system. Neither independent behavioral prediction nor generalization to novel objects has been tested.

## Reproduction

Run from this folder with Python 3.13 and Arial regular and bold installed. The public tables suffice to rebuild all five figures and the illustrated report. Text and numbers in the report describe the fixed R10 archive.

```sh
python -m pip install -r requirements.txt
python -B plots.py --source files --out rebuild
python -B report.py --source rebuild --out rebuild/vision.pdf
```

To recompute tables, replace ASSETS with the parent directory of the two extracted task folders from the [R10 GPU release](../../../publication/r10/README.md). The learning module also needs the authorized initial checkpoints under START and can verify the original trained files if supplied. The other modules use the archived first events, the released visual populations and the repository references. The bridge also reads the native batches. Keep assertions enabled and put experimental outputs in a separate directory.

```sh
python -B learning.py --assets ASSETS --checkpoints START --out rebuild
python -B representation.py --assets ASSETS --out rebuild
python -B selectivity.py --assets ASSETS --out rebuild
python -B bridge.py --assets ASSETS --out rebuild
python -B plots.py --source rebuild --out rebuild
python -B report.py --source rebuild --out rebuild/vision.pdf
```

The [release replay](../../../publication/r10/replay.py) and [selection checks](../../../publication/r10/selection/verify.py) also passed. We verified the inputs in all 110 native batches and reproduced 48 output arrays and the two original selection losses from the saved data. All 23 tables, five figures in two formats and the report matched a second build byte for byte. Only aggregates are published here.

| Figure at final size | Vector PDF | Editable SVG |
|---|---|---|
| 1 · Learning, 173.8 × 119 mm | [PDF](files/learning.pdf) | [SVG](files/learning.svg) |
| 2 · Onset, 173.8 × 165 mm | [PDF](files/onset.pdf) | [SVG](files/onset.svg) |
| 3 · Populations, 173.8 × 161 mm | [PDF](files/pools.pdf) | [SVG](files/pools.svg) |
| 4 · Similarity, 173.8 × 164 mm | [PDF](files/geometry.pdf) | [SVG](files/geometry.svg) |
| 5 · Early evidence, 173.8 × 162 mm | [PDF](files/evidence.pdf) | [SVG](files/evidence.svg) |
