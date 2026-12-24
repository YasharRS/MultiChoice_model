# A42 definitions, checks and reproduction

[Results](README.md) · [Repeats](repeats.md) · [Sampling](sampling.md) · [Conv3 input](visual.md) · [Evidence register](analysis.md)

## Design

All estimates concern the final [R10 models](../../../publication/r10/README.md) on their fitted stimuli and cohorts. There are 20 people per task, 540 and 720 images, 36 images per target category by replacement level, and ten recorded circuit repeats per image. Human eligibility follows [A36](../../01_behavior/A36_human/README.md). We preserve the [A40 definitions](../../01_behavior/A40_fit/methods.md), category labels, unequal trial counts, eligibility masks, confidence maps and offsets except for the named diagnostic change. The human reference stays fixed in reader, mapping, visual and repeat-subset comparisons.

Accuracy includes all paths. A wrong response and a timeout both score zero. Departure uses first cursor movement in people and the fitted offset plus crossing time minus 50 ms in Wang. It excludes timeouts. Human confidence averages the participant means under C1, while model confidence averages defined eligible scores. Condition differences are model minus human. Primary MAEs average absolute differences equally across the 15 or 20 conditions. Confidence is secondary. Endpoint change subtracts the 68% difference from the 92% difference, with categories weighted equally within level.

The original MAE references are fixed descriptive yardsticks from [A40](../../01_behavior/A40_fit/files/fit_summary.csv). A comparison of point errors with those numbers omits uncertainty bounds and other acceptance criteria. The changes and omission tests are exploratory. We did not search for a better model, refit an offset, alter archived decisions or replace the original acceptance records.

## What varies in each check?

| Check | Varied | Held fixed |
|---|---|---|
| [Repeat subsets](repeats.md) | Exactly which recorded repeats contribute | Images, people, readout and maps |
| [Sampling](sampling.md) | Participants, repeats, physical objects or their combinations | Fitted parameters, membership selection and observed responses |
| [Visual input](visual.md) | Site or membership, allocation sharpness, common gain or added delay | Wang spikes, decision times, choices and masks |
| [Reader replay](files/readout_summary.csv) | Time window, criteria, availability interval or confidence window | Neural spike trains, original inputs and reporting maps |
| [Reporting maps](files/mappings.csv) | One offset, intercept or slope | Original responses, path support and all other parameters |
| [Layer associations](files/layer_checks.csv) | Category or level retained and statistical adjustment | Previously computed layer and behavioral summaries |

The effects cannot be added across these analyses. Each comparison addresses a different unit of variation. A higher variance from resampling people than repeats can reflect the number and heterogeneity of units available. The distribution of fitted sample changes does not estimate independent test accuracy.

## Reader replay at the native time step

[replay_counts.py](replay_counts.py) verifies the release and all 110 native batch digests. It matches image index and repeat to the original arrays. The data include 12,600 paths and 800 control paths. Each 0.1 ms sample contains a selective spike total for every option. The original [A39 reader audit](../../05_neural/A39_wang/reader.md) supplies the two frozen configurations.

For a trailing window of w ticks and N neurons per population, the count at tick t sums ticks max(0, t + 1 − w) through t inclusive. The divisor is Nw / 10,000 even before a complete window exists. A strict threshold h in Hz requires floor(h Nw / 10,000) + 1 spikes. We apply this conversion independently to the largest count and the lead over the second largest. The gap threshold excludes a tie. Gates and deadlines are inclusive. A qualifying interval starts at the gate or at the first tick where both tests hold with one leader. Interruption or a change of leader restarts the clock. A dwell of d ticks requires d elapsed ticks, hence d + 1 consecutive samples.

| Native setting | Three choices | Four choices |
|---|---:|---:|
| Neurons per selective population | 360 | 480 |
| Window | 20 ms | 195 ms |
| Rate / gap | 0.1 / 2 Hz | 5 / 0.25 Hz |
| Minimum counts for rate / gap | 1 / 15 | 469 / 24 |
| Gate / dwell | 114.7 / 0 ms | 50 / 12 ms |
| Deadline | 566.7 ms | 2,999.9 ms |

The primary algorithm identifies the start and end of every uninterrupted qualifying interval, then takes the first that reaches the required dwell. A preliminary pass in four choices covers 650 ms. Any path unresolved under a rule with a later deadline is processed again from the start using the complete record. Three-choice recordings contain 30,000 ticks, allowing an extended deadline without extrapolation. No tested setting yielded a choice before sensory onset. A reader that selects an earlier or later response uses the same underlying archived spikes.

### Settings per task

The grid has the original and 37 perturbations, all retained. The 11 local changes use one parameter at a time. The relative perturbations are relative to the frozen value. The two gates have different lower bounds and the three-choice dwell starts at zero.

| Family | Three choices | Four choices |
|---|---|---|
| Local decision window, rate, gap and confidence window | Each ±10% | Each ±10% |
| Local gate and dwell | Gate ±5 ms, dwell +1 ms | Gate +5 ms, dwell ±1 ms |
| Wider decision window, rate, gap and confidence window | Each ±20% | Each ±20% |
| Wider gate | ±10 and ±20 ms | +10, +20 and +64.7 ms |
| Wider dwell | +5 and +12 ms | −12, −5 and +5 ms |
| Alternative deadlines | 466.7, 516.7, 616.7, 666.7 ms | 566.7, 1,000, 1,500, 2,500 ms |
| Combinations | Eight corners at ±10% for window, rate and gap | Same eight combinations |

The four-choice gate starts at the 50 ms origin. A gate earlier than this origin was excluded. Scope names in the tables are `reference`, `local`, `wide`, `horizon` and `joint`. Each of the eight joint names gives the percentage multipliers for window, rate and gap in that order. Some settings yield identical effective integer criteria. They remain visible as a property of discretization.

[validate_readers.py](validate_readers.py) independently calculates cutoffs with rational arithmetic, replays the [A39 running-clock implementation](../../05_neural/A39_wang/reader.py) and directly sums the confidence window. Each batch contributes four evenly spaced data paths, a path with most outcome changes, the latest original decision and an original timeout when present, with duplicates removed. The first and last available controls of each type are included. All 38 settings on 718 data paths and 80 controls gave 30,324 comparisons without mismatch. This check supplements the complete reproduction of original choices, times, valid confidence scores and control outcomes. [Audit table](files/readout_checks.csv)

### Behavioral accounting

[readouts.py](readouts.py) separates a different named response from a gained or lost response. Their sum is the changed outcome count. A path that retains its choice can change time. For every condition and for each of time and confidence, we compute

$$
\bar y_{new}-\bar x_{old}=(\bar x_{both}-\bar x_{old})+(\bar y_{both}-\bar x_{both})+(\bar y_{new}-\bar y_{both}).
$$

The first term is the change from losing contributors, the second the change on shared paths and the last the effect of gaining contributors. Both means on common paths use their respective scores. A score requires an eligible C1 path and a positive lead for the chosen option in the confidence window. A timeout never receives a time or score. A higher rate, gap, gate or dwell cannot decrease the crossing time on any shared path. The analysis tests that property. [Support changes](files/readout_support.csv)

The controls use the [A39 definition](../../05_neural/A39_wang/files/reader_controls.csv). Each repeat must have at most one response in 20 background controls, at least ten responses on 20 preferred trials, accuracy above chance and at least one correct preferred response for every pool. We also count repeats with at least 95% eligible confidence coverage, showing this descriptive check for both tasks. The original three-choice coverage guard still failed in repeat ten. These checks alone do not reproduce every formal validation gate.

At each new decision we evaluate the count prefix and integrated input through the latest bin with positive elapsed delivery time. The 50 ms activity leader matches the decision exactly when the chosen option has a positive lead in this diagnostic window. Changing only the confidence window leaves this 50 ms diagnostic fixed. [A41](../../05_neural/A41_origins/methods.md) defines the three-way and target-count groups. Wrong paths determine the denominator again at each reader setting. Visual perturbations instead preserve the original error set.

The Brier score averages the squared difference from a human one-hot response, summed across named choices and timeout. For each image, the model vector averages ten path outcomes. Human responses are averaged within image before equal weighting of images. In [joint_changes](files/joint_changes.csv), a joint-only change is an outcome that none of the three corresponding single changes altered. Nonadditivity is the mean absolute distance of the combined model estimate from the original estimate plus the three separate shifts, computed within condition before averaging.

### Reporting scales

The departure offset changes by −50, −25, 0, 25 or 50 ms. We independently shift the confidence intercept by −0.2, −0.1, 0, 0.1 or 0.2 logit units or multiply the slope by 0.8, 0.9, 1, 1.1 or 1.2. The map is 100 times the logistic of the intercept plus slope times log(1 + chosen lead in Hz). AUROC2 compares all valid correct and incorrect C1 paths within task, awarding half credit to ties. Its invariance to these monotone changes is a mathematical check. The score threshold of 80 follows [A41](../../05_neural/A41_origins/confidence.md).

## Condition grid and layer associations

The [combined table](files/stability_cells.csv) uses task, category and replacement percentage as keys. The first block gives coverage, maximum and union changes under deletion and agreement shifts with added delay. Maximum reader changes can come from different settings. In each of three outcome blocks, `gap` is the full signed difference, `half` and `nine` summarize repeat subsets, `rms` measures root mean square change under isolated resampling, and `crossed` uses all three sources. `local_same_sign` counts the 11 local changes preserving the full direction. No score combines these distinct tests.

[layers.py](layers.py) checks the 35 rows of the updated [layer table](../../05_neural/A37_vision/layers/integrated_35.csv) against A41 and reproduces all 128 original raw rank and adjusted Pearson correlations. It adds the corresponding seven external outcomes for each of four Conv3 indicators in each task. Early activity uses bin five, final activity bin 30, onset is the mean first bin among active sites and channel variation uses the published channel summary. Each condition has equal weight. The adjustment subtracts both category and replacement means and restores the grand mean separately for each variable. The complete rectangular grids make this equivalent to removing additive main effects. The rank version first ranks within the retained grid with midranks for ties.

Omit one whole category or one replacement level, then recompute both means and ranks. There are eight reduced grids in three choices and nine in four. Each coefficient has a range, number of valid grids and count retaining its full sign. The largest omission column names the category or percentage with the largest absolute change. A constant residual, possible with additive ranks, leaves its correlation undefined. A missing sign count denotes an undefined or zero starting correlation. No adjusted Pearson comparison was undefined. The nested groups and small residual dimensions preclude treating these omissions as independent tests.

## Reproduction

Use Python 3.13 with assertions enabled and Arial regular and bold installed. Run from this folder inside the repository. Checking public results and redrawing figures needs only the supplied aggregate files.

```sh
python -m pip install -r requirements.txt
python -B verify.py --artwork
python -B plots.py --source files --out rendered
python -B report.py --source rendered --out rendered/stability.pdf
```

For the full build, ASSETS is the parent of the two extracted final release folders, including the native batches. INPUT is the authorized folder with behavioral_3class_DT3_C1.csv and behavioral_4class_DT3_C1.csv. Use separate private locations outside the repository for VISUAL, CACHE and READER. Replace each placeholder with a path. No raw trials or caches are published.

```sh
python -B ../../05_neural/A38_transfer/transfer.py --assets ASSETS --local-cache VISUAL --out audit38
python -B ../../05_neural/A39_wang/extract.py --assets ASSETS --cache CACHE --out audit39
python -B replay_counts.py --assets ASSETS --local-cache READER
python -B validate_readers.py --assets ASSETS --local-cache READER --out rebuilt
python -B readouts.py --data-dir INPUT --visual VISUAL --local-cache READER --out rebuilt
python -B visual.py --assets ASSETS --visual VISUAL --cache CACHE --out rebuilt
python -B repeats.py --data-dir INPUT --out rebuilt
python -B sampling.py --data-dir INPUT --out rebuilt
python -B layers.py --out rebuilt
python -B combine.py --source rebuilt --out rebuilt
python -B plots.py --source rebuilt --out rebuilt
python -B report.py --source rebuilt --out rebuilt/stability.pdf
python -B verify.py --source rebuilt --artwork
```

The ten figure PDFs are **173.8 × 164 mm** each, embedded at that physical size in the A4 report. Editable SVG masters preserve text. Arial is embedded in the PDFs, with 9 pt axis titles, 8 pt ticks, 10.5 pt panel letters and lines around 1 pt. We visually inspected all pages at publication width. Recheck labels when changing placement. Two builds produced the same SHA-256 hashes for all 22 tables, 20 figure files and the illustrated report.
