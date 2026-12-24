# Wang dynamics methods and reproduction

[Findings](README.md) · [Evidence register](analysis.md) · [Exact stopping rules](reader.md) · [Paired comparisons](repeats.md)

## Data, paths and clocks

The [frozen R10 release](../../../publication/r10/README.md) supplies all selective spike counts, scheduled rates, category labels, image indices and outcomes. The source is the final configuration of each task. We verified 50 and 60 registered native batches and the release checksums. An image occurs once in each of ten repeats. Each of the 15 three-choice and 20 four-choice conditions has 36 images. Objects can have multiple views and each view occurs at five replacement levels. The path-level cache stays outside the repository.

A path contains 30,000 ticks at 0.1 ms on the original circuit clock. Each count is the number of emitted spikes in one selective population on one tick. Counts cover 360 neurons per pool for three choices and 480 for four. The [source monitor](../../../publication/r10/runtime/native_source/decision/nmda_conductance_graph.py) aggregates emitted spikes. The archive lacks individual neuron trajectories, inhibitory and nonselective pool counts, membrane potentials, NMDA gates and recurrent current traces. We use no estimated values for those quantities. Background and preferred controls are separate from the 12,600 data paths. Padding is excluded.

- **Fixed time.** Scheduled sensory input spans [66.7, 566.7) ms. The common analysis uses 36 samples at 1 ms spacing through 101.7 ms. The onset sample is a reference, not an estimate of a stationary baseline. A window at 101.7 ms also includes activity before input onset. All paths are undecided then. A four-choice dwell can already have started. The repeat analysis also samples 90.7 ms before the earliest such dwell.
- **Choice time.** We use the recorded first valid crossing with no behavioral offset. The three-choice readout stops at tick 5,667 inclusive. The four-choice readout stops at tick 29,999. No response time or choice is assigned to a timeout. All recorded crossings were late enough for 50 ms of history and early enough for 100 ms of follow-up. In the [aligned sample table](files/aligned.csv), before_input and after_input count sample endpoints strictly outside the two input boundaries.
- **Rate window.** At tick t, sum counts from t + 1 − w through t inclusive, with zero history before tick zero. Divide by the number of neurons times w/10,000 seconds. The common 50 ms window has w = 500. [Sensitivity](files/alignment.csv) repeats the leader count at 20, 35, 50, 100 and 195 ms. Integer ties remain ties. The original readout, separate from this descriptive analysis, uses the task-specific rate, gap, gate and dwell in [reader.md](reader.md).
- **Sensory input.** For each pool, sum the archived rate times exposure in seconds over bins intersecting the requested half-open interval, as in [A38](../A38_transfer/methods.md). Integrals denote expected input events per sensory source. For an endpoint t, the last included input step starts at t − 0.1 ms. An additional dose at delay d integrates [choice, choice + d) directly, clipped at offset. We checked the 100 ms integral against the change in cumulative dose. Silence is separate from positive input with the two largest shares within 1e−12. The input leader and spike-count leader can differ.

## Population measures

We first compute each path’s target rate, highest and average competing rates, top two gap, and shares of all selective spikes. The strongest rival can change with time, even within a single path. In the choice-aligned analysis we repeat the calculation relative to the chosen option. On errors the strongest unchosen pool may be the target or another alternative. The mean of pathwise maxima generally differs from the maximum of averaged curves. The early window contained no samples with a zero total count.

In [wang_cells.csv](files/wang_cells.csv) and [summary.csv](files/summary.csv), rates in Hz, margins in share units, entropy and the early leader are measured at 101.7 ms unless labeled otherwise. Margin subtracts the strongest rival share from the target share. Mean_margin subtracts the mean rival share. Entropy is the negative sum of p log p divided by log K for K selective pools, taking zero terms as zero. A value of one indicates a uniform distribution. Target_to_error and rival_to_correct count transitions between the early population leader and later choice. Timeout paths remain in the early leader counts. The unmatched difference between early input and spike leaders has a separate row in [transitions.csv](files/transitions.csv) for each state combination. Inputs_agree requires the same uniquely leading option in both signals.

**Run definition.** The first qualifying run is the first unique lead at five consecutive samples spaced 1 ms apart, a span of 4 ms. Ties end a run. A switch requires a different leader in the next qualifying run. Shorter runs do not set a new reference. [Runs](files/runs.csv) also use one, three and ten samples. At decision, the lead span looks backwards until a tie or different option, retaining only paths where the chosen population leads at the crossing. It is capped at 50 ms. The number spanning 10, 25 or 50 ms requires 11, 26 or 51 consecutive samples respectively.

**Trajectory checks.** The primary length is the sum of Euclidean distances between population share vectors every 5 ms from 66.7 to 101.7 ms, divided by the distance between simplex vertices, √2. For drift and diffusion we use six 5 ms increments from 71.7 through 101.7 ms. At each image and time, drift is the mean increment in target minus mean rival share across repeats divided by 0.005 s. Effective diffusion is its sample variance across repeats divided by 0.010 s. These are finite-lag descriptions of smoothed overlapping windows. The build checks every level against the [A18 time course](../A18_dynamics/files/time_course.csv), [drift and diffusion](../A18_dynamics/files/drift_summary.csv) and [A19 length](../A19_geometry/files/geometry_summary.csv).

**Post-choice comparisons.** [Follow-up](files/followup.csv) separates correct and incorrect responses. Chosen_then_target counts paths with the chosen pool leading at the crossing and the target leading 100 ms later. This is a change in leader only for errors. Early_both_rival requires each early leader to be a rival, allowing different rivals. [Additional input](files/error_input.csv) restricts to errors with a matching common-window leader at choice. It compares the target with the previously chosen pool, other options, ties and silence over the next 50 or 100 ms. Image counts within strata can overlap. The three image coverage columns for target, remaining and shared images describe the whole task or replacement level at that delay and repeat across rows.

**Persistence.** At eight samples from input offset to simulation end, we compare each leader with the offset leader, using only paths with a unique offset leader. A later tie fails the match. The [persistence table](files/persistence.csv) uses choices already made by each time for choice_leads. For each gap cutoff [retention](files/retention.csv) requires a strictly larger difference between the highest and second-highest rates. Same_both checks the two endpoints. Same_all_samples checks all eight observations. The exploratory 10 Hz threshold and 5 and 15 Hz sensitivity checks do not alter either reader.

## Sampling and verification

Primary means weight paths equally. Outcomes and timeouts contribute different sample sizes across conditions. Blank conditional estimates have zero eligible observations. Repeated trials share both images and simulated runs.

- [Paired changes](files/object_changes.csv) average repeats and views within each physical object, comparing 92% with 68% replacement. We resampled 29 and 39 objects with replacement within category, retaining all views and both levels of each drawn object. We used 10,000 draws, seeds 39013 and 39014. Omit_min and omit_max bound the change when leaving out one object at a time. Diffusion is computed across repeats before averaging across images.
- [Outcome-specific lead fractions](files/outcomes.csv) use 10,000 resamples of ten whole repeats, seeds 39103 and 39104. For each draw we recompute numerator and denominator. The [matched-repeat analysis](repeats.md) uses a separate paired scheme.
- Intervals are pointwise 2.5th and 97.5th percentiles conditional on the frozen fits. No new corrected hypothesis tests are claimed. The earlier temporal inference is documented in [A20](../A20_temporal/analysis.md). The figures show observed means and proportions unless labeled with a band.
- The extractor also reproduced the confidence eligibility masks and mapped scores on all 4,004 and 5,447 eligible paths. Confidence screening plays no role in population, choice or error denominators here.

## Reproduction

Run from this directory with Python 3.13 and assertions enabled. The public tables suffice for validation and rendering. Figure generation imports shared plot styling and page utilities from [A38](../A38_transfer/README.md) and requires Arial regular and bold.

```sh
python -m pip install -r requirements.txt
python -B verify.py --artwork
python -B plots.py --source files --out rendered
python -B report.py --source rendered --out rendered/wang.pdf
```

To recompute from the original data, replace ASSETS with the parent of the extracted 3class and 4class releases including raw batches. CACHE must be a private working directory outside the repository. No individual human data are needed. Use a new directory for rebuilt public files.

```sh
python -B reader.py --assets ASSETS --out rebuild
python -B extract.py --assets ASSETS --cache CACHE --out rebuild
python -B dynamics.py --cache CACHE --out rebuild
python -B followup.py --cache CACHE --out rebuild
python -B repeats.py --cache CACHE --out rebuild
python -B plots.py --source rebuild --out rebuild
python -B report.py --source rebuild --out rebuild/wang.pdf
python -B verify.py --source rebuild --artwork
```

A second build reproduced the 25 CSVs, seven individual PDFs, seven SVGs and seven-page report byte for byte on the original environment. The report contains reviewed text for these frozen results. Each figure is a vector PDF at **173.8 × 164 mm**, with embedded Arial and an editable SVG. The report places all seven at the same size on A4 pages. A change in manuscript placement requires a new size check.
