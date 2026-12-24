# Measurement and reproduction

## Frozen inputs and verification

We used the [A37 input reader](../A37_vision/selectivity.py) and [R10 release](../../../publication/r10/README.md). Each image has 30 first-event bins for 90,000 Conv3 sites. We counted the first event for each site belonging to each option pool. The three-choice pools contain 142 memberships for 141 distinct sites and the four-choice pools contain 798 memberships for 770 sites. A shared site contributes once to each pool to which it belongs. All coefficients equal one. Bias is zero and temperature is one.

For option $j$ at bin $b$, let $e_{bj}$ denote new events and $C_{bj}$ their cumulative sum through the current bin. With $N_b$ new events summed across all pools and bin width $w_b$ in seconds, the [R10 adapter](../../../publication/r10/runtime/native_source/unit_causal_generator.py) computes

$$
p_{bj}=\frac{\exp(C_{bj})}{\sum_i \exp(C_{bi})}, \qquad
r_{bj}=\frac{g\,N_b\,p_{bj}}{w_b}.
$$

The gain $g$ is the product of the fixed unit conversion and the task dose scale. It equals 0.486326 and 0.185156 expected source events per new membership, respectively. A rate in Hz applies to a sensory source feeding one selective neuron. Integrating the rate gives an expected number of events per source. This measure is distinct from recorded spikes in the recurrent circuit. Summing rates here adds one rate per option without multiplying by the number of receiving neurons.

A silent bin has zero delivered rate even if cumulative counts give a unique highest softmax share. For each active bin, the highest rate and the largest cumulative count identify exactly the same leader or tied set. The total integrated input for that bin equals $g N_b$. No random sample is required to compute either quantity.

We checked all 1,350,000 data rate values against the 110 archived native batches. Maximum differences were 8.28 × 10⁻²⁵ Hz or less with three choices and 1.66 × 10⁻²⁴ Hz or less with four. We also verified all registered 30,000-tick schedule digests, including controls, padding and periods outside the stimulus. Five and six distinct schedules respectively recur across the repeats. The [audit](files/rate_checks.csv) includes the number of active bins, ties, maximum per-tick probability and deviation from the integrated total. The physical-time convention follows the [schedule implementation](../../../publication/r10/runtime/native_source/decision/inputs.py).

## Timing and rank conventions

- **Delivery.** A tick lasts 0.1 ms. Each bin spans 166 or 167 ticks. Delivery starts 167 ticks after the corresponding observation bin starts, never before the observation ends. This maps observation times of 50–550 ms to delivery at 66.7–566.7 ms. Times are on the circuit clock with no behavioral offset.
- **Windows.** We intersect each bin with the interval of interest, including its left boundary and excluding its right boundary. We multiply each rate by the resulting duration in seconds. The first 35 ms contain two complete bins and 1.7 ms of bin 3. The next 35 ms begin at 101.7 ms. The five 100 ms segments divide the entire presentation into equal parts. Later windows can include information delivered after a choice and only describe the stimulus.
- **Rate leader.** At a given instant, a target lead requires a positive total rate and a uniquely largest target rate. Time leading sums the durations satisfying that condition. The target, rival, tie and silence durations partition each window. An instantaneous rate lead can disappear when the input goes silent.
- **Integrated leader.** We add the expected events for each option from the start of the stated window, then compare the totals. No input is a separate state. For positive input a difference of at most 10⁻¹² between the two highest normalized shares is a tie. The strongest integrated rival is the maximum across option integrals. The integral of the strongest rival in each bin can be larger because different rivals can lead at different times. The tables report both.
- **Prefix counts.** Each comparison of cumulative counts with integrated input uses the count through the last bin contributing any exposure, even if the observed interval cuts through that bin. All prefix counts in a delivery bin were available at its start. The main leader comparison uses complete presentations.
- **Onset and peak.** In the [fixed windows](files/windows.csv), latencies refer to time since the left edge. The first positive rate, first unique instantaneous target lead and first maximum rate each use the left boundary of the first qualifying interval. Timing means exclude undefined observations. Their denominators are positive images for input and rate peaks and `n_target_lead` for the first rate lead. A positive source rate can reach an option before that pool itself contributes an event. The [leader table](files/leader_changes.csv) also measures the first delivered bin with a new membership in the target pool. The [decision analysis](exposure.md) separately uses the first completed 0.1 ms step with a cumulative target lead.
- **Concentration.** The primary descriptive threshold is a leading share of at least 95%. The tables include a 99% sensitivity threshold, normalized entropy divided by log choice count, and time above 95%. Percentages use active image–bin combinations, each counted once. Silence stays outside these fractions. In 1,401 four-choice active bins the largest floating-point share rounded to one despite positive rival rates. The peak source event probabilities per step were 0.141 and 0.210. Neither reached the physical limit of one.
- **Crossings.** We exclude the crossing tick from each integral and stop exposure at the end of input even when a decision comes later. Only 49 four-choice paths resolved after 566.7 ms. Four-choice decisions require a 12 ms dwell. We checked both the recorded threshold crossing and the start of this interval. We also checked a shared 90.9 ms cutoff at the earliest dwell start and the first decision for each image across repeats. These last two checks were exploratory. In all cases the integration stops at or before the path's own crossing.

## Uncertainty and denominators

We used all 36 images in each condition. The headline fixed-window summaries weight images equally. For the separate [object analysis](files/paired_changes.csv) we averaged views within objects, then weighted objects equally. Changes are 92% minus 68%. The same 29 or 39 objects contributed at both endpoints. Ten thousand resamples within category preserved both levels and all views of a sampled object, with seed 38041 plus the choice count. Leader-change intervals use the same samples and recompute the fraction over images with two unique leaders in each sample. Leave-one-object-out ranges describe sensitivity to individual objects.

All 12,600 recorded paths enter accuracy calculations. The 403 timeouts count as unresolved and do not have a choice time. Exposure and agreement use the remaining 12,197 paths. In [transfer_cells.csv](files/transfer_cells.csv) the final two columns give conditional percentile intervals for Wang minus human accuracy in percentage points. We resampled 20 observers and ten repeats independently 10,000 times per task, preserving all conditions for each sampled unit, with seed 38061 plus choice count. Human accuracy pools DT3-eligible trials. The two named pairs of interval columns use whole-repeat resampling for exposure and agreement. Intervals are pointwise, with the fitted parameters, observed images and screening masks fixed.

No significance tests were performed on the new time courses or the post hoc examples. Fixed-array summaries describe the archived inputs. They carry no estimates of uncertainty across retraining runs. See [exposure](exposure.md) and [rival analysis](rivals.md) for the other denominators and sensitivity checks.

## Reproduction

Run from this folder in Python 3.13 with assertions enabled. The aggregate checks and plots need only the repository and the pinned packages. The figures also need Arial regular and bold. The text accompanying the figures describes this exact archive.

```sh
python -m pip install -r requirements.txt
python -B verify.py
python -B plots.py --source files --out rebuild
python -B report.py --source rebuild --out rebuild/transfer.pdf
```

For a fresh analysis, replace ASSETS with the parent of the two extracted [R10 task folders](../../../publication/r10/README.md), including their native batches. Only the final two analysis commands that take INPUT require authorized human records. INPUT contains the two screened DT3/C1 exports described in [A36](../../01_behavior/A36_human/README.md). Use a separate output directory.

```sh
python -B transfer.py --assets ASSETS --out rebuild
python -B exposure.py --assets ASSETS --out rebuild
python -B rivals.py --assets ASSETS --data-dir INPUT --out rebuild
python -B conditions.py --assets ASSETS --data-dir INPUT --source rebuild --out rebuild
python -B verify.py --source rebuild
python -B plots.py --source rebuild --out rebuild
python -B report.py --source rebuild --out rebuild/transfer.pdf
```

An optional `--local-cache` directory outside the repository for `transfer.py` preserves the per-image and per-bin visual counts, rates, option integrals and leaders in task-specific NPZ files. We kept these intermediates outside the public package. The public tables aggregate images, observers or paths. A second build reproduced all 20 tables, the ten figure files and the illustrated report byte for byte.

| Figure at final size | Vector PDF | Editable SVG |
|---|---|---|
| Rate profiles · 173.8 × 164 mm | [PDF](files/rates.pdf) | [SVG](files/rates.svg) |
| Condition margins · 173.8 × 161 mm | [PDF](files/margins.pdf) | [SVG](files/margins.svg) |
| Concentration and leaders · 173.8 × 160 mm | [PDF](files/shape.pdf) | [SVG](files/shape.svg) |
| Exposure and decision time · 173.8 × 163 mm | [PDF](files/exposure.pdf) | [SVG](files/exposure.svg) |
| Rival evidence · 173.8 × 165 mm | [PDF](files/rivals.pdf) | [SVG](files/rivals.svg) |
