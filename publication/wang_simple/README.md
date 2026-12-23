# Wang and a simple accumulator

This folder reproduces the exploratory comparison in Appendix H for both the three-choice and four-choice tasks. The two models receive the same category-specific sensory rates. The accumulator samples independent input spikes and makes its own decisions. The code reads the archived Wang predictions and leaves the R10 release unchanged.

The [original registration](https://github.com/YasharRS/MultiChoice_model/tree/c207243796121c2ee760324b3dde952b1f9d9fbc) records the Wang settings. The [portable replay](https://github.com/YasharRS/MultiChoice_model/tree/657f245fbe0ff9e0f897763bc5c6b11dda0e2fdb/publication/r10) and GPU downloads provide the reference for this separate comparison. Use the current checkout for the comparison commands.

## Run with public inputs

Use Python 3.12 from the repository root. The calculations run on CPU. Keep Python assertions enabled and supply a **new output directory** outside the checkout and the inputs. The plot needs Arial regular and bold. The numerical comparison works without fonts.

```sh
python -m pip install -r publication/wang_simple/requirements.txt
python -m pytest -q publication/wang_simple
python research/r10_review/fetch_release.py ../r10-assets
python -m publication.wang_simple.run --assets ../r10-assets --out ../comparison
python publication/wang_simple/plot_noise.py --values ../comparison/noise_values.csv --out ../comparison-figure
```

Skip the download if you already have both extracted task directories from [r10-gpu-20261220](https://github.com/YasharRS/MultiChoice_model/releases/tag/r10-gpu-20261220). The [R10 replay guide](../r10/README.md) describes how to decode the original Wang spikes independently. This comparison loads the checked Wang predictions from each task's `expected.npz` and verifies the sensory rates against all 110 native batches.

### Read the output

| File | Contents |
| --- | --- |
| `comparison.csv` | Mean accuracy, cursor departure and confidence for humans, Wang and the accumulator. Model errors and coverage for Table S5. |
| `differences.csv` | Six differences in mean absolute error (MAE). Positive values indicate lower error for Wang. |
| `by_condition.csv` and `by_repeat.csv` | Category-by-degradation summaries and separate results for each model repeat. |
| `noise_values.csv` | The 90 plotted means and available standard errors for the six panels of Figure S21. |
| `matched.csv` and `original_map_sensitivity.csv` | Checks with matched valid indices and with Wang's offset and confidence mapping applied to the accumulator. |
| `3_parameters.json`, `4_parameters.json` and `*_evaluation.npz` | Parameters used and simulated accumulator choices, stopping ticks and recent spike-count gaps. |
| `verification.json` | Written after both tasks finish. Records the versions, hashes of simulated paths, checks, counts and MAEs. |

The public run uses the human condition means already distributed with R10. It leaves unavailable fields blank, including individual-level human diagnostics, model image Brier scores against individual responses and human standard errors. The plot is named `noise_comparison_public.pdf` or `.svg` and shows error bars only for the models. It does not estimate confidence intervals from aggregate means.

## Optional checks

Add either flag to the comparison command with a fresh output directory. Both work with public inputs.

- `--verify` regenerates each path with a second first-passage algorithm and checks the choice, time and gap, including the silent and preferred-input controls.
- `--refit` repeats the accumulator's 208-rule search for each task, checks the chosen parameters against [reference.json](reference.json), and saves the candidate scores and fitted parameters. Wang remains fixed. Development and evaluation use different random streams.

```sh
python -m publication.wang_simple.run --assets ../r10-assets --out ../comparison-checked --refit --verify
```

The default run uses the archived accumulator settings. Each mode checks the SHA-256 digest of the simulated evaluation paths against the original analysis. The array order is repeat, trial, then three signed little-endian 32-bit integers for choice, stopping tick and recent gap. A timeout is `(-1, -1, 0)`. Each task has ten repeats with 540 or 720 images and 40 controls per repeat. The two arrays contain 13,400 paths including controls.

The Wang comparison retains all ten repeats, including the three-choice exception in repeat 10 (395 defined confidence reports out of 418, below the original minimum of 398). The `accumulator_checks` field applies only to the simple model.

## Reproduce the participant-dependent analysis

With authorized access to the screened observations, pass `--human-data` pointing to the directory containing `behavioral_3class_DT3_C1.csv` and `behavioral_4class_DT3_C1.csv`. These records are excluded from Git. Keep the inputs and local results outside the checkout.

```sh
python -m publication.wang_simple.run --assets ../r10-assets --human-data ../screened --out ../comparison-full --verify
python publication/wang_simple/plot_noise.py --values ../comparison-full/noise_values.csv --out ../comparison-full-figure
```

[score.py](score.py) expects one retained row per participant and image. The required fields are `subject_id`, `vision_sample_index` (zero-based), `source_id`, `noise_level` (fraction), `true_label_vision`, `choice_vision`, `correct`, `valid_choice`, `valid_DT`, `valid_C`, `decision_time_s` and `confidence_0_100`. Boolean fields use `True` and `False`. Vision labels follow the order in the R10 aggregate reference. The checks require 20 participants per task, 10,785 or 14,324 screened trials, the original C1 mask and agreement with the archived targets.

This mode adds `conditional_intervals.csv`, individual-level summary metrics and human error bars. The complete Figure S21 is exported as vector PDF and editable SVG at 173.8 × 158 mm. The bootstrap resamples participants, whole objects within category and independent model repeats. The file records the number of estimable draws out of 3,000 for each endpoint.

## Model and interpretation

[accumulator.py](accumulator.py) pools 360 or 480 Bernoulli sources per category every 0.1 ms. At each eligible tick it chooses the leader once the cumulative gap to the runner-up reaches the bound. Confidence uses the chosen option's positive rate lead over the preceding 50 ms. Both tasks use one time offset and one confidence mapping per task. The random streams use NumPy PCG64 seeded by `[42037, choices, stage, repeat]`, with stages 1 and 2 for development and evaluation and repeats 0 through 9.

The analysis weights each of the 15 or 20 conditions equally. Timeouts count as errors for accuracy. Departure times use answered paths, and confidence uses defined C1 reports. The human confidence target averages participant means. The same images and cohort informed fitting. The comparison tests the two complete decision mechanisms. It cannot establish equivalence, out-of-sample prediction or the isolated contribution of recurrent connections.
