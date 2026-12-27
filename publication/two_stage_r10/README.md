# Final two-stage fit and independent R10 results

[Scores](results/summary.csv) · [All 35 conditions](results/cells.csv) · [All 20 repeats](results/repeats.csv) · [Response distributions](results/responses.csv) · [Figures](figures/independent_R10.pdf) · [Native counts](https://github.com/YasharRS/MultiChoice_model/releases/tag/r10-two-stage-20261227)

This is the active model for three and four choices. It uses the decision parameters and **Current Fit** sigmoid from [selected.json](selected.json). Both stages were locked before the new simulations. The same images and human targets were used throughout. The new seeds quantify simulation variability on that sample. The study did not hold out participants or stimuli. Alternative confidence mappings were explored after examining these results. This release retains the originally locked sigmoid.

| Task | Images × repeats | Accuracy MAE (pp) | DT MAE (ms) | Confidence MAE (points) | Technical checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three choices | 540 × 10 | 4.603 | 48.955 | 5.214 | 10/10 |
| Four choices | 720 × 10 | 2.786 | 34.726 | 4.298 | 10/10 |

Each error is the mean absolute difference from the human targets across equally weighted category × noise cells. Decision time (DT) includes the fixed offset. All ten repeats per task are retained. Both tasks met the primary accuracy and DT margins and every repeat passed all required controls. No exceptions were applied. Confidence error is secondary. The [Welch and Holm diagnostics](results/supplement/welch_holm.csv) and [conditional bootstrap](results/supplement/conditional_bootstrap.csv) are supplementary.

## Fit and evaluation

1. On the archived ten repeats, select the integration window, winner threshold, rate gap and dwell time with the same search procedure for both tasks. Minimize the average of the accuracy and DT MAEs divided by their respective human margins. Gates remain 114.7 and 50 ms from simulation start. Stimulus onset is at 50 ms.
2. Hold all decisions fixed. In the 50 ms ending at commitment, let G be the firing rate of the chosen population minus that of its strongest rival, in Hz. For positive G on eligible C1 trials, fit `100 * sigmoid(intercept + slope * log1p(G))` by minimizing equal-cell confidence MAE. The mapping uses neither elapsed time nor category labels.
3. Freeze both stages, then score the 110 fresh native batches without refitting or choosing repeats. For each task, the maximum of the two normalized primary errors must be at most one. Controls include decision and C1 coverage, cell support, class recall, pre-stimulus activity and responses to background and preferred inputs. The [settings](settings.json) record the lock time, original evidence digests and archive checksums.

## Use the results

From the repository root with Python 3.12 and NumPy, run `python publication/two_stage_r10/replay.py` to check bundled outputs. The [active index](../current.json) points to the [package manifest](current.json). Use the loader to get aligned vectors in repeat and image order.

```python
from publication.two_stage_r10.loader import load_paths, load_expected, load_protocol

for task in ("3class", "4class"):
    trials = load_paths(task)
    print(task, trials["choice"].shape, trials["DT_s"].shape)
    print(load_protocol(task)["reader"], load_expected(task)["cell_confidence"])
```

A timeout has choice −1, counts as incorrect, and has no DT. Use `confidence_C1` from the loader for scoring. The two `expected.npz` files retain the respective historical task schemas. The loader harmonizes repeat and seed names. The [three-choice](3class/protocol.json) and [four-choice](4class/protocol.json) protocols use the frozen visual and circuit settings and the aggregate reference in the original release.

## Replay from native counts

Download both unexpanded ZIP files from the [new GPU release](https://github.com/YasharRS/MultiChoice_model/releases/tag/r10-two-stage-20261227) to a directory such as `../two-stage-assets`. Run the following commands from the repository root. No GPU or participant records are required.

```sh
python publication/two_stage_r10/replay.py --assets ../two-stage-assets
python -m pytest -q publication/two_stage_r10/test_current.py
```

Use `--task 3class` or `--task 4class` to replay only one archive. The replay checks SHA-256 digests, seed schedules and input identities. It decodes the original native counts and compares all expected arrays, guards and 800 control trials. Discrete results must match exactly. Floating-point tolerance is 2 × 10⁻¹² absolute. The ZIPs contain the original batch files plus portable manifests. Internal references to run-time scratch files are not required. The shared circuit and sensory inputs remain documented in the [archived package](../r10/README.md).

The [two-page figure](figures/independent_R10.pdf) shows human and model means with SEM over 20 participants or 10 simulation repeats. The editable [three-choice](figures/fit_3class.svg) and [four-choice](figures/fit_4class.svg) panels measure 173.8 × 151 mm and 173.8 × 195 mm respectively. Regeneration with `figures/plot.py` uses Matplotlib, pandas and Arial.

## Previous results

The [previous Git snapshot](https://github.com/YasharRS/MultiChoice_model/tree/r10-before-two-stage-20261227) and [previous GPU release](https://github.com/YasharRS/MultiChoice_model/releases/tag/r10-gpu-20261220) are preserved. Analyses explicitly pinned to `publication/r10` and its original seeds, including the previous control exception and videos, remain historical.
