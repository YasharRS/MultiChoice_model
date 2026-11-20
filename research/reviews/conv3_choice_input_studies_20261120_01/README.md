# Conv3 readout studies and Poisson input archive

All studies discussed in this chat, archived on 20 November 2026. The two tasks contain 540 and 720 images at five noise levels. This package preserves the original results, neuron IDs/weights, per-image readouts, figures, source code, activity caches, negative results, user decisions and later interpretation corrections.

Start with [the Persian review](REVIEW_FA.txt), [study_index.json](study_index.json), [current_state.json](current_state.json), [metric_definitions.json](metric_definitions.json) and [the searchable metric catalog](metric_catalog.csv).

| Study | Question | Training/readout | Results |
|---|---|---|---|
| S01 | Noise-specific Conv3 neuron selection | class selectivity / worst-rival AUC | [Open](output/conv3_noise_specific_test_20261120_01/report_fa.html) |
| S02 | Direct input choice/DT/RT diagnostics | largest isolated AMPA input; timing probes separate from Wang | [Open](output/conv3_pool_behavior_20261120_01/report_fa.html) |
| S03 | Human-choice weighted readouts | human-target Softmax cross entropy; full-data primary and historical held diagnostics | [Open](output/human_choice_conv3_20261120_01/report_fa.html) |
| S04 | All-option/all-group competition and zero-bias refit | shared positive weights, zero bias, Softmax; no noise routing | [Open](output/noise_group_competition_20261120_01/report_fa.html) |
| S05 | Direct Pearson pure neuron reselection | raw input Pearson with human choice fractions; unit weights and weighted same-support control | [Open](output/pure_choice_reselection_20261120_01/README_FA.txt) |
| S06 | Softmax-specific unit-weight reselection | minimum cross entropy primary; highest-r alternative kept separately | [Open](output/pure_softmax_choice_20261120_01/README_FA.txt) |
| S07 | Bias addition and joint weight/bias refits | fixed-weight bias CE/Pearson; same-support zero-bias and joint controls | [Open](output/weighted_bias_ablation_20261120_01/README_FA.txt) |
| S08 | Weighted current psychometric and chronometric overlays | analytic external AMPA; Softmax choices; standardized timing shapes, not predicted DT/RT | [Open](output/weighted_input_behavior_20261120_01/README_FA.txt) |
| S09 | Poisson-only versus Gaussian-Poisson | 4096 repeats/image at mu0=1; 512 at other gains; matched-mean control; M=1 and 360/480 | [Open](output/poisson_input_comparison_20261120_01/README_FA.txt) |

## Current decision and corrections

Only Poisson sources are selected; Gaussian is disabled. The current head remains the shared positive-weight, zero-bias Softmax-trained head from S04. mu0=1 is a comparison reference, not a calibrated Wang operating point. The S05 direct-Pearson models exist and were not used in S09. Their Poisson comparison is pending.

Do not substitute raw-score r, Softmax-probability r, winner-frequency r, human-response agreement or true-label accuracy for one another. High r alone does not establish psychometric calibration. The Poisson leader plot is an input diagnostic, not a Wang choice curve. No native Wang choice, DT or RT was generated for these new readouts.

S06 primary models minimize cross entropy; the highest-correlation alternatives are separate saved models. S07 signed biases are final statistical offsets, not biologically specified currents. Original reports saying 'not uploaded to GitHub' describe their historical creation stage; this consolidated archive supersedes only that publication status.

## Reuse without the original Windows workspace

`study_access.py` uses package-relative files and NumPy only. For example:

```python
from study_access import aggregate_data, readout
human = aggregate_data("3class")
direct = readout("3class", "pure_pearson")
weighted = readout("3class", "weighted_softmax_zero_bias")
# direct['neural_scores']; weighted['softmax_probability']; human['human_choice_fraction']
```

Run `python study_access.py --task 4class --variant pure_softmax_highest_r` or `python verify_archive.py`. The original application scripts and selected human-free physical-rate packets are also included. Analysis targets are image-level aggregates; no individual trial records or authentication files are included.

The original 90,000-neuron first-event caches are included for both tasks. Original scientific files are byte-identical copies. Absolute Windows paths in historical provenance are retained as historical source identities; use this package's relative paths for new work. Historical source manifests refer to some external raw human/stimulus assets that are not needed to inspect results or replay the included frozen readouts. Full vision reruns still require the declared source images/checkpoints. Exact pixel identity of reconstructed noise against historical human stimuli was not independently established.

Use the original full-data fits descriptively for these images. Historical object/person-held controls are preserved as separate diagnostics; they are not a new requirement for continuing this user's all-image fitting project. Older native fit policies and prior Wang studies remain separate and unchanged.

Existing manuscript figures retain their approved fonts, physical sizes, vector masters, raster exports and figure-QA receipts. They were copied without re-authoring. See [the file manifest](archive_manifest.json) and [verification receipt](archive_validation.json).
