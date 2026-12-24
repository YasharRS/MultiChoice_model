# R10 visual layers and the A41 behavioral comparison

[Figures](R10_layers.pdf) · [Integrated 35-condition table](integrated_35.csv) · [Findings](findings.md) · [A41 report](A41_origins.pdf)

[Complete archive with first-bin histograms](https://github.com/YasharRS/MultiChoice_model/releases/download/r10-visual-layers-v1/R10_integrated_review.zip) · [SHA-256](release.json) · [A41 source](../../A41_origins/)

![Activity and behavior across the 35 conditions](02_conditions.png)

## Evidence and scope

A41 was already being finalized in the project. This independent review leaves that package unchanged. Run audit.py to repeat the checks. It verifies all 64 data fields and the three keys in [A41](A41_verified_cells.csv), reconciles the screened human summaries and checks every image by repeat against the frozen decision outcomes. It compares all 28 CSVs, 16 graphics and the report byte for byte against the existing rebuild, checks the report fonts and verifies local links. [Audit record](A41_verification.json). This is an aggregate and path-count audit, not a fresh refit or a reconstruction of every simulation.

The new analysis uses all 540 three-class and 720 four-class test stimuli, with 36 images per task, category and foreground replacement level. Every input file is checked against the R10 extraction manifest. Each source has all five replacement levels. This is an analysis of frozen models on their test stimuli. No human trial, weight or model parameter is changed.

## Measurement

- Each image enters the grayscale pipeline with gray padding, two difference-of-Gaussian kernels, threshold 50, local normalization over 17 × 17 pixels and 30 cumulative rank bins. The CPU implementation sorts ties stably. It discards the residual entries after 30 equal bins, following the project's regular-input encoder.
- Conv1 and Conv2 are approximate NumPy reconstructions using the frozen weights. We check the before and after weights for equality. Nonnegative weights, a strict threshold above 5 and cumulative inputs allow evaluating only windows with new spikes. Conv1 has four 262 × 262 maps. A 7 × 7 max pool with stride 6 forwards the earliest event in a window to Conv2, which has 400 maps of 30 × 30 sites. Subnormal weights are flushed to zero. Ties and floating point summation can differ from the original GPU run.
- [Replay checks](validation.csv) compare against the previous CPU visualizations for all 35 noisy examples. Agreement includes silent sites. This checks implementation consistency, not GPU equivalence. Conv3 uses the archived first-event records for 400 maps of 15 × 15 sites. Early Conv3 coverage is checked against A37 for every condition.
- Active fraction is the percentage of spatial sites across channels with a first event by bin 30. Early fraction uses bin 5. Mean and median onset condition on an event, omitting silent sites. The median uses the lower central event. Bins are ordered ranks, not milliseconds. Values across layers have different spatial support and thresholds. They cannot establish transmission delays.
- Channel participation counts channels with any activity. The effective count is the exponential Shannon entropy of channel event shares, with zero for a silent image. Layer histograms in the NPZ files have axes image, channel and first bin. Bin zero counts silent sites. The input matrix stores image index and counts of encoded sites, bin 1 and bin 30. Histograms omit spatial locations.
- [Image metrics](images.csv) are equally weighted within each condition in the integrated table. [Object-weighted results](object_weighted.csv) first average all views per object. [Paired contrasts](paired_objects.csv) compare 92% minus 68% within object, weighting categories equally. Intervals are 2.5th and 97.5th percentiles of 5,000 resamples of whole objects within category. They condition on the fitted models and fixed test views. For probe scores these intervals retain the original predictions and folds.
- [Channel metrics](channels.csv) report channel coverage, early activity, pooled mean onset across responding sites and number of images eliciting events. [Temporal profiles](profiles.csv) report new and cumulative events as a percentage of all sites. [Level summaries](levels.csv) equally weight the categories.
- Three exploratory Euclidean nearest-centroid probes compare total activity, per-channel spatial coverage and the distribution of events across channels after removing total scale. The probe fits separately by task, layer and replacement level. It averages views within training object and weights objects equally per category. Each of 20 deterministic partitions assigns whole objects to five folds within each category. Every held-out image earns fractional credit for ties. Accuracy averages held-out predictions over partitions. This probes the information available to a new readout. It does not establish object-independent training of the original networks, human generalization or the causal contribution of a layer.
- [Associations](associations.csv) compare early-layer variables with human behavior, model minus human differences, transfer and Conv3. The first coefficient is Spearman across 15 or 20 cells. The second is Pearson after subtracting category and replacement main effects and adding back the grand mean. These are descriptive comparisons on a balanced repeated design. They are not independent tests or causal estimates.

## Local reproduction

For the original workspace layout, unpack the archive under outputs/. The archive includes the layer histograms. The original R10 cache, visual checkpoint inputs, source images and separate Conv3 arrays remain external dependencies for the corresponding steps. To render the figures from the published tables alone, run figures.py in a writable copy of this directory. Run validate.py to check the outputs.

From the project root, use the project Python environment with NumPy, SciPy, pandas, Pillow, Matplotlib, PyMuPDF and Arial installed. Run the following scripts under outputs/R10_integrated_review in order. The project archives and local cache paths are resolved relative to the project root.

1. audit.py verifies A41 and exports the checked table.
2. extract.py rebuilds the first-bin histograms. Skip this step when reusing the two NPZ files.
3. analyze.py joins the verified data, computes the descriptive comparisons and validates condition coverage.
4. figures.py renders the three-page report and editable SVG files. Figures 1 and 3 measure 173.8 × 181 mm. Figure 2 measures 173.8 × 209 mm.
