# Accepted four-class Wang fit: fresh prelocked R10

This snapshot records the accepted **four-class task**, using all 720 images and
ten fresh actual neural repeats (7,200 image trials; 60 native batches). The
native circuit has 4,000 neurons. It does **not** declare the three-class task or
the combined project finished. Acceptance is descriptive reconstruction of the
same filtered human cohort, rather than independent-population validation.

| Endpoint | R10 class-by-noise MAE | Registered bound |
|---|---:|---:|
| Choice | 3.607493 percentage points | 6.138055 |
| Aligned DT | 33.169867 ms | 104.537990 |
| Confidence, secondary | 4.293427 points | 8.713239 |

The optional one-sided 95% upper MAE bounds, including separate human-participant
and actual neural-repeat sampling, are 5.646070 percentage points for choice and
81.316113 ms for DT. Both are below their registered margins. Supplementary
t tests are reported; their nonsignificance is not a gate (8 raw and 1 Holm-40
significant cells remain). Individual class/noise errors remain visible.

## Locked model and inputs

- Source selection: commit `2e50fdf21b609fc3668b2eb6e2a3c6c4a34c5171`.
- Each selected Conv3 neuron contributes coefficient 1; bias 0; Softmax
  temperature 1. The source retains 30 causal time bins and pure Poisson input.
- Native parameters are recorded exactly in `frozen/protocol.json`; mu0 is 4.
- Reader: 195 ms window, 5 Hz absolute threshold, 0.25 Hz leader/runner gap,
  12 ms stability. No reader or circuit refitting used the fresh R10.
- Confidence sigmoid is fixed: intercept -1.794380846213048, slope
  1.000003750981468, evaluated with its fixed 50 ms feature window.
- DT includes the fixed empirical offset 0.40484409904298024 s. It is not RT.
- Repeat IDs are 0 through 9, seed base 40000000; the earlier fitted R3 is not
  included among the confirmatory repeats.

All repeats pass their technical checks. Response coverage is 96.4444%, confidence
C1 coverage 97.6165%, preferred-control accuracy 100%; there is one background
decision among 200 controls. Ties and pre-stimulus decisions are absent.
Timeout rises from 3.3796% in the training R3 to 3.5556% in fresh R10; the small
change is compatible with measured repeat variation. This is not a statistical
equivalence/noninferiority claim.

## Verify without running a network

```sh
python -m pip install -r requirements.txt
python verify_snapshot.py
# Optional: also authenticate every original raw native batch in a private copy:
python verify_snapshot.py --raw-archive /path/to/complete_results.zip
```

The portable verifier authenticates this manifest, frozen sources/references,
the 60 RNG receipts, all 720 image IDs per actual repeat, pooled choice/DT/
confidence metrics, per-repeat guards and true neural-repeat SEM. It never runs
Brian/CUDA or fits a parameter. Aggregate human uncertainty and t-statistic
reports are authenticated; rerunning participant bootstrap requires private
participant data, which are intentionally absent. Default verification does
not claim to re-open raw counts; the external archive option checks all 60 raw
member hashes. The original independent audit additionally decoded every raw
trajectory with a separate integer reader and verified confidence from counts.

`notebook/Wang_unit_4class_final_R10_locked_2e50fdf.ipynb` is the byte-identical
executed standalone Kaggle notebook. Running it creates a new simulation; it is
not invoked by verification. `runtime/` preserves the exact executed code.

## Evidence and figures

`report.json` is the authoritative post-download independent final review.
`results/` holds model decoded paths and aggregate human comparisons.
`native_proof/` holds all raw-file receipts, compile evidence and an authenticated
private-archive pointer. Raw neural counts (162,216,276-byte archive) remain
local/private. `review/` contains independent raw/redecode/figure/statistical
checks. `frozen/` contains human-free sensory capsules and aggregate references.

The approved figure is unchanged: **173.8 x 160 mm**, genuine vector PDF with
embedded Arial, editable SVG, 500 dpi PNG and 150 dpi preview. Human choice/DT
bands are 95% intervals, human confidence bars SEM, and model bars SEM across ten
actual repeat cell means. `figures/plot_data.csv` exposes every plotted value.
The original plotting source is preserved under `code/`.

Some byte-identical provenance files retain original host paths or historical
pre-audit `final_fit_accepted: false` fields. Those document their creation stage;
the current post-audit decision is `report.json`. All portable paths and hashes
are indexed by `archive_manifest.json`. No historical file was rewritten to
manufacture a different execution record.

## Publication privacy and transformations

No raw human rows, participant-level values/counts, credentials, signed download
URLs or private bootstrap arrays are included. Only the participant-ID list was
removed from the public uncertainty JSON; its intervals and t statistics are
unchanged. `publication_provenance.json` records that exact transformation and
the original private source hash. Human targets are aggregate only. Source code,
notebook, model arrays and approved figure bytes are preserved exactly.
