Three requested preprocessing comparisons, 2026-11-17

Purpose
Compare the requested confidence and whole-trial screening policies in the
three-class and four-class datasets against exactly the same frozen native R3
candidates and references. No new fit or confidence calibration is performed.
All 25,200 original records remain unchanged and local.

Retrospective specification
protocol.json was written before the new masks and scores were computed. Earlier
raw data and native fits had already been examined, so this is not prospective
preregistration. All three new masks were calculated from humans only and sealed
in human_masks_private.json before native endpoint files were opened for scoring. The public
mask_freeze_receipt.json contains aggregate counts and a hash of that private
mask/threshold file. Neither raw rows nor excluded IDs are published.

Policies
1. Invalid C only: missing/nonfinite/out-of-range confidence or documented
   invalid recording/identity. Legal extremes, wrong choices and disagreement
   remain. Slow DT/RT does not by itself invalidate C. No invalid C was found:
   all10800 and14400 confidence observations remain.
2. Roshan-style confidence subset: sample variance across20 participants for
   each presented noisy image; rank globally per task. Exclude22.5%, rounding
   half-up:122of540 and162of720 images. Stable image-index tie break. This masks
   only confidence observations, not choice/DT/RT. The SAME images are omitted
   from model confidence. The paper gives no numeric variance threshold, so
   this quota adaptation is explicitly labelled, not claimed as exact replay.
   Confidence observations retained:8360 and11160, images418 and558.
3. Any-endpoint whole-trial: union invalid choice/DT/RT/C, invalid context or
   impossible RT<DT, plus DT OR RT extreme-slow flags. Separate participant/task
   log-time fences Q3+3IQR are estimated from original values, pooling conditions,
   linear quantiles, no iterative trimming, no generic150ms lower floor. Wrong
   class choices and bounded confidence extremes are not numeric outliers.
   Current invalidity count is zero. K3 has15 DT flags,7 RT flags,overlap2:
  20whole trials omitted. K4 has76 DT flags,55 RT flags,overlap20:111omitted.
   All20participants and all540/720images still have support.

Frozen model and scoring
Same archived2000-neuron1000ms-input20Hz/50ms-dwell candidates, actual native
repeats0/1/2. Candidate identities ac684518e588... and99cb87fa5460... are pinned,
as are input/source identity, parameter dictionaries, controls and paired native
seeds/slots. native_loader.py checks the exact archived files and coverage.
Confidence uses the same previously locked bounded_sigmoid_gap_parametric map,
64-point quadrature and winner-runner gap. DT is native latency plus the earlier
fixed offset. Native decisions are direct circuit winners;ties/timeouts remain
choice errors and receive no invented DT/C. There is no choice decoder or new
DT regression. The archived additive-DT models do NOT provide RT predictions;
RT is screened and human RT summaries/margins are reported, but RT model error
is explicitly unavailable, not fabricated.

Human summaries balance sources within participant, then participants and
class/noise cells. Confidence-only screening changes neither accuracy nor DT.
Each branch recomputes needed human-human margins from the same200 registered
common-source/independent-person bootstrap draws, with masks fixed. Unchanged
raw/validity-only margins are reused from the independently verified report.
Confidence plot intervals use2000human participant/source draws. Native bands
use all27 ordered resamples of3actual repeat blocks. These are separate95%
resampling intervals, not trial SEM. Subset intervals/margins condition on the
selected image mask; they do not account for reselecting it in a fresh dataset.

Candidate results: C mean MAE (0-100), accuracy MAE (percentage points),DT MAE(ms)
                                 K3 C / accuracy / DT       K4 C / accuracy / DT
Raw or invalid C only             11.4490 /10.7932 /46.5696    5.9559 /8.9907 /46.9048
Roshan confidence subset          10.2552 /10.7932 /46.5696    5.5930 /8.9907 /46.9048
Any-endpoint whole-trial          11.4468 /10.7677 /47.3030    5.8206 /8.7575 /39.4823

Confidence human-human margins raw /Roshan /whole:
K3:9.8137 /9.0804 /9.8211; K4:9.6950 /8.6948 /9.7446.
K3 confidence remains outside its corresponding margin in every branch. K4
confidence means remain inside. Accuracy and choice JSD remain outside margins
for both tasks under all three policies. No model is accepted by these analyses.

Image-level confidence association, candidate (Pearson r, descriptive)
K3 raw:-.000785;Roshan:.019662;whole:.000134.
K4 raw:.326364;Roshan:.271907;whole:.329775.
After demeaning within class/noise:
K3:.029548 /.036903 /.030532;K4:.264368 /.283120 /.268957.
K3 lacks native unique choices on all3repeats for1image;it remains an accuracy
error and is not imputed for C correlation. Paired image counts are539raw,
417Roshan,K4=720raw/558Roshan. These correlations have no new permutation test
or independent-population interpretation. Smaller class/noise mean error is
not the same as improved image-by-image confidence agreement. Roshan screening
even lowers K4's ordinary image correlation while lowering its mean C error.

Comparison with the already completed DT-only branch
The previous endpoint-specific mask removes only15/76 DT observations;choice,
RT and C remain intact. It yields K4 DT MAE39.0661ms, slightly lower than the
new complete-trial policy's39.4823ms. Thus whole-trial removal offers no extra
DT-fit advantage over the narrower existing mask. Small accuracy/C error
changes reflect a different human sample;the native circuit did not improve.

Roshan removal is concentrated at86/92%noise:86of122 excluded K3 images and
126of162 excluded K4 images. Subset C means therefore describe a changed
stimulus composition. The masks are based on human variance,not model residuals.

Article recommendation
Use validity-based confidence QC as primary and preserve the full raw analysis.
If statistical time trimming is used, apply a scientifically justified fixed
rule to the time endpoint and disclose raw/trimmed results. Keep Roshan's
high-variance image subset and any-endpoint whole-trial deletion as explicit
sensitivity analyses. Do not select the primary cleaning policy by whichever
one minimizes the model residual. A slow-time statistical flag is not evidence
that a person's choice/confidence on that trial was invalid.

Primary evidence
Roshan etal2024,DOI10.1016/j.neunet.2024.106318,sections2.4.1 and3.3/3.4:
135of600 highest-human-confidence-variance images were excluded for the
confidence correlation;the main RT/accuracy fit refers to all trials and later
confidence grouping to the full image set. The numeric variance cutoff is not
reported. See the prior committed primary-paper review in
research/human_whole_trial_20261117/ROSHAN_PREPROCESS_COMPARISON.json.
NIST defines the3IQR outer fences as a descriptive outlier convention;it does
not establish that flagged values are recording errors:
https://www.itl.nist.gov/div898/handbook/eda/section3/boxplot.htm
Response-time exclusion methods change estimation and can remove genuine data:
https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2021.675558/full

Reproduction
Private original human CSV and archived native files must be available with
matching pinned hashes. Copy protocol.json,compare_threeway.py,native_loader.py
into a fresh local output folder outside Git, configure BASE/WORK paths for a
different workstation, then use the project numeric environment:
python -B <fresh>/compare_threeway.py --input-root <local/output> --output <fresh>
python -B <fresh>/plot_threeway.py --report <fresh/report.json> --output <fresh/threeway_confidence.png>
Input-root must contain the prior sealed human_confidence_qc_20261117_01,
human_preprocessing_20261117_01 and human_whole_trial_20261117_01 folders.
Existing masks/reports are immutable;the script refuses to overwrite them.
No large duplicate human CSV is created. The compact private masks reconstruct
each requested branch from the unchanged source. Git receives aggregates only.
